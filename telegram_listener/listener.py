#!/usr/bin/env python3
"""Private Telegram command listener for the Pullback workspace."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('PULLBACK_ROOT', HERE.parent)).resolve()
CONFIG = HERE / '.env'
RUNTIME_ENV = HERE / 'runtime.env'
STATE_DIR = HERE / 'state'
OFFSET_FILE = STATE_DIR / 'update.offset'
SESSION = os.environ.get('NIFTY_MONITOR_TMUX_SESSION', 'nifty_pullback')


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[7:].strip()
        if '=' not in line:
            continue
        key, value = line.split('=', 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def save_dhan_token(token: str) -> None:
    if RUNTIME_ENV.is_symlink():
        raise RuntimeError('runtime credentials file cannot be a symlink')
    lines = RUNTIME_ENV.read_text(encoding='utf-8').splitlines() if RUNTIME_ENV.exists() else []
    keys = {'DHAN_TRADE_ACCESS_TOKEN', 'DHAN_DATA_ACCESS_TOKEN'}
    kept = []
    found: set[str] = set()
    for line in lines:
        match = re.match(r'^\s*(?:export\s+)?([A-Z_][A-Z0-9_]*)\s*=', line)
        if match and match.group(1) in keys:
            if match.group(1) in found:
                continue
            kept.append(f"export {match.group(1)}={shell_quote(token)}")
            found.add(match.group(1))
        else:
            kept.append(line)
    for key in sorted(keys - found):
        kept.append(f'export {key}={shell_quote(token)}')
    content = '\n'.join(kept).rstrip() + '\n'
    fd, temporary = tempfile.mkstemp(prefix='.runtime-', suffix='.tmp', dir=HERE)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, RUNTIME_ENV)
        os.chmod(RUNTIME_ENV, 0o600)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run_process(args: list[str], timeout: int = 15) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=ROOT, text=True, capture_output=True,
                          timeout=timeout, check=False)


def bot_status() -> tuple[str, str | None]:
    try:
        result = run_process(['tmux', 'has-session', '-t', f'={SESSION}'])
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return 'unknown', None
    if result.returncode != 0:
        return 'stopped', None
    try:
        mode = run_process(['tmux', 'show-option', '-v', '-t', SESSION, '@nifty_mode'])
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return 'unknown', None
    if mode.returncode != 0 or mode.stdout.strip() not in ('paper', 'live'):
        return 'unknown', None
    return 'running', mode.stdout.strip()


def broker_state() -> str:
    path = ROOT / 'live' / 'state' / 'broker_order.json'
    if not path.exists():
        return 'FLAT'
    try:
        state = json.loads(path.read_text(encoding='utf-8'))
        return str(state.get('status', 'UNKNOWN')).upper()
    except (OSError, ValueError, TypeError):
        return 'UNKNOWN'


class TelegramAPI:
    def __init__(self, token: str):
        self.base = f'https://api.telegram.org/bot{token}/'

    def call(self, method: str, payload: dict):
        body = urllib.parse.urlencode(payload).encode('utf-8')
        request = urllib.request.Request(self.base + method, data=body,
                                         headers={'Content-Type': 'application/x-www-form-urlencoded'})
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                result = json.loads(response.read().decode('utf-8'))
        except (OSError, urllib.error.URLError, TimeoutError, ValueError):
            raise RuntimeError('Telegram API request failed') from None
        if not isinstance(result, dict) or not result.get('ok'):
            raise RuntimeError('Telegram API rejected the request')
        return result.get('result')

    def updates(self, offset: int | None):
        payload = {'timeout': 30, 'allowed_updates': json.dumps(['message'])}
        if offset is not None:
            payload['offset'] = offset
        return self.call('getUpdates', payload) or []

    def send(self, chat_id: int, text: str) -> None:
        self.call('sendMessage', {'chat_id': chat_id, 'text': text})

class Listener:
    def __init__(self, api: TelegramAPI, admins: set[int]):
        self.api = api
        self.admins = admins

    def send(self, chat_id: int, text: str) -> None:
        try:
            self.api.send(chat_id, text)
        except RuntimeError:
            print('Telegram reply failed.', flush=True)

    def start_mode(self, mode: str, chat_id: int) -> None:
        state, current = bot_status()
        if state == 'unknown':
            self.send(chat_id, 'Cannot verify the Pullback tmux session. Check the workspace server.')
            return
        if state == 'running' and current == mode:
            self.send(chat_id, f'Pullback is already running in {mode} mode.')
            return
        if mode == 'live' and broker_state() != 'FLAT':
            self.send(chat_id, 'Refusing live start: broker state is not FLAT. Check Dhan and broker_order.json first.')
            return
        if state == 'running' and current == 'live' and broker_state() != 'FLAT':
            self.send(chat_id, 'Refusing to stop live mode: broker state is not FLAT. Check Dhan and broker_order.json first.')
            return
        if state == 'running':
            try:
                stopped = run_process(['bash', str(ROOT / 'stop_mux.sh')], timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                self.send(chat_id, 'Could not stop the current Pullback session. Check the workspace server.')
                return
            if stopped.returncode != 0:
                self.send(chat_id, 'Could not stop the current Pullback session. Check the workspace logs.')
                return
        try:
            started = run_process(['bash', str(ROOT / 'start_mux.sh'), mode], timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            self.send(chat_id, f'Could not start Pullback in {mode} mode. Check the workspace server.')
            return
        if started.returncode == 0:
            self.send(chat_id, f'Pullback started in {mode} mode.')
        else:
            self.send(chat_id, f'Pullback did not start in {mode} mode. Check the tmux pane and workspace logs.')

    def stop_bot(self, chat_id: int) -> None:
        state, mode = bot_status()
        if state == 'unknown':
            self.send(chat_id, 'Cannot verify the Pullback tmux session. Check the workspace server.')
            return
        if state == 'stopped':
            self.send(chat_id, 'Pullback is already stopped.')
            return
        if mode == 'live' and broker_state() != 'FLAT':
            self.send(chat_id, 'Refusing to stop live mode: broker state is not FLAT. Check Dhan and broker_order.json first.')
            return
        try:
            stopped = run_process(['bash', str(ROOT / 'stop_mux.sh')], timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            self.send(chat_id, 'Could not stop Pullback. Check the workspace server.')
            return
        self.send(chat_id, 'Pullback stopped.' if stopped.returncode == 0
                  else 'Could not stop Pullback. Check the workspace logs.')

    def bot_command(self, chat_id: int, args: list[str]) -> None:
        if args == ['status']:
            state, mode = bot_status()
            self.send(chat_id, f'Pullback: {mode} mode, running.' if state == 'running'
                      else 'Pullback is stopped.' if state == 'stopped'
                      else 'Pullback status is unknown; inspect the workspace server.')
        elif args == ['start']:
            self.start_mode('live', chat_id)
        elif args == ['start', 'live']:
            self.start_mode('live', chat_id)
        elif args == ['start', 'paper']:
            self.start_mode('paper', chat_id)
        elif args == ['stop']:
            self.stop_bot(chat_id)
        else:
            self.send(chat_id, 'Commands: /bot1 status | /bot1 stop | /bot1 start [live|paper] (default: live)')

    def handle(self, update: dict) -> None:
        message = update.get('message') or update.get('edited_message')
        if not isinstance(message, dict):
            return
        chat = message.get('chat') or {}
        sender = message.get('from') or {}
        text = str(message.get('text') or '').strip()
        if not text:
            return
        command = text.partition(' ')[0].split('@', 1)[0].lower()
        chat_id = int(chat['id'])
        if chat.get('type') != 'private':
            if command == '/token':
                self.send(chat_id, 'Token updates are accepted only in private chat.')
            return
        if sender.get('is_bot') or sender.get('id') not in self.admins:
            return
        command, _, tail = text.partition(' ')
        command = command.split('@', 1)[0].lower()
        if command == '/token':
            token = tail.strip()
            if not token or len(token) > 4096 or any(ord(c) < 33 or ord(c) > 126 for c in token):
                self.send(chat_id, 'Invalid token command; no token was saved.')
                return
            try:
                save_dhan_token(token)
            except (OSError, RuntimeError):
                self.send(chat_id, 'Token was not saved. Check permissions on telegram_listener/runtime.env.')
                return
            status, _ = bot_status()
            note = ' New token is used on the next bot start.'
            if status == 'running':
                note += ' The running process keeps its current token; restart only when safe.'
            self.send(chat_id, 'Dhan token saved for trade and data access.' + note)
        elif command == '/bot1':
            self.bot_command(chat_id, tail.lower().split())
        elif command == '/help' or command == '/start':
            self.send(chat_id, 'Pullback controls: /token <Dhan access token>, /bot1 status, /bot1 stop, /bot1 start [live|paper]. Start defaults to live.')


def load_offset() -> int | None:
    try:
        return int(OFFSET_FILE.read_text(encoding='ascii').strip())
    except (OSError, ValueError):
        return None


def save_offset(offset: int) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.offset-', dir=STATE_DIR)
    try:
        with os.fdopen(fd, 'w', encoding='ascii') as stream:
            stream.write(str(offset))
        os.replace(temporary, OFFSET_FILE)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    file_values = read_env(CONFIG)
    token = os.environ.get('TELEGRAM_CONTROL_BOT_TOKEN') or file_values.get('TELEGRAM_CONTROL_BOT_TOKEN', '')
    admin_text = os.environ.get('TELEGRAM_ADMIN_USER_IDS') or file_values.get('TELEGRAM_ADMIN_USER_IDS', '')
    admins = {int(value) for value in re.split(r'[,;\s]+', admin_text.strip()) if value.isdigit()}
    if not token or not admins:
        print('Configure TELEGRAM_CONTROL_BOT_TOKEN and TELEGRAM_ADMIN_USER_IDS in telegram_listener/.env.', flush=True)
        return 2
    api = TelegramAPI(token)
    listener = Listener(api, admins)
    offset = load_offset()
    print('Pullback Telegram listener started; private allowlisted commands only.', flush=True)
    while True:
        try:
            updates = api.updates(offset)
        except RuntimeError:
            print('Telegram polling failed; retrying.', flush=True)
            time.sleep(3)
            continue
        for update in updates:
            update_id = update.get('update_id')
            if not isinstance(update_id, int):
                continue
            try:
                listener.handle(update)
            except Exception as exc:
                print(f'Command failed: {type(exc).__name__}', flush=True)
            offset = update_id + 1
            try:
                save_offset(offset)
            except OSError:
                print('Could not persist Telegram update offset.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
