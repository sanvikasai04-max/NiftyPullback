#!/usr/bin/env python3
"""Private Telegram command listener for the Pullback workspace."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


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


def broker_state_info() -> tuple[str, dict]:
    path = ROOT / 'live' / 'state' / 'broker_order.json'
    if not path.exists():
        return 'FLAT', {'source': 'no_local_broker_state'}
    try:
        state = json.loads(path.read_text(encoding='utf-8'))
        local_status = str(state.get('status', 'UNKNOWN')).upper()
    except (OSError, ValueError, TypeError):
        return 'UNKNOWN', {'reconcile_error': 'local_state_unreadable'}

    def summary(saved: dict) -> dict:
        keys = ('last_reconciled_at', 'last_reconcile_reason', 'last_broker_net_qty',
                'last_broker_order_status', 'dhan_order_id', 'dhan_order_status',
                'dhan_order_error_code', 'dhan_order_error', 'unresolved_orders',
                'previous_order_id', 'previous_order_status',
                'previous_order_error_code', 'previous_order_error')
        return {key: saved[key] for key in keys if saved.get(key) is not None}

    if local_status == 'FLAT':
        return local_status, summary(state)
    try:
        trade_env = read_env(RUNTIME_ENV)
        client_id = os.environ.get('DHAN_TRADE_CLIENT_ID') or trade_env.get('DHAN_TRADE_CLIENT_ID', '')
        token = os.environ.get('DHAN_TRADE_ACCESS_TOKEN') or trade_env.get('DHAN_TRADE_ACCESS_TOKEN', '')
        if not client_id or not token:
            return local_status, {**summary(state), 'reconcile_error': 'trade_credentials_unavailable'}
        root_text = str(ROOT)
        if root_text not in sys.path:
            sys.path.insert(0, root_text)
        from live.broker import Broker
        broker = Broker(client_id, token, ROOT/'live/broker_data/nifty_options.csv', path)
        reconciled = broker.reconcile()
        return str(reconciled.get('status', 'UNKNOWN')).upper(), summary(reconciled)
    except Exception as exc:
        # A failed broker check must keep the existing non-FLAT state blocking.
        try:
            latest = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(latest, dict):
                state = latest
                local_status = str(state.get('status', local_status)).upper()
        except (OSError, ValueError, TypeError):
            pass
        reason = ' '.join(str(exc).split())[:240] or type(exc).__name__
        return local_status, {**summary(state), 'reconcile_error': reason}


def broker_state() -> str:
    """Compatibility wrapper for callers that only need the state value."""
    return broker_state_info()[0]


def log_control_refusal(action: str, status: str, details: dict) -> Path:
    now = datetime.now(ZoneInfo('Asia/Kolkata'))
    directory = ROOT / 'live' / 'logs' / 'telegram'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'control_{now:%Y-%m-%d}.jsonl'
    record = {'at': now.isoformat(timespec='seconds'), 'event': 'LIVE_CONTROL_REFUSED',
              'action': action, 'broker_state': status, 'details': details}
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
    return path


def refusal_message(action: str, status: str, details: dict, log_path: Path | None) -> str:
    parts = [f'Refusing {action}: Dhan broker state is not confirmed FLAT.',
             f'Local state: {status}.']
    quantity = details.get('last_broker_net_qty')
    if quantity is not None:
        parts.append(f'Dhan net quantity: {quantity}.')
    order_status = details.get('last_broker_order_status') or details.get('dhan_order_status')
    if order_status:
        order_id = details.get('dhan_order_id') or details.get('previous_order_id')
        parts.append(f'Last order: {order_status}' + (f' (ID {order_id}).' if order_id else '.'))
    order_error = details.get('dhan_order_error') or details.get('previous_order_error')
    error_code = details.get('dhan_order_error_code') or details.get('previous_order_error_code')
    if order_error or error_code:
        parts.append('Dhan rejection: ' + ' '.join(
            str(value) for value in (error_code, order_error) if value)[:300] + '.')
    unresolved = details.get('unresolved_orders')
    if unresolved:
        statuses = ', '.join(str(order.get('orderStatus', 'UNKNOWN')) for order in unresolved[:5])
        parts.append(f'Unresolved Dhan order(s): {statuses}.')
    reason = details.get('last_reconcile_reason')
    if reason:
        parts.append(f'Reconcile: {reason}.')
    reconcile_error = details.get('reconcile_error')
    if reconcile_error:
        parts.append(f'Dhan check issue: {reconcile_error}.')
    if log_path is not None:
        parts.append(f'Details logged: {log_path}.')
    else:
        parts.append('The control log could not be written; inspect listener permissions.')
    return ' '.join(parts)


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

    def require_flat_broker(self, action: str, chat_id: int) -> bool:
        status, details = broker_state_info()
        if status == 'FLAT':
            return True
        try:
            log_path = log_control_refusal(action, status, details)
        except OSError as exc:
            print(f'Could not write live-control refusal log: {type(exc).__name__}', flush=True)
            log_path = None
        self.send(chat_id, refusal_message(action, status, details, log_path))
        return False

    def start_mode(self, mode: str, chat_id: int) -> None:
        state, current = bot_status()
        if state == 'unknown':
            self.send(chat_id, 'Cannot verify the Pullback tmux session. Check the workspace server.')
            return
        if state == 'running' and current == mode:
            self.send(chat_id, f'Pullback is already running in {mode} mode.')
            return
        if mode == 'live' and not self.require_flat_broker('start live mode', chat_id):
            return
        if mode == 'paper' and state == 'stopped' and not self.require_flat_broker('start paper mode', chat_id):
            return
        if state == 'running' and current == 'live' and not self.require_flat_broker('switch from live mode', chat_id):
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
        if mode == 'live' and not self.require_flat_broker('stop live mode', chat_id):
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
