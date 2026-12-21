"""Exercise detached launcher commands with a fake tmux; no real sessions."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


BASH = shutil.which('bash')
if BASH is None and Path(r'C:\Program Files\Git\bin\bash.exe').is_file():
    BASH = r'C:\Program Files\Git\bin\bash.exe'


@unittest.skipUnless(BASH, 'Bash is required')
class LauncherTests(unittest.TestCase):
    def run_launcher(self, exists, script='nifty_pullback_monitor.sh', arguments=None, input_text=None, pane_gone=False):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            fake = root/'tmux'
            fake.write_text(
                '#!/usr/bin/env bash\n'
                'printf "%s\\0" "$@" >> "$MOCK_CALLS"\n'
                'case "$1" in\n'
                ' has-session) [[ ! -f "$MOCK_STOPPED" ]] || exit 1; exit "$MOCK_EXISTS" ;;\n'
                ' list-panes) echo "%17"; if [[ "$MOCK_PANE_GONE" == 1 ]]; then : > "$MOCK_STOPPED"; fi; exit 0 ;;\n'
                ' send-keys) [[ "$3" == "%17" ]] || { echo "invalid pane target" >&2; exit 1; }; '
                'if [[ "$MOCK_PANE_GONE" == 1 ]]; then echo "cant find pane" >&2; exit 1; fi; : > "$MOCK_STOPPED"; exit 0 ;;\n'
                ' new-session) echo "@4"; exit 0 ;;\n'
                ' list-windows) printf "nifty_fetch\\npaper\\n"; exit 0 ;;\n'
                ' capture-pane) echo "mock worker output"; exit 0 ;;\n'
                ' show-option) echo paper; exit 0 ;;\n'
                ' set-option|new-window|select-window|attach-session|switch-client|kill-session) exit 0 ;;\n'
                ' *) exit 2 ;;\n'
                'esac\n', encoding='utf-8', newline='\n')
            fake.chmod(0o755)
            if os.name == 'nt':
                # Git Bash's external mkdir cannot traverse the sandbox's
                # Windows path mapping. Python precreates the test directory;
                # only tmux command construction is under test here.
                mkdir = root/'mkdir'
                mkdir.write_text('#!/usr/bin/env bash\nexit 0\n', newline='\n')
                mkdir.chmod(0o755)
            config = root/'credentials.sh'
            config.write_text('export TELEGRAM_BOT_TOKEN="dummy-secret-token"\n'
                              'export TELEGRAM_CHAT_ID="dummy-chat-id"\n', newline='\n')
            calls = root/'calls'
            (root/'logs').mkdir()
            env = os.environ.copy()
            env.update(MOCK_DIR=root.as_posix(), MOCK_CALLS=calls.as_posix(), MOCK_STOPPED=(root/'stopped').as_posix(),
                       MOCK_PANE_GONE='1' if pane_gone else '0',
                       MOCK_EXISTS='0' if exists else '1',
                       MONITOR_ENV_FILE=config.as_posix(),
                       NIFTY_MONITOR_LOG_DIR=(root/'logs').as_posix(),
                       NIFTY_MONITOR_STATE_DB=(root/'state.sqlite3').as_posix(),
                       NIFTY_MONITOR_TMUX_SESSION='nifty_pullback_test',
                       PYTHON_BIN=sys.executable.replace('\\','/'),
                       LAUNCHER=(Path(__file__).parent/script).resolve().as_posix())
            prefix = 'mock_bin="$(cygpath -u "$MOCK_DIR")"; ' if os.name == 'nt' else 'mock_bin="$MOCK_DIR"; '
            if os.name == 'nt':
                for key in ('NIFTY_MONITOR_LOG_DIR','NIFTY_MONITOR_STATE_DB'):
                    prefix += 'export '+key+'="$(cygpath -u "$'+key+'")"; '
            if arguments is None:
                arguments = ['--background','--dry-run'] if script=='nifty_pullback_monitor.sh' else []
            result = subprocess.run([BASH, '-c', prefix+'export PATH="$mock_bin:$PATH"; cd "$MOCK_DIR"; bash "$LAUNCHER" "$@"','launcher_test',*arguments],
                                    env=env, capture_output=True, text=True, timeout=15, input=input_text)
            self.assertEqual(result.returncode,0,result.stderr)
            return result.stdout, calls.read_bytes().decode() if calls.exists() else ''

    def test_detached_session_keeps_credentials_out_of_commands(self):
        output, calls = self.run_launcher(False)
        self.assertIn('Started detached tmux session',output)
        self.assertIn('new-session\x00-d\x00-s\x00nifty_pullback_test',calls)
        self.assertIn('--dry-run',calls)
        self.assertNotIn('--background',calls)
        self.assertNotIn('dummy-secret-token',calls)
        self.assertNotIn('dummy-chat-id',calls)
        self.assertIn('MONITOR_ENV_FILE',calls)
        self.assertIn('set-option\x00-w\x00-t\x00@4',calls)

    def test_existing_session_is_not_started_twice(self):
        output, calls = self.run_launcher(True)
        self.assertIn('already exists',output)
        self.assertNotIn('new-session',calls)

    def test_root_start_launches_both_windows_in_background(self):
        output,calls = self.run_launcher(False,'../start_mux.sh',arguments=['paper'])
        self.assertIn('Started NIFTY paper mode',output)
        self.assertIn('new-session\x00-d\x00-s\x00nifty_pullback_test',calls)
        self.assertIn('new-window\x00-t\x00nifty_pullback_test',calls)
        self.assertNotIn('attach-session',calls)
        self.assertNotIn('switch-client',calls)
        self.assertIn('bash tmux_monitor.sh',output)

    def test_root_stop_targets_only_own_session(self):
        output,calls = self.run_launcher(True,'../stop_mux.sh',arguments=[],pane_gone=True)
        self.assertIn('Stopped NIFTY mux',output)
        self.assertIn('list-panes\x00-s\x00-t\x00=nifty_pullback_test',calls)
        self.assertIn('send-keys\x00-t\x00%17\x00C-c',calls)
        self.assertNotIn('\x00=live\x00',calls)
        self.assertNotIn('\x00=entry\x00',calls)

    def test_monitor_command_reads_background_panes_without_attaching(self):
        output,calls = self.run_launcher(True,'../tmux_monitor.sh',arguments=[])
        self.assertIn('nifty_fetch',output)
        self.assertIn('mock worker output',output)
        self.assertIn('No log yet.',output)
        self.assertNotIn('attach-session',calls)

    def test_stopping_an_absent_monitor_is_harmless(self):
        output,calls = self.run_launcher(False,'../stop_mux.sh',arguments=[])
        self.assertIn('not running',output)
        self.assertNotIn('send-keys',calls)
        self.assertNotIn('kill-session',calls)

    def test_tmux_preserves_callers_directory_for_relative_paths(self):
        output,calls = self.run_launcher(False,arguments=['--background','--file','relative feed.xlsx'])
        argv = calls.split('\x00')
        working_directory = argv[argv.index('-c')+1]
        self.assertRegex(working_directory.replace('\\','/'),r'/live/tmp[^/]*$')
        self.assertIn('relative',calls)
        self.assertIn('feed.xlsx',calls)


if __name__ == '__main__':
    unittest.main()
