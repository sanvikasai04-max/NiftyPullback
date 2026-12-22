"""One-off live CE smoke trade managed by NIFTY spot SL/target thresholds.

This script uses the same Broker entry/exit methods as the live monitor. It is
intentionally opt-in: without --execute-live it only checks threshold math.
The NIFTY levels are watched from Dhan LTP and exits are market option orders.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, time as clock_time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from broker import API, Broker, atomic_json

IST = ZoneInfo('Asia/Kolkata')
ROOT = Path(__file__).resolve().parents[1]
STOP_POINTS = 10.0
TARGET_POINTS = 10.0
POLL_SECONDS = 2.0


def trigger_reason(entry: float, spot: float):
    """Return the first fixed NIFTY threshold touched for a CE entry."""
    if spot <= entry - STOP_POINTS:
        return 'NIFTY_STOP'
    if spot >= entry + TARGET_POINTS:
        return 'NIFTY_TARGET'
    return None


def log_event(path: Path, event: str, **fields):
    now = datetime.now(IST)
    record = {'logged_at': now.isoformat(timespec='seconds'), 'event': event, **fields}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
    print(json.dumps(record, separators=(',', ':'), allow_nan=False), flush=True)


def live_nifty_ltp(http, client_id: str, token: str):
    response = http.post(API + '/marketfeed/ltp',
        headers={'access-token': token, 'client-id': client_id,
                 'Content-Type': 'application/json', 'Accept': 'application/json'},
        json={'IDX_I': [13]}, timeout=6)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or data.get('status') != 'success':
        raise RuntimeError('Dhan NIFTY LTP request failed')
    try:
        spot = float(data['data']['IDX_I']['13']['last_price'])
    except (KeyError, TypeError, ValueError):
        raise RuntimeError('Dhan response did not contain NIFTY LTP') from None
    if not (spot > 0):
        raise RuntimeError('Dhan returned an invalid NIFTY LTP')
    return spot


def assert_live_mux():
    import subprocess
    result = subprocess.run(['tmux', 'show-option', '-v', '-t', 'nifty_pullback', '@nifty_mode'],
                            capture_output=True, text=True, timeout=5)
    if result.returncode or result.stdout.strip() != 'live':
        raise RuntimeError('The NIFTY tmux session is not marked LIVE')
    panes = subprocess.run(['tmux', 'list-panes', '-t', 'nifty_pullback',
                            '-F', '#{window_name} #{pane_current_command}'],
                           capture_output=True, text=True, timeout=5)
    if panes.returncode:
        raise RuntimeError('Cannot inspect live tmux panes')
    if any(line.startswith('live ') for line in panes.stdout.splitlines()):
        raise RuntimeError('Stop the regular live signal monitor before this one-off test')


def open_nifty_positions(broker, master: Path):
    positions = broker._request('GET', '/positions')
    if not isinstance(positions, list):
        raise RuntimeError('Cannot verify current Dhan positions')
    ids = set(pd.read_csv(master, dtype=str).SEM_SMST_SECURITY_ID.astype(str))
    return [p for p in positions
            if str(p.get('securityId')) in ids and p.get('exchangeSegment') == 'NSE_FNO'
            and p.get('productType') == 'INTRADAY' and int(p.get('netQty') or 0) != 0]


def wait_for_open(broker, event, log_path, request_path):
    while True:
        state = broker.reconcile()
        if state.get('identity') != '|'.join(str(event.get(k, '')) for k in ('date', 'entry_time', 'side', 'setup')):
            raise RuntimeError('Broker state no longer matches this test entry')
        if state.get('status') == 'OPEN':
            return state
        if state.get('status') == 'FLAT':
            atomic_json(request_path, {'status': 'REJECTED_OR_NOT_FILLED', 'event': event})
            raise RuntimeError('Dhan did not establish the test position; no retry sent')
        log_event(log_path, 'ENTRY_WAITING_FOR_FILL', status=state.get('status'))
        time.sleep(POLL_SECONDS)


def exit_and_confirm(broker, event, log_path, request_path, reason, spot):
    log_event(log_path, 'EXIT_TRIGGERED', reason=reason, spot=spot)
    atomic_json(request_path, {'status': 'EXIT_REQUESTED', 'event': event,
                               'reason': reason, 'last_spot': spot})
    exit_event = {**event, 'action': 'EXIT', 'reason': reason}
    state = broker.handle({}, exit_event)
    while state.get('status') != 'FLAT':
        log_event(log_path, 'EXIT_WAITING_FOR_CONFIRMATION', status=state.get('status'))
        time.sleep(POLL_SECONDS)
        state = broker.reconcile()
        if state.get('status') == 'OPEN':
            raise RuntimeError('Dhan exit is unresolved; inspect the broker order before retrying')
    atomic_json(request_path, {'status': 'CLOSED', 'event': event,
                               'reason': reason, 'exit_spot': spot})
    log_event(log_path, 'EXIT_CONFIRMED', reason=reason, spot=spot, broker_status='FLAT')


def run_live():
    now = datetime.now(IST)
    if now.weekday() >= 5 or not (clock_time(9, 15) <= now.time().replace(tzinfo=None) < clock_time(15, 10)):
        raise RuntimeError('Live test must start during the NIFTY intraday session before 15:10 IST')
    assert_live_mux()
    client_id = os.environ.get('DHAN_TRADE_CLIENT_ID', '')
    token = os.environ.get('DHAN_TRADE_ACCESS_TOKEN', '')
    if not client_id or not token:
        raise RuntimeError('Live Dhan credentials are not available from the server config')
    data_client_id = (os.environ.get('DHAN_DATA_CLIENT_ID') or
                      os.environ.get('DHAN_CLIENT_ID') or client_id)
    data_token = (os.environ.get('DHAN_DATA_ACCESS_TOKEN') or
                  os.environ.get('DHAN_ACCESS_TOKEN') or token)
    master = ROOT / 'live/broker_data/nifty_options.csv'
    broker = Broker(client_id, token, master, ROOT/'live/state/broker_order.json')
    state = broker.reconcile()
    if state.get('status') != 'FLAT':
        raise RuntimeError('Bot broker state is not FLAT; refusing a second trade')
    positions = open_nifty_positions(broker, master)
    if positions:
        raise RuntimeError('A NIFTY intraday option position already exists; refusing a second trade')

    day = now.strftime('%Y-%m-%d')
    request_path = ROOT/f'live/state/manual_ce_test_{day}.json'
    if request_path.exists():
        raise RuntimeError('A manual CE test request already exists today; refusing to repeat it')
    log_path = ROOT/f'live/logs/manual_ce_test_{day}.jsonl'
    http = requests.Session()
    entry_spot = live_nifty_ltp(http, data_client_id, data_token)
    entry_time = datetime.now(IST)
    event = {'action': 'BUY_OPTION', 'date': day, 'entry_time': entry_time.strftime('%H:%M:%S'),
             'side': 'CE', 'setup': 'MANUAL_TEST', 'entry': entry_spot,
             'sl': entry_spot - STOP_POINTS}
    levels = {'stop': entry_spot - STOP_POINTS, 'target': entry_spot + TARGET_POINTS}
    request = {'status': 'ENTRY_REQUESTED', 'event': event, 'levels': levels,
               'one_lot': True, 'created_at': entry_time.isoformat(timespec='seconds')}
    atomic_json(request_path, request)
    log_event(log_path, 'ENTRY_REQUESTED', side='CE', nifty_entry=entry_spot,
              stop=levels['stop'], target=levels['target'], quantity='one lot')
    try:
        submitted = broker.handle({}, event)
    except Exception:
        atomic_json(request_path, {'status': 'ENTRY_UNCERTAIN', 'event': event, 'levels': levels})
        log_event(log_path, 'ENTRY_UNCERTAIN', detail='Inspect Dhan order and broker state; no retry sent')
        raise
    contract = submitted.get('contract', {})
    atomic_json(request_path, {'status': submitted.get('status'), 'event': event,
                               'levels': levels, 'contract': contract})
    log_event(log_path, 'ENTRY_SUBMITTED', broker_status=submitted.get('status'),
              symbol=contract.get('symbol'), quantity=contract.get('quantity'),
              nifty_entry=entry_spot, stop=levels['stop'], target=levels['target'])

    state = wait_for_open(broker, event, log_path, request_path)
    contract = state['contract']
    atomic_json(request_path, {'status': 'OPEN', 'event': event, 'levels': levels,
                               'contract': contract})
    log_event(log_path, 'ENTRY_CONFIRMED', symbol=contract['symbol'],
              quantity=contract['quantity'], nifty_entry=entry_spot,
              stop=levels['stop'], target=levels['target'])

    failures = 0
    while True:
        current = datetime.now(IST)
        if current.time().replace(tzinfo=None) >= clock_time(15, 10):
            exit_and_confirm(broker, event, log_path, request_path, 'TIME_EXIT', entry_spot)
            return
        try:
            spot = live_nifty_ltp(http, data_client_id, data_token)
            failures = 0
        except Exception as exc:
            failures += 1
            log_event(log_path, 'LTP_ERROR', count=failures, error=type(exc).__name__)
            if failures >= 3:
                exit_and_confirm(broker, event, log_path, request_path, 'LTP_UNAVAILABLE_EXIT', entry_spot)
                return
            time.sleep(POLL_SECONDS)
            continue
        reason = trigger_reason(entry_spot, spot)
        log_event(log_path, 'NIFTY_MARK', spot=spot, entry=entry_spot,
                  stop=levels['stop'], target=levels['target'])
        if reason:
            exit_and_confirm(broker, event, log_path, request_path, reason, spot)
            return
        time.sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-live', action='store_true', help='Submit one live one-lot NIFTY CE market order')
    parser.add_argument('--self-check', action='store_true', help='Check the fixed NIFTY threshold arithmetic only')
    args = parser.parse_args()
    if args.self_check:
        assert trigger_reason(25000.0, 24989.99) == 'NIFTY_STOP'
        assert trigger_reason(25000.0, 25010.0) == 'NIFTY_TARGET'
        assert trigger_reason(25000.0, 25005.0) is None
        print('NIFTY fixed SL/target threshold self-check passed')
        return
    if not args.execute_live:
        parser.error('Pass --execute-live to place the one-lot CE test order')
    run_live()


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'LIVE_TEST_STOPPED: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
