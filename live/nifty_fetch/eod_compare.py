"""Fetch an independent NIFTY day snapshot and audit the live workbook."""
from __future__ import annotations

import json
import os
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

from fetch import COLUMNS, parse_rows, write_atomic


def compare_frames(live: pd.DataFrame, snapshot: pd.DataFrame, trading_day: date) -> pd.DataFrame:
    start = pd.Timestamp(f'{trading_day} 09:15:00')
    end = pd.Timestamp(f'{trading_day} 15:10:00')
    labels = pd.DataFrame({'datetime': pd.date_range(start, end, freq='min')})
    def normalize(frame: pd.DataFrame, side: str) -> pd.DataFrame:
        frame = frame[COLUMNS].copy()
        frame['datetime'] = pd.to_datetime(frame['datetime'], format='mixed', dayfirst=True)
        frame = frame[frame.datetime.between(start, end)]
        if frame.datetime.duplicated().any():
            raise ValueError(f'Duplicate {side} NIFTY minutes')
        return frame.rename(columns={name: f'{side}_{name}' for name in COLUMNS[1:]})
    report = labels.merge(normalize(live, 'live'), on='datetime', how='left')
    report = report.merge(normalize(snapshot, 'eod'), on='datetime', how='left')
    live_cols = [f'live_{name}' for name in COLUMNS[1:]]
    eod_cols = [f'eod_{name}' for name in COLUMNS[1:]]
    missing_live = report[live_cols].isna().any(axis=1)
    missing_eod = report[eod_cols].isna().any(axis=1)
    prices_match = pd.Series(True, index=report.index)
    differing = pd.Series('', index=report.index, dtype='object')
    for name in COLUMNS[1:]:
        same = (report[f'live_{name}'] - report[f'eod_{name}']).abs().le(0.00001)
        differing = differing + (~same & ~missing_live & ~missing_eod).map({True: name.upper() + ' ', False: ''})
        prices_match &= same
    report['different_fields'] = differing.str.strip()
    report['result'] = 'MATCH'
    report.loc[~prices_match, 'result'] = 'PRICE_MISMATCH'
    report.loc[missing_eod, 'result'] = 'MISSING_EOD'
    report.loc[missing_live, 'result'] = 'MISSING_LIVE'
    report.loc[missing_live & missing_eod, 'result'] = 'MISSING_BOTH'
    return report


def run(client, trading_day: date, live_path: Path, temp_path: Path, report_path: Path) -> dict:
    if not live_path.is_file():
        raise FileNotFoundError(f'Live NIFTY workbook missing: {live_path}')
    from_date = f'{trading_day} 09:14:00'
    to_date = f'{trading_day} 15:12:00'
    response = client.intraday_minute_data(
        security_id='13', exchange_segment='IDX_I', instrument_type='INDEX',
        interval=1, from_date=from_date, to_date=to_date, oi=False)
    snapshot = parse_rows(response, pd.Timestamp(f'{trading_day} 09:15:00'),
                          pd.Timestamp(f'{trading_day} 15:11:00'))
    snapshot = snapshot.sort_values('datetime').reset_index(drop=True)
    if snapshot.empty:
        raise ValueError('Dhan returned no 09:15-15:10 NIFTY candles for EOD audit')
    live = pd.read_excel(live_path, sheet_name='1min', engine='openpyxl')
    report = compare_frames(live, snapshot, trading_day)
    # Neither output aliases or modifies the live workbook.
    if temp_path.resolve() == live_path.resolve() or report_path.resolve() == live_path.resolve():
        raise ValueError('EOD output must not overwrite the live workbook')
    write_atomic(snapshot, temp_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(report_path, index=False)
    counts = {str(k): int(v) for k, v in report.result.value_counts().items()}
    bad_minutes = report.loc[report.result != 'MATCH', 'datetime'].dt.strftime('%H:%M').tolist()
    return {'day': str(trading_day), 'checked_minutes': len(report),
            'matches': counts.get('MATCH', 0),
            'mismatches': len(report) - counts.get('MATCH', 0),
            'price_mismatches': counts.get('PRICE_MISMATCH', 0),
            'missing_minutes': sum(v for k, v in counts.items() if k.startswith('MISSING_')),
            'bad_minutes': bad_minutes,
            'counts': counts, 'temp_workbook': str(temp_path),
            'report': str(report_path)}


def telegram_message(summary: dict) -> str:
    minutes = summary['bad_minutes']
    detail = ', '.join(minutes[:20]) + (' ...' if len(minutes) > 20 else '') if minutes else 'None'
    return (f'PULLBACK + ICT | NIFTY EOD CHECK | {summary["day"]}\n'
            'Compared: 09:15-15:10 IST (OHLC)\n'
            f'Matched: {summary["matches"]}/{summary["checked_minutes"]} minutes\n'
            f'Mismatched: {summary["mismatches"]} minutes '
            f'(OHLC differences: {summary["price_mismatches"]}; missing: {summary["missing_minutes"]})\n'
            f'Mismatch minutes: {detail}\n'
            f'Full details: {summary["report"]}')


def send_telegram(message: str) -> None:
    token = os.environ.get('TELEGRAM_BOT_TOKEN')
    chat = os.environ.get('TELEGRAM_CHAT_ID')
    if not token or not chat:
        raise ValueError('Telegram credentials missing from start_mux.sh')
    request = urllib.request.Request(
        'https://api.telegram.org/bot' + token + '/sendMessage',
        data=json.dumps({'chat_id': chat, 'text': message}).encode('utf-8'),
        headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            if not json.load(response).get('ok'):
                raise RuntimeError('Telegram rejected EOD message')
    except Exception:
        raise RuntimeError('Telegram EOD delivery unknown; credentials not logged') from None


def notify_once(summary: dict, marker_dir: Path, sender=send_telegram) -> bool:
    """Claim before sending so restart/manual rerun cannot send duplicate summaries."""
    marker_dir.mkdir(parents=True, exist_ok=True)
    marker = marker_dir / f'eod_telegram_{summary["day"]}.claimed'
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        stream.write(telegram_message(summary))
    sender(telegram_message(summary))
    return True
