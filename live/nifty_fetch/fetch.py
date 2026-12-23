"""Append completed NIFTY 1-minute OHLC to this bot's private workbook.

The reference workbook is read for initial history only. It is never written.
"""
from __future__ import annotations

import argparse
import calendar
import json
import os
import re
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

IST = ZoneInfo('Asia/Kolkata')
COLUMNS = ['datetime', 'open', 'high', 'low', 'close']
HERE = Path(__file__).resolve().parent
LOG_DIR = HERE.parent / 'logs' / 'nifty_fetch'
LATEST_CANDLES = HERE.parent / 'state' / 'latest_nifty_candles.json'


class DhanCandleError(RuntimeError):
    """A sanitized Dhan response suitable for the local fetch log."""


def failure_detail(response):
    if not isinstance(response, dict):
        return 'invalid response type'
    remarks = response.get('remarks') or {}
    if not isinstance(remarks, dict):
        remarks = {'error_message': remarks}
    parts = [response.get('errorCode'), remarks.get('error_code'),
             remarks.get('error_type'), remarks.get('error_message')]
    detail = ' | '.join(str(part) for part in parts if part not in (None, '')) or 'no error details'
    detail = re.sub(r'[A-Za-z0-9_-]{30,}', '[redacted]', detail)
    return re.sub(r'[^A-Za-z0-9 .:|_\[\]-]', ' ', detail)[:180]


def log_event(event: str, **fields):
    now = datetime.now(IST)
    record = {'logged_at': now.isoformat(timespec='seconds'), 'event': event, **fields}
    line = json.dumps(record, allow_nan=False, separators=(',', ':'))
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / f'nifty_fetch_{now:%Y-%m-%d}.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')
    print(line, flush=True)


def seed(reference: Path, output: Path) -> pd.DataFrame:
    if output.exists():
        frame = pd.read_excel(output, sheet_name='1min', engine='openpyxl')
    else:
        private_seed = output.parent / f'seed_{output.name}'
        source = private_seed if private_seed.is_file() else reference / output.name
        frame = pd.read_excel(source, sheet_name='1min', engine='openpyxl') if source.exists() else pd.DataFrame(columns=COLUMNS)
    frame.columns = frame.columns.astype(str).str.strip().str.lower()
    frame = frame[COLUMNS].copy()
    frame['datetime'] = pd.to_datetime(frame.datetime, format='mixed', dayfirst=True, errors='raise')
    if frame.datetime.duplicated().any():
        raise ValueError('Duplicate stored NIFTY minutes; workbook left unchanged')
    return frame.sort_values('datetime').reset_index(drop=True)


def parse_rows(response, start, end):
    if not isinstance(response, dict) or response.get('status') != 'success' or not isinstance(response.get('data'), dict):
        raise DhanCandleError('Dhan NIFTY candle request failed: '+failure_detail(response))
    data = response['data']
    stamps = data.get('timestamp') or data.get('start_Time') or []
    for key in ('open', 'high', 'low', 'close'):
        if len(data.get(key, [])) != len(stamps):
            raise ValueError('Incomplete Dhan OHLC response')
    raw = pd.DatetimeIndex(pd.to_datetime(stamps, unit='s', errors='raise'))
    choices = [raw.tz_localize('UTC').tz_convert(IST).tz_localize(None), raw]
    times = max(choices, key=lambda x: ((x >= start) & (x < end)).sum())
    frame = pd.DataFrame({'datetime': times, **{k: data[k] for k in COLUMNS[1:]}})
    frame = frame[(frame.datetime >= start) & (frame.datetime < end)].copy()
    if frame.datetime.duplicated().any():
        raise ValueError('Duplicate API NIFTY minutes')
    for key in COLUMNS[1:]:
        frame[key] = pd.to_numeric(frame[key], errors='raise')
    if (frame[COLUMNS[1:]] <= 0).any().any() or (frame.high < frame[['open','close','low']].max(axis=1)).any() or (frame.low > frame[['open','close','high']].min(axis=1)).any():
        raise ValueError('Invalid API NIFTY OHLC')
    return frame


def write_atomic(frame: pd.DataFrame, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.nifty-', suffix='.xlsx', dir=output.parent)
    os.close(fd)
    try:
        frame.to_excel(temp, sheet_name='1min', index=False, engine='openpyxl')
        os.replace(temp, output)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def write_latest_candles(rows: pd.DataFrame):
    """Publish just-saved candles for the live stop check before XLSX parsing."""
    LATEST_CANDLES.parent.mkdir(parents=True, exist_ok=True)
    payload = {'saved_at': datetime.now(IST).isoformat(timespec='milliseconds'),
               'candles': [{'datetime': row.datetime.strftime('%Y-%m-%d %H:%M:%S'),
                            'open': float(row.open), 'high': float(row.high),
                            'low': float(row.low), 'close': float(row.close)}
                           for row in rows.sort_values('datetime').itertuples(index=False)]}
    fd, temp = tempfile.mkstemp(prefix='.latest-nifty-', suffix='.json', dir=LATEST_CANDLES.parent)
    os.close(fd)
    try:
        Path(temp).write_text(json.dumps(payload, allow_nan=False), encoding='utf-8')
        os.replace(temp, LATEST_CANDLES)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def fetch_once(client, reference: Path, output: Path, now: datetime, on_saved=None, diagnostics=None):
    # At a month/year boundary the monitor needs the previous complete day.
    # Seed a private prior-month copy if this bot was not running then.
    previous_month = pd.Timestamp(now.astimezone(IST).replace(tzinfo=None)).replace(day=1) - pd.Timedelta(days=1)
    previous_output = output.parent / f'nifty_{previous_month.year}_{calendar.month_abbr[previous_month.month].lower()}_1min.xlsx'
    if not previous_output.exists() and (reference / previous_output.name).is_file():
        previous = seed(reference, previous_output)
        write_atomic(previous, previous_output)
    old = seed(reference, output)
    if not output.exists() and not old.empty:
        write_atomic(old, output)
    boundary = pd.Timestamp(now.astimezone(IST).replace(tzinfo=None)).floor('min')
    month_start = boundary.replace(day=1, hour=0, minute=0)
    # Query from the earliest missing completed minute today. Preserve all
    # stored candles; the API may return overlapping rows during backfill.
    relevant = old[(old.datetime >= month_start) & (old.datetime < boundary)]
    start = relevant.datetime.max() + pd.Timedelta(minutes=1) if not relevant.empty else month_start
    today_open = boundary.replace(hour=9, minute=15)
    today_end = min(boundary, today_open + pd.Timedelta(minutes=375))
    if today_end > today_open:
        expected = pd.date_range(today_open, today_end - pd.Timedelta(minutes=1), freq='min')
        missing = expected.difference(pd.DatetimeIndex(old.datetime))
        if len(missing):
            start = missing.min()
    start = max(start, boundary - pd.Timedelta(days=89))
    # Dhan's from_date boundary may be exclusive. Include the preceding minute
    # in the request, then retain only candles from `start` onward below.
    request_start = start - pd.Timedelta(minutes=1)
    if diagnostics is not None:
        diagnostics.update(from_date=request_start.strftime('%Y-%m-%d %H:%M:%S'),
                           first_needed=start.strftime('%Y-%m-%d %H:%M:%S'),
                           to_date=boundary.strftime('%Y-%m-%d %H:%M:%S'),
                           latest_stored=old.datetime.max().strftime('%Y-%m-%d %H:%M:%S') if not old.empty else None)
    if start >= boundary:
        return 0
    response = client.intraday_minute_data(security_id='13', exchange_segment='IDX_I',
        instrument_type='INDEX', from_date=request_start.strftime('%Y-%m-%d %H:%M:%S'),
        to_date=boundary.strftime('%Y-%m-%d %H:%M:%S'), interval=1, oi=False)
    if diagnostics is not None and isinstance(response, dict) and isinstance(response.get('data'), dict):
        data = response['data']
        diagnostics['api_rows'] = len(data.get('timestamp') or data.get('start_Time') or [])
    rows = parse_rows(response, start, boundary)
    if diagnostics is not None:
        diagnostics['in_range_rows'] = len(rows)
    rows = rows[rows.datetime.dt.strftime('%H:%M').between('09:15','15:29')]
    rows = rows[~rows.datetime.isin(old.datetime)]
    if rows.empty:
        return 0
    combined = pd.concat([old, rows], ignore_index=True).sort_values('datetime')
    if combined.datetime.duplicated().any():
        raise ValueError('Overlapping NIFTY candle; workbook left unchanged')
    try:
        write_latest_candles(rows)
    except (OSError, TypeError, ValueError) as exc:
        if on_saved is not None:
            on_saved('FAST_HANDOFF_ERROR', error_type=type(exc).__name__)
    write_atomic(combined, output)
    if on_saved is not None:
        for row in rows.sort_values('datetime').itertuples(index=False):
            on_saved('CANDLE_SAVED', candle_time=row.datetime.strftime('%Y-%m-%d %H:%M:%S'),
                     open=float(row.open), high=float(row.high), low=float(row.low),
                     close=float(row.close), workbook=str(output))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=HERE)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--eod-compare', action='store_true', help='Run the separate EOD audit now and exit')
    parser.add_argument('--date', help='Trading date for --eod-compare (YYYY-MM-DD; default today IST)')
    args = parser.parse_args()
    client_id = (os.environ.get('DHAN_DATA_CLIENT_ID') or os.environ.get('DHAN_CLIENT_ID') or
                 os.environ.get('DHAN_TRADE_CLIENT_ID'))
    token = (os.environ.get('DHAN_DATA_ACCESS_TOKEN') or os.environ.get('DHAN_ACCESS_TOKEN') or
             os.environ.get('DHAN_TRADE_ACCESS_TOKEN'))
    if not client_id or not token:
        parser.error('Set DHAN_DATA_CLIENT_ID and DHAN_DATA_ACCESS_TOKEN (or DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN)')
    from dhanhq import DhanContext, dhanhq
    client = dhanhq(DhanContext(client_id, token))
    def run_eod(day):
        from eod_compare import notify_once, run, telegram_message
        output = args.output_dir / f'nifty_{day.year}_{calendar.month_abbr[day.month].lower()}_1min.xlsx'
        temp = args.output_dir / f'one_dayfetch_end_of_day_{day}.xlsx'
        report = LOG_DIR / f'eod_compare_{day}.csv'
        try:
            result = run(client, day, output, temp, report)
            log_event('EOD_COMPARE', **result)
            send_time = datetime.now(IST)
            if day != send_time.date() or send_time.strftime('%H:%M') < '15:30':
                log_event('EOD_TELEGRAM_SKIPPED', day=str(day), reason='only today after 15:30 IST')
                return
            try:
                sent = notify_once(result, HERE.parent / 'state')
                if sent:
                    telegram_dir = HERE.parent / 'logs' / 'telegram'
                    telegram_dir.mkdir(parents=True, exist_ok=True)
                    with (telegram_dir / f'telegram_{day}.txt').open('a', encoding='utf-8') as stream:
                        stream.write(f'[{datetime.now(IST):%Y-%m-%d %H:%M:%S} IST] EOD_COMPARE_SENT\n{telegram_message(result)}\n\n')
                log_event('EOD_TELEGRAM_SENT' if sent else 'EOD_TELEGRAM_ALREADY_CLAIMED', day=str(day))
            except Exception as exc:
                log_event('EOD_TELEGRAM_DELIVERY_UNKNOWN', day=str(day), error_type=type(exc).__name__)
        except Exception as exc:
            fields = {'day': str(day), 'error_type': type(exc).__name__}
            if isinstance(exc, DhanCandleError):
                fields['reason'] = str(exc)
            log_event('EOD_COMPARE_ERROR', **fields)
            if args.eod_compare:
                raise SystemExit(1) from exc
    if args.eod_compare:
        day = datetime.strptime(args.date, '%Y-%m-%d').date() if args.date else datetime.now(IST).date()
        run_eod(day)
        return
    # A fresh launch waits for the next wall-clock minute, rather than
    # issuing an unscheduled request midway through a candle.
    if not args.once:
        launch_time = datetime.now(IST)
        if launch_time.second:
            first_run = launch_time.replace(second=0, microsecond=0) + timedelta(minutes=1)
            time.sleep(max(0, (first_run-datetime.now(IST)).total_seconds()))
    while True:
        now = datetime.now(IST)
        if not args.once and now.strftime('%H:%M') > '15:31':
            if now.weekday() < 5:
                run_eod(now.date())
            print('NIFTY fetch stopped after market session', flush=True)
            return
        if now.weekday() < 5 and '09:16' <= now.strftime('%H:%M') <= '15:31':
            output = args.output_dir / f'nifty_{now.year}_{calendar.month_abbr[now.month].lower()}_1min.xlsx'
            cycle_started_at = datetime.now(IST)
            cycle_started = time.perf_counter()
            diagnostics = {}
            try:
                count = fetch_once(client, args.reference, output, now, on_saved=log_event, diagnostics=diagnostics)
                if count == 0:
                    log_event('NO_NEW_CANDLE', expected_through=(now.replace(second=0,microsecond=0)-timedelta(minutes=1)).strftime('%Y-%m-%d %H:%M:%S'), workbook=str(output), **diagnostics)
                log_event('FETCH_CYCLE', saved_candles=count,
                          started_at=cycle_started_at.isoformat(timespec='milliseconds'),
                          finished_at=datetime.now(IST).isoformat(timespec='milliseconds'),
                          duration_ms=round((time.perf_counter()-cycle_started)*1000),
                          workbook=str(output), **diagnostics)
            except Exception as exc:
                fields = {'error_type': type(exc).__name__, 'workbook': str(output)}
                if isinstance(exc, DhanCandleError):
                    fields['reason'] = str(exc)
                log_event('FETCH_ERROR', **fields)
                log_event('FETCH_CYCLE', saved_candles=0, failed=True,
                          started_at=cycle_started_at.isoformat(timespec='milliseconds'),
                          finished_at=datetime.now(IST).isoformat(timespec='milliseconds'),
                          duration_ms=round((time.perf_counter()-cycle_started)*1000),
                          workbook=str(output), **diagnostics)
        if args.once:
            return
        current = datetime.now(IST)
        next_run = current.replace(second=0, microsecond=0) + timedelta(minutes=1)
        time.sleep(max(0, (next_run-current).total_seconds()))


if __name__ == '__main__':
    main()
