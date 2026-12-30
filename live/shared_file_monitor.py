"""Read private NIFTY OHLC candles and route confirmed signals by mode.

Paper sends Telegram only; live requests Dhan option orders. Both use the
current workspace's live.decision() for NIFTY index entries and exits.
"""
from pathlib import Path
from datetime import datetime, timedelta, time as clock_time
from zoneinfo import ZoneInfo
import argparse
import calendar
import hashlib
import json
import logging
import os
import signal
import sqlite3
import sys
import time
import zipfile
import numpy as np
import pandas as pd
import requests
import live as adapter

IST = ZoneInfo('Asia/Kolkata')
ROOT = Path(__file__).resolve().parents[1]
OHLC = ['open', 'high', 'low', 'close']
MARK_TELEGRAM_INTERVAL_SECONDS = 60


class FeedError(ValueError):
    pass


class FeedUnavailable(FeedError):
    """The collector has not created or populated today's source yet."""
    pass


def session_phase(now, allow_weekend=False):
    now = now.astimezone(IST)
    if not allow_weekend and now.weekday() >= 5:
        return 'closed'
    if now.time().replace(tzinfo=None) >= clock_time(15, 30):
        return 'closed'
    if now.time().replace(tzinfo=None) < clock_time(9, 14):
        return 'waiting'
    return 'monitoring'


def select_files(directory, explicit, day):
    if explicit:
        paths = [Path(p).expanduser() for p in explicit]
    else:
        if directory is None:
            raise FeedError('Set NIFTY_DATA_DIR or supply --file with the shared CSV/XLSX path')
        previous = day.replace(day=1)-timedelta(days=1)
        periods = {(day.year, day.month), (previous.year, previous.month)}
        names = {name.lower(): number for number in range(1, 13)
                 for name in (calendar.month_name[number], calendar.month_abbr[number], str(number), f'{number:02d}')}
        names['sept'] = 9
        paths = []
        for path in Path(directory).glob('nifty_*_1min.*'):
            parts = path.stem.lower().split('_')
            if len(parts) != 4 or path.suffix.lower() not in ('.csv', '.xlsx'):
                continue
            try:
                period = (int(parts[1]), names[parts[2]])
            except (ValueError, KeyError):
                continue
            if period in periods:
                paths.append(path)
    if not paths or any(not p.is_file() for p in paths):
        raise FeedUnavailable('Shared candle file not found; waiting for collector')
    return sorted(paths)


def parse_times(values):
    # Reference workbooks use DD-MM-YYYY HH:MM; packaged CSVs use ISO.
    if pd.api.types.is_datetime64_any_dtype(values):
        parsed = pd.to_datetime(values, errors='raise')
    else:
        text = values.astype(str)
        iso = text.str.match(r'^\d{4}-\d{2}-\d{2}')
        result = []
        for mask, kwargs in ((iso, {'format': 'ISO8601'}), (~iso, {'format': 'mixed', 'dayfirst': True})):
            if mask.any():
                result.append(pd.to_datetime(text[mask], errors='raise', **kwargs))
        parsed = pd.concat(result).sort_index()
    if parsed.dt.tz is not None:
        parsed = parsed.dt.tz_convert(IST).dt.tz_localize(None)
    return parsed


class SharedFeed:
    def __init__(self, sheet='1min'):
        self.sheet, self.signature, self.cached = sheet, None, None
        self.read_at, self.updated_at = None, None

    def read(self, paths, latest_payload=None):
        signature = tuple((str(p.resolve()), p.stat().st_mtime_ns, p.stat().st_size) for p in paths)
        if self.cached is not None and latest_payload and latest_payload.get('candles'):
            try:
                recent = pd.DataFrame(latest_payload['candles'])[['datetime', *OHLC]].copy()
                recent['datetime'] = parse_times(recent.datetime)
                for column in OHLC:
                    recent[column] = pd.to_numeric(recent[column], errors='raise').astype(float)
                if (recent.datetime.isna().any() or
                        not recent.datetime.eq(recent.datetime.dt.floor('min')).all() or
                        recent.datetime.duplicated().any()):
                    raise FeedError('Fast candle handoff has invalid timestamps')
                if (not np.isfinite(recent[OHLC].to_numpy(float)).all() or
                        (recent[OHLC] <= 0).any().any() or
                        (recent.high < recent[['open','low','close']].max(axis=1)).any() or
                        (recent.low > recent[['open','high','close']].min(axis=1)).any()):
                    raise FeedError('Fast candle handoff has invalid OHLC values')
                existing = self.cached.set_index('datetime')
                overlap = recent[recent.datetime.isin(existing.index)]
                for row in overlap.itertuples(index=False):
                    old = existing.loc[row.datetime, OHLC].to_numpy(float)
                    new = np.asarray([getattr(row, column) for column in OHLC], dtype=float)
                    if not np.allclose(old, new, rtol=0, atol=1e-9):
                        raise FeedError('Fast candle handoff disagrees with cached history')
                additions = recent[~recent.datetime.isin(existing.index)]
                merged = self.cached
                if not additions.empty:
                    merged = (pd.concat([self.cached, additions], ignore_index=True)
                              .sort_values('datetime').reset_index(drop=True))
                latest_day = recent.datetime.dt.date.max()
                day_rows = merged[merged.datetime.dt.date == latest_day]
                latest_stamp = recent.datetime.max()
                complete_day = True
                if latest_stamp.strftime('%H:%M') >= '09:15' and latest_stamp.strftime('%H:%M') <= '15:29':
                    required = pd.date_range(latest_stamp.normalize()+pd.Timedelta(hours=9, minutes=15),
                                             latest_stamp, freq='min')
                    if day_rows.datetime.tolist() != required.tolist():
                        # The handoff may have skipped a backfilled candle; reload
                        # the workbook so the strategy still sees continuous history.
                        complete_day = False
                if complete_day:
                    self.cached = merged
                    self.signature = signature
                    self.read_at = datetime.now(IST).isoformat(timespec='seconds')
                    self.updated_at = str(latest_payload['saved_at'])
                    return self.cached
            except (KeyError, TypeError, ValueError) as exc:
                if isinstance(exc, FeedError):
                    raise
                raise FeedError('Fast candle handoff could not be loaded') from exc
        if signature == self.signature:
            return self.cached
        frames = []
        latest_label, latest_path = None, None
        for path in paths:
            if path.suffix.lower() == '.xlsx':
                frame = pd.read_excel(path, sheet_name=self.sheet, engine='openpyxl')
            elif path.suffix.lower() == '.csv':
                frame = pd.read_csv(path)
            else:
                raise FeedError('Only .csv and .xlsx candle sources are supported')
            frame.columns = frame.columns.astype(str).str.strip().str.lower()
            if not {'datetime', *OHLC}.issubset(frame.columns):
                raise FeedError('Source requires datetime, open, high, low, close columns')
            frame = frame[['datetime', *OHLC]].dropna(how='all').copy()
            if not frame.empty:
                frame['datetime'] = parse_times(frame.datetime)
                for column in OHLC:
                    frame[column] = pd.to_numeric(frame[column], errors='raise').astype(float)
                frames.append(frame)
                if latest_label is None or frame.datetime.max() > latest_label:
                    latest_label, latest_path = frame.datetime.max(), path
        current = tuple((str(p.resolve()), p.stat().st_mtime_ns, p.stat().st_size) for p in paths)
        if current != signature:
            raise FeedError('Collector updated the file during this read; retrying')
        if not frames:
            raise FeedUnavailable('Shared candle source is empty; waiting for collector')
        raw = pd.concat(frames, ignore_index=True).sort_values('datetime').reset_index(drop=True)
        if raw.datetime.isna().any() or not raw.datetime.eq(raw.datetime.dt.floor('min')).all():
            raise FeedError('Candle timestamps must be start-labelled whole minutes')
        raw = raw[raw.datetime.dt.strftime('%H:%M').between('09:15', '15:29')].copy()
        if raw.datetime.duplicated().any():
            raise FeedError('Duplicate candle timestamps; refusing ambiguous shared history')
        if (not np.isfinite(raw[OHLC].to_numpy(float)).all() or (raw[OHLC] <= 0).any().any()
            or (raw.high < raw[['open', 'low', 'close']].max(axis=1)).any()
            or (raw.low > raw[['open', 'high', 'close']].min(axis=1)).any()):
            raise FeedError('Invalid OHLC values in shared source')
        self.signature, self.cached = signature, raw
        self.read_at = datetime.now(IST).isoformat(timespec='seconds')
        saved_mtime = next(item[1] for item in current if item[0] == str(latest_path.resolve()))
        self.updated_at = datetime.fromtimestamp(saved_mtime/1e9, IST).isoformat(timespec='seconds')
        return raw


def previous_context(raw, local, history=None):
    sources = [raw] + ([history] if history is not None else [])
    candidates = []
    for source in sources:
        prior = source[source.datetime.dt.date < local.date()]
        if not prior.empty:
            candidates.append(prior.datetime.dt.date.max())
    if not candidates:
        return None
    day = max(candidates)
    if (local.date()-day).days <= 4:
        for source in sources:
            group = source[source.datetime.dt.date == day]
            if group.datetime.dt.strftime('%H:%M').tolist() == adapter.engine.EXPECTED:
                return (float(group.high.max()), float(group.low.min()), float(group.close.iloc[-1]))
    # The backtest uses no previous-day features when the immediately preceding
    # session is incomplete. Match that live behavior instead of blocking every
    # current-day entry while the collector history is being repaired.
    return None


def load_previous(explicit, day):
    paths = explicit or [p for year in {day.year, day.year-1}
                         if (p := ROOT/f'data/NIFTY_{year}_1min.csv').is_file()]
    return SharedFeed().read([Path(p) for p in paths]) if paths else None


def live_pqs_context(raw, history, day):
    """Use complete prior sessions from the live workbook and yearly CSV."""
    complete = {}
    for source in (history, raw):
        if source is None:
            continue
        for date, group in source[source.datetime.dt.date < day].groupby(source.datetime.dt.date):
            if group.datetime.dt.strftime('%H:%M').tolist() == adapter.engine.EXPECTED:
                complete[date] = group
    dates = sorted(complete)
    if len(dates) < 20 or (day - dates[-1]).days > 4:
        return None
    recent = [complete[date] for date in dates[-20:]]
    return (float(np.median([np.mean(g.high.to_numpy()-g.low.to_numpy()) for g in recent])),
            float(np.median([g.high.max()-g.low.min() for g in recent])))


def position_identity(row):
    return tuple(str(row.get(key, '')) for key in ('date','entry_time','side','setup'))


def read_fast_candles(path):
    """Read the fetcher's tiny latest-candle handoff, without opening XLSX."""
    try:
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        saved_at = payload['saved_at']
        pd.Timestamp(saved_at)
        candles = payload['candles']
        if not isinstance(candles, list):
            return None
        for candle in candles:
            stamp = pd.Timestamp(candle['datetime'])
            values = [float(candle[key]) for key in ('open','high','low','close')]
            if stamp.second != 0 or stamp.microsecond != 0:
                return None
            if not np.isfinite(values).all() or min(values) <= 0:
                return None
            open_price, high, low, close = values
            if high < max(open_price, low, close) or low > min(open_price, high, close):
                return None
        return payload
    except (OSError, ValueError, TypeError, KeyError):
        return None


def fast_candle_for(payload, expected):
    if not payload:
        return None
    for candle in payload.get('candles', []):
        try:
            if pd.Timestamp(candle['datetime']) == expected:
                return candle
        except (TypeError, ValueError, KeyError):
            return None
    return None


def fast_stop_event(position, candle):
    """Check one newly fetched completed candle against the already active stop."""
    if not position or not isinstance(position.get('row'), dict):
        return None
    row = position['row']
    if row.get('side') not in ('CE', 'PE'):
        return None
    try:
        checked = pd.Timestamp(position['checked_through'])
        stamp = pd.Timestamp(candle['datetime'])
        if stamp != checked + pd.Timedelta(minutes=1):
            return None
        entry = float(row['entry'])
        stop = float(position.get('stop', row['sl']))
        open_price = float(candle['open'])
        adverse = float(candle['low'] if row['side'] == 'CE' else candle['high'])
    except (TypeError, ValueError, KeyError):
        return None
    direction = 1 if row['side'] == 'CE' else -1
    epsilon = float(getattr(adapter.engine, 'E', 1e-9))
    if direction * (open_price - stop) <= epsilon:
        exit_price = open_price
    elif direction * (adverse - stop) <= epsilon:
        exit_price = min(stop, open_price) if direction == 1 else max(stop, open_price)
    else:
        return None
    event = {**row, 'action': 'EXIT',
             'exit_time': stamp.strftime('%H:%M'),
             'exit_price': float(exit_price),
             'reason': str(position.get('stop_reason') or 'SL'),
             'net': round(direction * (exit_price - entry) - 2.0, 2),
             'mfe': float(position.get('peak', 0.0)),
             'mae': float(position.get('mae', 0.0))}
    if position.get('exit_rule_context'):event['exit_rule_context']=position['exit_rule_context']
    return event


def fast_exit_result(profile, mode, event, payload, candle, detected_at, read_at):
    stamp = pd.Timestamp(candle['datetime'])
    return {'profile': profile, 'mode': 'SHADOW_ONLY',
            'as_of': str(stamp + pd.Timedelta(minutes=1)),
            'actions': [event], 'position': None,
            'confirmed_at': detected_at, 'source_latest': str(stamp),
            'mark_spot': float(candle['close']),
            'delivery_mode': 'FAST_COMPLETED_NIFTY_STOP_EXIT',
            'previous_context': 'FAST_STOP_CHECK',
            'source_updated_at': payload.get('saved_at'),
            'source_read_at': read_at, 'signal_detected_at': detected_at,
            'execution_mode': mode}


def evaluate(raw, now, profile, history=None):
    local = pd.Timestamp(now.astimezone(IST).replace(tzinfo=None))
    boundary = local.floor('min')
    today = raw[raw.datetime.dt.date == local.date()]
    completed = today[today.datetime + pd.Timedelta(minutes=1) <= boundary]
    if completed.empty:
        raise FeedUnavailable("Waiting for today's first completed candle")
    expected = boundary-pd.Timedelta(minutes=1)
    latest = completed.datetime.iloc[-1]
    if latest != expected:
        raise FeedError(f'Stale shared candles: latest {latest:%H:%M}, expected {expected:%H:%M} IST')
    labels = pd.date_range(local.normalize()+pd.Timedelta(hours=9, minutes=15), latest, freq='min')
    if completed.datetime.tolist() != labels.tolist():
        raise FeedError("Today's candles have gaps; waiting for collector backfill")
    previous = previous_context(raw, local, history)
    pqs_context = live_pqs_context(raw, history, local.date()) if profile != 'CORE' else None
    prior_rows = raw[raw.datetime.dt.date < local.date()]
    prior_day = prior_rows.datetime.dt.date.max() if not prior_rows.empty else None
    prior_count = int((prior_rows.datetime.dt.date == prior_day).sum()) if prior_day else 0
    # The collector publishes completed 1-minute candles at the next minute.
    # Evaluate the latest signal candle now and use its close as the best
    # available estimate of the next minute's opening price. Waiting for that
    # next candle to complete would send the entry roughly one minute late.
    opening = completed.iloc[-1]
    next_minute = latest + pd.Timedelta(minutes=1)
    with adapter.engine.exit_rule_diagnostics() as diagnostics:
        result = adapter.decision(completed.copy(),
            {'datetime': next_minute, 'open': float(opening.close)}, previous, profile,
            adapter.engine.CORE_OPTIONS if profile == 'CORE' else adapter.engine.DEFAULT_OPTIONS,
            **({'pqs_context':pqs_context} if pqs_context is not None else {}))
    result['exit_rule_diagnostics']=diagnostics
    # One replay now covers the latest completed bar and the next-minute entry
    # estimate; the durable ledger suppresses repeated completed exits.
    exits = result.pop('completed_exits', [])
    keys = {event_key(result, e) for e in result['actions']}
    recovered = [e for e in exits if event_key(result, e) not in keys]
    result['actions'] = sorted(recovered + result['actions'],
        key=lambda e: (e.get('exit_time') if e['action'] == 'EXIT' else e.get('entry_time', ''),
                       0 if e['action'] == 'EXIT' else 1))
    for event in result['actions']:
        if event.get('action')!='EXIT':continue
        diag=diagnostics.get('|'.join(position_identity(event)),{})
        if diag.get('exit_time')==event.get('exit_time') and diag.get('exit_reason')==event.get('reason') and diag.get('exit_context'):
            event['exit_rule_context']=diag['exit_context']
    result['confirmed_at'] = now.astimezone(IST).isoformat()
    result['source_latest'] = str(latest)
    result['mark_spot'] = float(opening.close)
    result['delivery_mode'] = 'NEXT_MINUTE_ENTRY_FROM_LAST_COMPLETED_CLOSE'
    result['previous_context'] = ('COMPLETE' if previous is not None else
        f'UNAVAILABLE latest_prior={prior_day or "none"} candles={prior_count}/375')
    return result


def event_key(result, event):
    identity = [result['profile'], str(event.get('date', result['as_of'][:10])),
                event['action'], event['signal_time'], event['side'], event['setup']]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


class AlertLedger:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=5)
        self.db.execute('CREATE TABLE IF NOT EXISTS alerts (id TEXT PRIMARY KEY, status TEXT NOT NULL, payload TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS exit_rule_context (mode TEXT NOT NULL, identity TEXT NOT NULL, reason TEXT NOT NULL, stop REAL NOT NULL, context TEXT NOT NULL, PRIMARY KEY(mode, identity))')
        self.db.commit()

    def rule_context(self, mode, identity, reason):
        row=self.db.execute('SELECT context FROM exit_rule_context WHERE mode=? AND identity=? AND reason=?',(mode,identity,reason)).fetchone()
        return json.loads(row[0]) if row else None

    def save_rule_context(self, mode, identity, reason, stop, context):
        previous=self.db.execute('SELECT reason,stop FROM exit_rule_context WHERE mode=? AND identity=?',(mode,identity)).fetchone()
        if previous and previous[0]==reason and abs(previous[1]-stop)<0.000001:return False
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO exit_rule_context VALUES (?,?,?,?,?)',(mode,identity,reason,stop,json.dumps(context,default=adapter.encode)))
        return True

    def rule_summary(self,mode,day):
        stats={r:[0,0,0,0,0.] for r in adapter.engine.EXIT_RULE_NAMES}
        for status,raw in self.db.execute('SELECT status,payload FROM alerts'):
            try:
                payload=json.loads(raw);event=payload.get('event',{})
                if payload.get('execution_mode')!=mode or event.get('action')!='EXIT' or event.get('date')!=day:continue
                name=str(event.get('reason','')).split('_')[0]
                if name not in stats or event.get('net') is None:continue
                pnl=float(event['net']);st=stats[name];st[0]+=1;st[1]+=pnl>0;st[2]+=pnl<0;st[3]+=pnl==0;st[4]+=pnl
            except (ValueError,TypeError,AttributeError):continue
        return stats

    def claim(self, key, payload):
        with self.db:
            cursor = self.db.execute('INSERT OR IGNORE INTO alerts VALUES (?, ?, ?)',
                (key, 'attempting', json.dumps(payload, default=adapter.encode)))
        return cursor.rowcount == 1

    def finish(self, key, status):
        with self.db:
            self.db.execute('UPDATE alerts SET status=? WHERE id=?', (status, key))

    def status(self, key):
        row = self.db.execute('SELECT status FROM alerts WHERE id=?', (key,)).fetchone()
        return row[0] if row else None

    def payload(self, key):
        row = self.db.execute('SELECT payload FROM alerts WHERE id=?', (key,)).fetchone()
        if not row:
            return None
        try:
            payload = json.loads(row[0])
        except (TypeError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None


def paper_entry_confirmed(result, ledger):
    """Only mark paper positions whose PAPER ENTRY alert was confirmed sent.

    A complete-day replay can recover an old active position after the feed
    catches up, even though the entry minute was never evaluated live. The
    durable alert ledger distinguishes those recovered positions from entries
    that this monitor actually delivered. A LIVE alert cannot authorize a
    PAPER mark just because both modes share the alert database.
    """
    position = result.get('position')
    if not position or ledger is None:
        return False
    row = position.get('row') or {}
    if any(not row.get(key) for key in ('signal_time', 'side', 'setup')):
        return False
    event = {**row, 'action': 'BUY_OPTION'}
    key = event_key(result, event)
    payload = ledger.payload(key)
    return (ledger.status(key) == 'sent' and payload is not None and
            payload.get('execution_mode') == 'paper')


def format_ist(value):
    if value is None:
        return 'not available'
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize(IST) if stamp.tzinfo is None else stamp.tz_convert(IST)
    return stamp.strftime('%Y-%m-%d %H:%M:%S IST')


def alert_text(result, event, send_started_at=None, broker_state=None):
    live_mode = result.get('execution_mode') == 'live'
    if event['action'] == 'ENTRY_BLOCKED':
        side = event['side']
        return '\n'.join([
            f'\u26d4 ENTRY BLOCKED | NIFTY Pullback | {"LIVE" if live_mode else "PAPER"}',
            'Reason: Fresh entries are disabled after 14:30 IST',
            f'Setup: {event["setup"]} | {result["profile"]}',
            f'Side: {"BUY" if side == "CE" else "SELL"} | {side}',
            f'NIFTY candidate: {float(event["entry"]):.2f}',
            f'Signal: {result["as_of"][:10]} {event["signal_time"]}:00 IST',
            f'Candidate time: {event.get("entry_time", "-")} IST',
            'No broker order was sent.',
            f'Signal detected: {format_ist(result.get("signal_detected_at", result["confirmed_at"]))}',
            f'Telegram send started: {format_ist(send_started_at)}',
        ])
    exiting = event['action'] == 'EXIT'
    entry = float(event['entry'])
    sl = float(event['sl'])
    side = event['side']
    lines = [f'{"\U0001f534 EXIT" if exiting else "\u2705 ENTRY"} | NIFTY Pullback | {"LIVE" if live_mode else "SHADOW_INDEX"}',
             f'Mode  : {"LIVE broker order requested" if live_mode else "PAPER notification only"}',
             f'Setup : {event["setup"]} | {result["profile"]}',
             f'Side  : {"BUY" if side == "CE" else "SELL"} | {side}',
             f'NIFTY : {entry:.2f}', f'SL    : {sl:.2f}',
             f'Risk  : {abs(entry-sl):.2f} pts',
             f'Signal: {result["as_of"][:10]} {event["signal_time"]}:00 IST',
             f'Model entry: {event.get("entry_time", "-")} IST']
    if not exiting:
        lines.append(f'Entry finalized: {format_ist(result.get("signal_detected_at", result.get("confirmed_at")))}')
        if result.get('delivery_mode') == 'NEXT_MINUTE_ENTRY_FROM_LAST_COMPLETED_CLOSE':
            lines.append('Entry basis: prior completed NIFTY close used as next-minute open estimate')
    if exiting:
        price = float(event['exit_price'])
        gross = (price-entry) * (1 if side == 'CE' else -1)
        lines += [f'Reason: {event.get("reason", "-")}',
                  f'NIFTY : {entry:.2f} \u2192 {price:.2f}',
                  f'Exit  : {event.get("exit_time", "-")} IST (model candle)',
                  f'Best move: {float(event["mfe"]):+.2f} NIFTY pts' if event.get('mfe') is not None else 'Best move: unavailable',
                  f'NIFTY P/L: {gross:+.2f} gross | {float(event["net"]):+.2f} net pts']
    if exiting and _exit_rule_name(event.get('reason')):
        ctx=event.get('exit_rule_context') or {}
        if ctx:
            lines.append(f'Rule triggered: {ctx.get("trigger_minute","-")} | Locked: {ctx.get("lock_points","-")} index pts')
        if str(event.get('reason','')).startswith('R3_'):
            if all(k in ctx for k in ('old_ce','new_ce','old_pe','new_pe')):
                if ctx.get('strike') is not None:lines.append(f'Strike: {ctx["strike"]:.0f} | Expiry: {ctx.get("expiry","-")}')
                lines.extend([f'Premium peaks: {ctx["old_peak_time"]} → {ctx["new_peak_time"]}',
                              f'CE: {ctx["old_ce"]:.2f} → {ctx["new_ce"]:.2f} | PE: {ctx["old_pe"]:.2f} → {ctx["new_pe"]:.2f}',
                              f'Own: {ctx["own_change_pct"]:+.2f}% | Opposite: {ctx["opposite_change_pct"]:+.2f}% | Divergence: {ctx["divergence_pct_points"]:+.2f} pp'])
            else:lines.append('Premium trigger evidence unavailable; see earlier RULE_ARMED log.')
    if result.get('delivery_mode') == 'FAST_COMPLETED_NIFTY_STOP_EXIT':
        delivery_note = 'Stop checked immediately after fetched completed candle; no intraminute trigger or 15-second fill guarantee.'
    elif exiting:
        delivery_note = 'Stop checked on completed NIFTY candles; broker fill can differ from model exit.'
    elif result.get('delivery_mode') == 'NEXT_MINUTE_ENTRY_FROM_LAST_COMPLETED_CLOSE':
        delivery_note = 'Latest completed signal candle evaluated for the next minute; prior close estimates its open. Broker fill can differ.'
    else:
        delivery_note = 'Delayed completed-candle confirmation; no 15-second fill guarantee.'
    lines += ['Option / Qty / OptFill: see broker state' if live_mode else 'Option / Qty / OptFill: unavailable (index-only feed)',
              'Order / Fill: see Dhan details below' if live_mode else 'Order / Fill: none (paper simulation)',
              f'Data file updated: {format_ist(result.get("source_updated_at"))} (NIFTY candle file local update)',
              f'Data read: {format_ist(result.get("source_read_at"))}',
              f'Signal detected: {format_ist(result.get("signal_detected_at", result["confirmed_at"]))}',
              f'Telegram send started: {format_ist(send_started_at)}',
              delivery_note]
    if live_mode:
        if broker_state is None:
            lines += ['Dhan order request: unavailable',
                      'Dhan order status: unavailable',
                      'Dhan fill time: unavailable']
        else:
            contract = broker_state.get('contract') or {}
            if contract:
                lines.append(f'Contract: {contract.get("symbol", "unknown")} | qty {contract.get("quantity", "unknown")}')
            lines.append(f'Broker state: {broker_state.get("status", "unavailable")}')
            order_status = broker_state.get('dhan_order_status')
            order_id = broker_state.get('dhan_order_id')
            lines += [f'Broker request started: {format_ist(broker_state.get("order_request_started_at"))}',
                      f'Broker response received: {format_ist(broker_state.get("order_response_received_at"))}',
                      f'Dhan order: {order_status or "status unavailable"}' +
                      (f' | ID {order_id}' if order_id else '')]
            if broker_state.get('dhan_order_created_at'):
                lines.append(f'Dhan order created: {format_ist(broker_state["dhan_order_created_at"])}')
            if broker_state.get('dhan_order_exchange_at'):
                lines.append(f'Dhan reached exchange: {format_ist(broker_state["dhan_order_exchange_at"])}')
            fill = broker_state.get('dhan_fill')
            if str(order_status or '').upper() == 'TRADED':
                if fill:
                    fill_line = f'Dhan fill confirmed | Dhan trade update: {format_ist(fill.get("last_trade_update_at"))}'
                    if fill.get('quantity') is not None:
                        fill_line += f' | Qty {int(fill["quantity"])}'
                    if fill.get('average_price') is not None:
                        fill_line += f' | Avg {float(fill["average_price"]):.2f}'
                    lines.append(fill_line)
                else:
                    lines.append('Dhan fill confirmed; trade timestamp unavailable')
            else:
                lines.append('Dhan fill: not confirmed at alert time')
    return '\n'.join(lines)


class TelegramAudit:
    """Append plain-text Telegram messages and outcomes to an IST-dated file."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def write(self, status, key, message=''):
        now = datetime.now(IST)
        path = self.directory/f'telegram_{now:%Y-%m-%d}.txt'
        with path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(f'[{now:%Y-%m-%d %H:%M:%S} IST] {status} | id={key}\n')
            if message:
                stream.write(message+'\n')
            stream.write('\n')


class EntryAudit:
    """Append entry/exit decisions separately from Telegram delivery logs."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def write(self, status, key, result, event, broker_status=None, broker_state=None):
        now = datetime.now(IST)
        record = {'logged_at': now.isoformat(timespec='seconds'), 'status': status,
                  'id': key, 'mode': result.get('execution_mode', 'paper'),
                  'profile': result['profile'], 'event': event}
        if broker_status is not None:
            record['broker_status'] = broker_status
        if broker_state is not None:
            record['broker_timing'] = {name: broker_state[name] for name in (
                'order_request_started_at', 'order_response_received_at',
                'dhan_order_id', 'dhan_order_status', 'dhan_order_created_at',
                'dhan_order_exchange_at', 'dhan_order_updated_at', 'dhan_fill')
                if name in broker_state}
        path = self.directory/f'entries_{now:%Y-%m-%d}.jsonl'
        with path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(record, default=adapter.encode, allow_nan=False)+'\n')


def _exit_rule_name(reason):
    key=str(reason or '').split('_')[0]
    return key if key in adapter.engine.EXIT_RULE_NAMES else None

def _rule_summary_log(logger,ledger,mode,day):
    if ledger is None:return
    try:
        stats=ledger.rule_summary(mode,day)
        for name,(n,w,l,f,pnl) in stats.items():
            logger.info('RULE_STATS_LIVE mode=%s date=%s rule=%s exits=%s wins=%s losses=%s flat=%s model_index_pnl=%+.2f',mode,day,name,n,w,l,f,pnl)
    except (sqlite3.Error,ValueError,TypeError):
        logger.warning('RULE_STATS_UNAVAILABLE mode=%s',mode)

def _log_rule_position(logger,ledger,result,position,previous):
    if not position:return
    row=position['row'];identity='|'.join(position_identity(row));mode=result['execution_mode']
    rule=position.get('stop_reason');ctx=position.get('exit_rule_context')
    diag=result.get('exit_rule_diagnostics',{}).get(identity,{})
    if diag.get('premium') is not None:
        info=diag['premium']
        logger.info('R3_DATA_STATUS mode=%s trade=%s source=%s paired_completed_minutes=%s last_valid_minute=%s status=%s',mode,identity,info['source'],info['paired_completed_minutes'],info['last_usable_minute'],info['status'])
    if not _exit_rule_name(rule):return
    changed=not previous or position_identity(row)!=position_identity(previous['row']) or rule!=previous.get('stop_reason') or abs(float(position['stop'])-float(previous['stop']))>1e-6
    if ledger is not None and ctx:
        try:changed=ledger.save_rule_context(mode,identity,rule,float(position['stop']),ctx) or changed
        except (sqlite3.Error,TypeError,ValueError):logger.warning('RULE_CONTEXT_SAVE_FAILED trade=%s',identity)
    if changed:
        logger.info('RULE_ARMED mode=%s trade=%s rule=%s old_index_stop=%s new_index_stop=%.2f mfe=%s evidence=%s',mode,identity,rule,previous.get('stop') if previous and position_identity(row)==position_identity(previous['row']) else row.get('sl'),float(position['stop']),position.get('peak'),json.dumps(ctx or {},default=adapter.encode,sort_keys=True))

def deliver(result, ledger, sender, logger, dry_run=False, include_exits=True, audit=None, broker=None, entry_audit=None):
    def record_entry(status, key, event, broker_status=None, broker_state=None):
        if entry_audit is None:
            return
        try:
            entry_audit.write(status, key, result, event, broker_status, broker_state)
        except (OSError, ValueError, TypeError) as exc:
            logger.error('ENTRY_LOG_FAILED signal=%s reason=%s', key, type(exc).__name__)

    for event in result['actions']:
        if event['action'] == 'EXIT' and not include_exits:
            continue
        key = event_key(result, event)
        rule=_exit_rule_name(event.get('reason')) if event.get('action')=='EXIT' else None
        if rule and not event.get('exit_rule_context') and ledger is not None:
            try:
                context=ledger.rule_context(result.get('execution_mode','paper'),'|'.join(position_identity(event)),event['reason'])
                if context:event['exit_rule_context']=context
            except (sqlite3.Error,TypeError,ValueError):logger.warning('RULE_CONTEXT_READ_FAILED trade=%s',event.get('entry_time'))
        broker_status = None
        broker_state = None
        if event['action'] == 'ENTRY_BLOCKED':
            logger.warning('ENTRY_BLOCKED_AFTER_1430 signal=%s entry=%s side=%s setup=%s no_broker_order=true',
                           event.get('signal_time'), event.get('entry_time'),
                           event.get('side'), event.get('setup'))
        if broker is not None and not dry_run and event['action'] in ('BUY_OPTION', 'EXIT'):
            # Broker state is durable and independently reconciled. A Telegram
            # timeout must never determine whether an order is placed.
            try:
                order_state = broker.handle(result, event)
                broker_status = order_state['status']
                broker_state = order_state
                if order_state.get('ignored'):
                    continue
                if rule:logger.info('RULE_EXIT_BROKER mode=live trade=%s rule=%s state=%s order_id=%s order_status=%s reported_fill=%s','|'.join(position_identity(event)),event.get('reason'),broker_status,order_state.get('dhan_order_id'),order_state.get('dhan_order_status'),order_state.get('dhan_fill'))
            except Exception as exc:
                if rule:logger.error('RULE_EXIT_BROKER_FAILED mode=%s trade=%s rule=%s error=%s',result.get('execution_mode'),'|'.join(position_identity(event)),event.get('reason'),type(exc).__name__)
                record_entry('BROKER_BLOCKED', key, event)
                logger.error('BROKER_BLOCKED signal=%s reason=%s', key, exc)
                raise
        send_started_at = datetime.now(IST).isoformat(timespec='seconds')
        message = alert_text(result, event, send_started_at, broker_state)
        if dry_run:
            record_entry('DRY_RUN', key, event, broker_status, broker_state)
            if audit is not None:
                audit.write('DRY_RUN_NOT_SENT', key, message)
            logger.info('DRY_RUN signal=%s', json.dumps(event, default=adapter.encode))
            continue
        payload = {'execution_mode': result.get('execution_mode', 'paper'), 'event': event}
        if not ledger.claim(key, payload):
            if audit is not None:
                audit.write('DUPLICATE_SUPPRESSED', key)
            logger.info('DUPLICATE_SUPPRESSED signal=%s %s', event['signal_time'], event['side'])
            continue
        if rule:
            logger.info('RULE_EXIT mode=%s trade=%s rule=%s exit_time=%s index_entry=%.2f index_exit=%.2f index_net=%+.2f mfe=%s broker_status=%s evidence=%s',result.get('execution_mode','paper'),'|'.join(position_identity(event)),event['reason'],event.get('exit_time'),float(event['entry']),float(event['exit_price']),float(event['net']),event.get('mfe'),broker_status or 'PAPER_MODEL_ONLY',json.dumps(event.get('exit_rule_context') or {},default=adapter.encode,sort_keys=True))
            _rule_summary_log(logger,ledger,result.get('execution_mode','paper'),event.get('date'))
        try:
            sender(message)
        except Exception:
            # A timeout may still mean Telegram accepted the message.
            ledger.finish(key, 'delivery_unknown')
            entry_status = 'ENTRY_BLOCKED' if event['action'] == 'ENTRY_BLOCKED' else 'SIGNAL_DETECTED'
            record_entry(entry_status, key, event, broker_status, broker_state)
            if audit is not None:
                audit.write(entry_status, key, message)
                audit.write('DELIVERY_UNKNOWN', key)
            logger.error('TELEGRAM_DELIVERY_UNKNOWN signal=%s; inspect Telegram/logs; automatic retry suppressed',
                         event['signal_time'])
        else:
            ledger.finish(key, 'sent')
            entry_status = 'ENTRY_BLOCKED' if event['action'] == 'ENTRY_BLOCKED' else 'SIGNAL_DETECTED'
            record_entry(entry_status, key, event, broker_status, broker_state)
            if audit is not None:
                audit.write(entry_status, key, message)
                audit.write('TELEGRAM_SENT', key)
            if broker_status is not None:
                logger.info('BROKER_STATE signal=%s status=%s', key, broker_status)
            if event['action'] == 'ENTRY_BLOCKED':
                logger.info('TELEGRAM_SENT blocked_entry signal=%s %s %s',
                            event['signal_time'], event['side'], event['setup'])
            else:
                logger.info('TELEGRAM_SENT signal=%s %s %s', event['signal_time'], event['side'], event['setup'])


def announce_start(ledger, sender, logger, audit, profile, source, dry_run=False, include_exits=True, mode='paper'):
    now = datetime.now(IST)
    message = (f'PULLBACK + ICT STARTED | {mode.upper()}\nStarted: {now:%Y-%m-%d %H:%M:%S} IST\n'
               f'Session: {session_phase(now).upper()}\n'
               f'Profile: {profile}\nHours: 09:14-15:30 IST\n'
               f'Disabled entries: {", ".join(adapter.engine.DISABLED_ENTRY_TYPES)}\n'
               f'Alerts: {"entries and exits" if include_exits else "entries only"}\n'
               f'Source: {source}\nWaiting for fresh completed candles when data is unavailable.\n' +
               ('LIVE broker orders enabled; NIFTY index signals control exits.' if mode == 'live' else
                'PAPER notifications only; no broker orders.'))
    key = hashlib.sha256(f'start:{now.isoformat()}:{os.getpid()}:{time.time_ns()}'.encode()).hexdigest()
    if dry_run:
        audit.write('STARTUP_DRY_RUN_NOT_SENT', key, message)
        logger.info('DRY_RUN monitor started; Telegram not contacted')
        return
    if not ledger.claim(key, {'type':'MONITOR_STARTED','started_at':now.isoformat()}):
        return
    try:
        sender(message)
    except Exception:
        ledger.finish(key, 'delivery_unknown')
        audit.write('MONITOR_START_NOTIFICATION', key, message)
        audit.write('STARTUP_DELIVERY_UNKNOWN', key)
        logger.error('TELEGRAM_STARTUP_DELIVERY_UNKNOWN; monitor will continue')
    else:
        ledger.finish(key, 'sent')
        audit.write('MONITOR_START_NOTIFICATION', key, message)
        audit.write('STARTUP_SENT', key)
        logger.info('TELEGRAM_STARTUP_SENT')


class PremiumTracker:
    """Best-effort, read-only quote sampler. No order API or synchronous quote
    request in the trading loop. Per-mode daily CSV stores raw observations.
    """
    COLUMNS=('trade_id','mode','quote_received_at','entry_time','side','expiry',
             'strike','ce_id','pe_id','ce_ltp','pe_ltp','last_nifty_close','nifty_close_time')

    def __init__(self, mode, master, logger, client_id, token, interval=5.0, session=None, directory=None):
        import threading
        self.mode=mode
        self.master=Path(master)
        self.logger=logger
        self.client_id=client_id
        self.token=token
        self.interval=interval
        self.directory=Path(directory or os.environ.get('NIFTY_PREMIUM_DIR') or ROOT/'data'/'premium')
        self.http=session or requests.Session()
        self.lock=threading.Lock()
        self.wake=threading.Event()
        self.closed=False
        self.job=None
        self.generation=0
        self.capture_count=0;self.last_capture_minute=None;self.last_close_minute=None
        self.thread=threading.Thread(target=self._run,name='premium-observer',daemon=True)

    def start(self):
        if self.client_id and self.token:
            self.logger.info('PREMIUM_TRACKER_STARTED mode=%s interval_seconds=%s directory=%s',self.mode,self.interval,self.directory)
            self.thread.start()
        else:self.logger.warning('PREMIUM_TRACKER_UNAVAILABLE missing data credentials')

    def update(self, row=None, contract=None, spot=None, spot_time=None):
        identity='|'.join(position_identity(row)) if row else None
        with self.lock:
            old=self.job['identity'] if self.job else None
            if identity!=old:
                self.generation+=1
                if old:self.logger.info('PREMIUM_TRACKING_STOP mode=%s trade=%s samples_this_run=%s',self.mode,old,self.capture_count)
                self.capture_count=0;self.last_capture_minute=None;self.last_close_minute=None
                if identity:self.logger.info('PREMIUM_TRACKING_START mode=%s trade=%s',self.mode,identity)
            self.job={'identity':identity,'row':dict(row),'contract':dict(contract) if contract else None,
                      'spot':spot,'spot_time':spot_time} if identity else None
        if identity!=old:self.wake.set()

    def close(self):
        with self.lock:
            if self.job:self.logger.info('PREMIUM_TRACKING_STOP mode=%s trade=%s samples_this_run=%s reason=MONITOR_STOP',self.mode,self.job['identity'],self.capture_count)
            self.closed=True;self.job=None;self.generation+=1
        self.wake.set()
        if self.thread.is_alive():self.thread.join(timeout=5)

    def _resolve(self, job):
        from broker import resolve_atm
        row=job['row'];contract=job['contract'] or resolve_atm(self.master,float(row['entry']),row['side'],row['date'])
        if contract['side']!=row['side']:raise ValueError('contract direction mismatch')
        frame=pd.read_csv(self.master,dtype=str)
        expiry=pd.to_datetime(frame.SEM_EXPIRY_DATE,errors='coerce').dt.strftime('%Y-%m-%d')
        strike=pd.to_numeric(frame.SEM_STRIKE_PRICE,errors='coerce')
        matches=frame[(expiry==str(contract['expiry']))&(strike==float(contract['strike']))&
                      frame.SEM_TRADING_SYMBOL.str.startswith('NIFTY-',na=False)&
                      frame.SEM_EXM_EXCH_ID.eq('NSE')&frame.SEM_SEGMENT.eq('D')&
                      frame.SEM_INSTRUMENT_NAME.eq('OPTIDX')]
        ids={}
        for side in ('CE','PE'):
            choices=matches.loc[matches.SEM_OPTION_TYPE.eq(side),'SEM_SMST_SECURITY_ID'].drop_duplicates()
            if len(choices)!=1 or not str(choices.iloc[0]).isdigit():raise ValueError('no unique matching CE/PE pair')
            ids[side]=str(choices.iloc[0])
        if ids[row['side']]!=str(contract['security_id']):raise ValueError('entry contract differs from master')
        return contract,ids

    def _quote(self, ids):
        response=self.http.post('https://api.dhan.co/v2/marketfeed/quote',
              json={'NSE_FNO':[int(ids['CE']),int(ids['PE'])]},
              headers={'access-token':self.token,'client-id':self.client_id,'Accept':'application/json','Content-Type':'application/json'},
              timeout=4)
        response.raise_for_status()
        payload=response.json()
        if payload.get('status')!='success':raise ValueError('paired quote unsuccessful')
        quotes=payload['data']['NSE_FNO']
        prices=[float(quotes[ids[s]]['last_price']) for s in ('CE','PE')]
        if not all(np.isfinite(x) and x>0 for x in prices):raise ValueError('invalid option LTP')
        return prices

    def _append(self,job,contract,ids,prices,stamp):
        import csv
        day=job["row"]["date"]
        path=self.directory/(f'NIFTY_{day}.csv' if self.mode=='live' else f'NIFTY_{day}_paper.csv')
        path.parent.mkdir(parents=True,exist_ok=True)
        # Append only; separate identity for every trade. A restart cannot erase data.
        with path.open('a',newline='',encoding='utf-8') as f:
            if f.tell()==0:csv.writer(f).writerow(self.COLUMNS)
            csv.writer(f).writerow((job['identity'],self.mode,stamp.isoformat(timespec='seconds'),
                job['row']['entry_time'],job['row']['side'],contract['expiry'],contract['strike'],
                ids['CE'],ids['PE'],prices[0],prices[1],job['spot'],job['spot_time']))
        self.capture_count+=1
        minute=stamp.strftime('%Y-%m-%d %H:%M')
        if minute!=self.last_capture_minute:
            self.last_capture_minute=minute
            self.logger.info('PREMIUM_CAPTURE_OK mode=%s trade=%s at=%s strike=%s expiry=%s CE=%.2f PE=%.2f samples=%s file=%s',self.mode,job['identity'],stamp.isoformat(timespec='seconds'),contract['strike'],contract['expiry'],prices[0],prices[1],self.capture_count,path)
        if stamp.second>=40 and minute!=self.last_close_minute:
            self.last_close_minute=minute
            self.logger.info('PREMIUM_CLOSE_SAMPLE_OK mode=%s trade=%s at=%s CE=%.2f PE=%.2f eligible_after_minute_close=true',self.mode,job['identity'],stamp.isoformat(timespec='seconds'),prices[0],prices[1])

    def _run(self):
        resolved=None;resolved_generation=-1;last_error=None
        while True:
            with self.lock:
                if self.closed:return
                job=self.job;generation=self.generation
            if job:
                try:
                    now=datetime.now(IST)
                    if job['row']['date']==now.strftime('%Y-%m-%d') and '09:15'<=now.strftime('%H:%M')<='15:29':
                        if generation!=resolved_generation:
                            resolved=self._resolve(job);resolved_generation=generation
                            self.logger.info('PREMIUM_CONTRACT_RESOLVED mode=%s trade=%s strike=%s expiry=%s CE_id=%s PE_id=%s',self.mode,job['identity'],resolved[0]['strike'],resolved[0]['expiry'],resolved[1]['CE'],resolved[1]['PE'])
                        contract,ids=resolved
                        prices=self._quote(ids);stamp=datetime.now(IST)
                        with self.lock:
                            # An in-flight response from the old trade is discarded on exit/switch.
                            if not self.closed and generation==self.generation and self.job and stamp.date()==now.date() and stamp.strftime('%H:%M')<='15:29':
                                self._append(self.job,contract,ids,prices,stamp)
                        last_error=None
                except Exception as exc:
                    detail=type(exc).__name__
                    if detail!=last_error:self.logger.warning('PREMIUM_TRACKER_UNAVAILABLE %s; R3 waits for valid quotes',detail)
                    last_error=detail
            self.wake.wait(self.interval)
            self.wake.clear()

def premium_track_position(tracker,result,broker,ledger):
    """Use actual submitted/confirmed trade identity, never a virtual signal."""
    if tracker is None:return
    pos=result.get('position')
    row=pos.get('row') if pos else None
    if broker is not None:
        state=broker._state()
        # Actual contract selected by order path. An unconfirmed order is not a trade.
        opened=state.get('status')=='OPEN' or (state.get('status')=='OPEN_UNVERIFIED' and str(state.get('dhan_order_status','')).upper()=='TRADED')
        if row and opened and state.get('identity')=='|'.join(position_identity(row)):
            tracker.update(row,state['contract'],result.get('mark_spot'),result.get('source_latest'))
        else:tracker.update()
    elif row and paper_entry_confirmed(result,ledger):
        tracker.update(row,None,result.get('mark_spot'),result.get('source_latest'))
    else:tracker.update()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=os.environ.get('NIFTY_DATA_DIR') or ROOT/'live/nifty_fetch')
    p.add_argument('--file', type=Path, nargs='+', help='Shared source(s); include previous month at a month boundary')
    p.add_argument('--sheet', default='1min')
    p.add_argument('--previous-file', type=Path, nargs='+', help='Previous-day history fallback; defaults to packaged historical CSVs')
    p.add_argument('--profile', choices=['CORE', adapter.engine.PROFILE], default=adapter.engine.PROFILE)
    p.add_argument('--mode', choices=['paper','live'], default='paper')
    p.add_argument('--scrip-master', type=Path, default=ROOT/'live/broker_data/nifty_options.csv')
    p.add_argument('--broker-state', type=Path, default=ROOT/'live/state/broker_order.json')
    p.add_argument('--poll', type=float, default=1.)
    p.add_argument('--fetch-second', type=int, default=0,
                   help='Earliest second to inspect a new minute; retries until its candle is available')
    p.add_argument('--dry-run', action='store_true', help='Log signals; do not contact Telegram or claim alert IDs')
    p.set_defaults(include_exits=True)
    p.add_argument('--include-exits', action='store_true', help='Send entry and exit notifications (default)')
    p.add_argument('--entries-only', dest='include_exits', action='store_false', help='Disable exit notifications')
    p.add_argument('--allow-weekend', action='store_true', help='For a confirmed special weekend session')
    p.add_argument('--check', action='store_true', help='Inspect source and exit; no Telegram')
    p.add_argument('--replay-at', help='Offline confirmation time in IST, e.g. 2026-12-11T09:28:05; no Telegram')
    p.add_argument('--state-db', type=Path, default=os.environ.get('NIFTY_MONITOR_STATE_DB', str(ROOT/'live/state/pullback_alerts.sqlite3')))
    p.add_argument('--log-dir', type=Path, default=os.environ.get('NIFTY_MONITOR_LOG_DIR', str(ROOT/'live/logs')))
    a = p.parse_args()
    if a.mode == 'live' and a.dry_run:
        p.error('Live mode cannot use --dry-run; choose paper for notification-only testing')
    if a.mode == 'live' and not a.include_exits:
        p.error('Live mode requires index EXIT events; --entries-only is unsafe')
    if a.poll <= 0 or not 0 <= a.fetch_second <= 50:
        p.error('Invalid poll or fetch-second')
    now = datetime.now(IST)
    feed = SharedFeed(a.sheet)
    if a.check or a.replay_at:
        at = pd.Timestamp(a.replay_at) if a.replay_at else pd.Timestamp(now)
        at = at.tz_localize(IST) if at.tzinfo is None else at.tz_convert(IST)
        paths = select_files(a.data_dir, a.file, at.date())
        raw = feed.read(paths)
        if a.check:
            last_day = raw.datetime.dt.date.max()
            last_session = raw[raw.datetime.dt.date == last_day]
            missing = sorted(set(adapter.engine.EXPECTED)-set(last_session.datetime.dt.strftime('%H:%M')))
            print(json.dumps({'files': [str(x) for x in paths], 'sheet': a.sheet, 'rows': len(raw),
                              'first': str(raw.datetime.min()), 'latest': str(raw.datetime.max()),
                              'latest_session_rows': len(last_session), 'latest_session_missing_labels': missing,
                              'telegram': 'NOT_SENT'}))
        else:
            print(json.dumps(evaluate(raw, at.to_pydatetime(), a.profile, load_previous(a.previous_file, at.date())), default=adapter.encode))
        return
    a.log_dir.mkdir(parents=True, exist_ok=True)
    monitor_dir = a.log_dir/'monitor'
    monitor_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('nifty_pullback_monitor')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    formatter.converter = lambda _: datetime.now(IST).timetuple()
    class ConsoleFormatter(logging.Formatter):
        def format(self, record):
            line = super().format(record)
            if sys.stdout.isatty() and str(record.getMessage()).startswith(('PAPER MARK', 'LIVE MARK')):
                return ('\x1b[32m' if getattr(record, 'mark_positive', False) else '\x1b[31m') + line + '\x1b[0m'
            return line
    console = logging.StreamHandler(sys.stdout)
    file_handler = logging.FileHandler(monitor_dir/f'nifty_monitor_{now:%Y-%m-%d}.log', encoding='utf-8')
    console_formatter = ConsoleFormatter(formatter._fmt)
    console_formatter.converter = formatter.converter
    for handler in (console, file_handler):
        handler.setFormatter(console_formatter if handler is console else formatter)
        logger.addHandler(handler)
    if not a.dry_run and not (os.environ.get('TELEGRAM_BOT_TOKEN') and os.environ.get('TELEGRAM_CHAT_ID')):
        p.error('Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in start_mux.sh, or use --dry-run')
    def stop(_signum, _frame):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    ledger = None if a.dry_run else AlertLedger(a.state_db)
    audit = TelegramAudit(a.log_dir/'telegram')
    entry_audit = EntryAudit(a.log_dir/'entries')
    audit.write('MONITOR_STARTED', '-', f'profile={a.profile} | dry_run={a.dry_run}')
    source = ', '.join(str(p) for p in a.file) if a.file else str(a.data_dir or 'shared NIFTY file')
    broker = None
    marker = None
    tracker = None
    # The shared engine reads only this execution mode's premium CSV.
    os.environ['NIFTY_PREMIUM_MODE']=a.mode
    if a.mode == 'live':
        from broker import Broker
        broker = Broker(os.environ.get('DHAN_TRADE_CLIENT_ID',''),
                        os.environ.get('DHAN_TRADE_ACCESS_TOKEN',''), a.scrip_master,
                        a.broker_state)
        broker.reconcile()
    if not a.dry_run:
        from paper_mark import PaperMarker
        marker = PaperMarker(a.scrip_master, ROOT/f'live/state/{a.mode}_mark.json',
                             os.environ.get('DHAN_DATA_CLIENT_ID') or os.environ.get('DHAN_CLIENT_ID') or os.environ.get('DHAN_TRADE_CLIENT_ID'),
                             os.environ.get('DHAN_DATA_ACCESS_TOKEN') or os.environ.get('DHAN_ACCESS_TOKEN') or os.environ.get('DHAN_TRADE_ACCESS_TOKEN'),
                             broker_state=a.broker_state if a.mode == 'live' else None)
    if not a.dry_run and a.include_exits and session_phase(now,a.allow_weekend)!='closed':
        tracker=PremiumTracker(a.mode,a.scrip_master,logger,
            os.environ.get('DHAN_DATA_CLIENT_ID') or os.environ.get('DHAN_CLIENT_ID') or os.environ.get('DHAN_TRADE_CLIENT_ID'),
            os.environ.get('DHAN_DATA_ACCESS_TOKEN') or os.environ.get('DHAN_ACCESS_TOKEN') or os.environ.get('DHAN_TRADE_ACCESS_TOKEN'))
        tracker.start()
    announce_start(ledger, adapter.telegram, logger, audit, a.profile, source, a.dry_run, a.include_exits, a.mode)
    if session_phase(now, a.allow_weekend) == 'closed':
        logger.info('SESSION_CLOSED: stop at 15:30 IST; weekends skipped')
        if ledger is not None:
            ledger.db.close()
        return
    history = None
    history_loaded = False
    logger.info('START: shared-file reader only; 09:14-15:30 IST; profile=%s; dry_run=%s; entries use latest completed signal candle with prior-close next-minute open estimate; active stops use fast fetched-candle checks',
                a.profile, a.dry_run)
    logger.info('ENTRY_TYPES_DISABLED %s', ','.join(adapter.engine.DISABLED_ENTRY_TYPES))
    logger.info('EXIT_RULE_CONFIG mode=%s %s',a.mode,' '.join(f'{r}={"ON" if getattr(adapter.engine,"EXIT_"+r+"_ENABLED",False) else "OFF"}' for r in adapter.engine.EXIT_RULE_NAMES))
    _rule_summary_log(logger,ledger,a.mode,now.date().isoformat())
    try:
        history = load_previous(a.previous_file, now.date())
        history_loaded = True
        paths = select_files(a.data_dir, a.file, now.date())
        warmed = feed.read(paths)
        logger.info('FEED_CACHE_READY rows=%s latest=%s', len(warmed), warmed.datetime.iloc[-1])
    except (FeedError, OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        logger.info('FEED_CACHE_WARMUP_DEFERRED reason=%s',
                    str(exc) if isinstance(exc, (FeedError, ValueError)) else type(exc).__name__)
    active_position = None
    last_stamp, last_error, retry_at, missing_context_logged = None, None, None, None
    last_mark_sent, last_mark_error, last_mark_suppressed = None, None, None
    try:
        while True:
            now = datetime.now(IST)
            phase = session_phase(now, a.allow_weekend)
            if phase == 'closed':
                break
            if phase == 'waiting' or now.second < a.fetch_second:
                time.sleep(min(a.poll, 5.))
                continue
            if retry_at is not None and now < retry_at:
                time.sleep(min(a.poll, (retry_at-now).total_seconds()))
                continue
            try:
                expected = pd.Timestamp(now.replace(tzinfo=None)).floor('min')-pd.Timedelta(minutes=1)
                if expected != last_stamp:
                    fast_payload = read_fast_candles(ROOT/'live/state/latest_nifty_candles.json')
                    fast_read_at = datetime.now(IST).isoformat(timespec='seconds')
                    fast_candle = fast_candle_for(fast_payload, expected)
                    stop_position = (broker.index_position() if broker is not None else active_position)
                    if stop_position and _exit_rule_name(stop_position.get('stop_reason')) and ledger is not None:
                        try:
                            ctx=ledger.rule_context(a.mode,'|'.join(position_identity(stop_position['row'])),stop_position['stop_reason'])
                            if ctx:stop_position={**stop_position,'exit_rule_context':ctx}
                        except (sqlite3.Error,TypeError,ValueError):logger.warning('RULE_CONTEXT_READ_FAILED at fast stop')
                    fast_event = fast_stop_event(stop_position, fast_candle) if fast_candle else None
                    fast_exit = fast_event is not None
                    if fast_exit:
                        finished = datetime.now(IST)
                        if session_phase(finished, a.allow_weekend) == 'closed':
                            break
                        result = fast_exit_result(a.profile, a.mode, fast_event, fast_payload,
                                                  fast_candle, finished.isoformat(timespec='seconds'),
                                                  fast_read_at)
                    else:
                        paths = select_files(a.data_dir, a.file, now.date())
                        raw = feed.read(paths, fast_payload if fast_candle else None)
                        if not history_loaded:
                            history = load_previous(a.previous_file, now.date())
                            history_loaded = True
                        result = evaluate(raw, now, a.profile, history)
                        if stop_position and str(stop_position.get('stop_reason','')).startswith(('R3_','X1_','X2_','X3_','X4_','X6_')):
                            # The Excel fallback may have the completed candle when
                            # the fast JSON does not; honour the previously active stop.
                            completed_stop=raw[raw.datetime.eq(expected)]
                            if len(completed_stop)==1:
                                observed=completed_stop.iloc[0].to_dict()
                                fallback=fast_stop_event(stop_position,observed)
                                if fallback is not None:
                                    fast_exit=True
                                    result=fast_exit_result(a.profile,a.mode,fallback,{'saved_at':feed.updated_at},observed,datetime.now(IST).isoformat(timespec='seconds'),feed.read_at)
                        # Suppress a slow full replay that crossed the cutoff/minute.
                        finished = datetime.now(IST)
                        if session_phase(finished, a.allow_weekend) == 'closed':
                            break
                        if finished.replace(second=0, microsecond=0) != now.replace(second=0, microsecond=0):
                            raise FeedError('Minute changed during evaluation; suppressing late decision')
                        result['source_updated_at'] = feed.updated_at
                        result['execution_mode'] = a.mode
                        result['source_read_at'] = feed.read_at
                        result['signal_detected_at'] = finished.isoformat(timespec='seconds')
                        result['confirmed_at'] = result['signal_detected_at']
                        if result['previous_context'].startswith('UNAVAILABLE') and missing_context_logged != now.date():
                            logger.warning('PREVIOUS_CONTEXT_UNAVAILABLE %s; continuing with current-day NIFTY candles',
                                           result['previous_context'])
                            missing_context_logged = now.date()
                    if (broker is not None and not any(
                            event.get('action') in ('BUY_OPTION','EXIT')
                            for event in result['actions'])):
                        try:
                            prior_broker_state = broker._state()
                            reconciled_state = broker.reconcile()
                            if (str(prior_broker_state.get('status', '')).upper() != 'FLAT' and
                                    str(reconciled_state.get('status', '')).upper() == 'FLAT'):
                                logger.info('BROKER_POSITION_RECONCILED_FLAT reason=%s prior_status=%s order_id=%s',
                                            reconciled_state.get('last_reconcile_reason', 'UNKNOWN'),
                                            prior_broker_state.get('status', 'UNKNOWN'),
                                            prior_broker_state.get('dhan_order_id', 'unavailable'))
                        except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
                            logger.warning('BROKER_RECONCILE_UNAVAILABLE reason=%s', type(exc).__name__)
                    deliver(result, ledger, adapter.telegram, logger, a.dry_run, a.include_exits, audit, broker, entry_audit)
                    if fast_exit:
                        active_position = None
                    else:
                        position = result.get('position')
                        # Keep a previously activated premium stop during temporary
                        # CSV/feed outages; never loosen a known R3 stop.
                        if position and stop_position and position_identity(position['row'])==position_identity(stop_position['row']) and str(stop_position.get('stop_reason','')).startswith(('R3_','X1_','X2_','X3_','X4_','X6_')):
                            direction=1 if position['row']['side']=='CE' else -1
                            if direction*(float(stop_position['stop'])-float(position['stop']))>0:
                                position={**position,'stop':float(stop_position['stop']),'stop_reason':stop_position['stop_reason'],'exit_rule_context':stop_position.get('exit_rule_context')}
                                result['position']=position
                        _log_rule_position(logger,ledger,result,position,stop_position)
                        active_position = ({**position, 'checked_through': result['source_latest']}
                                           if position else None)
                        if broker is not None and position:
                            broker.update_index_position(position, result['source_latest'])
                    try:
                        premium_track_position(tracker,result,broker,ledger)
                    except (OSError,ValueError,KeyError,RuntimeError) as exc:
                        if tracker is not None:tracker.update()
                        logger.warning('PREMIUM_TRACKER_STATE_UNAVAILABLE %s',type(exc).__name__)
                    if marker is not None and result.get('position'):
                        position_row = result['position'].get('row') or {}
                        mark_identity = '|'.join(str(position_row.get(k, ''))
                                                     for k in ('date', 'entry_time', 'side', 'setup'))
                        matching_entry = any(event.get('action') == 'BUY_OPTION' and
                            '|'.join(str(event.get(k, '')) for k in ('date', 'entry_time', 'side', 'setup')) == mark_identity
                            for event in result.get('actions', []))
                        if a.mode == 'live' and broker is not None and not matching_entry:
                            try:
                                broker.refresh_order_details()
                            except Exception as exc:
                                logger.warning('BROKER_ORDER_REFRESH_UNAVAILABLE reason=%s', type(exc).__name__)
                        if a.mode == 'paper' and not paper_entry_confirmed(result, ledger):
                            if mark_identity != last_mark_suppressed:
                                logger.warning('PAPER_MARK_SUPPRESSED entry alert not confirmed signal=%s entry=%s side=%s setup=%s',
                                               position_row.get('signal_time', 'unknown'),
                                               position_row.get('entry_time', 'unknown'),
                                               position_row.get('side', 'unknown'),
                                               position_row.get('setup', 'unknown'))
                                last_mark_suppressed = mark_identity
                        else:
                            last_mark_suppressed = None
                            try:
                                mark = marker.mark(result)
                                if mark:
                                    logger.info(mark['text'], extra={'mark_positive': mark['positive']})
                                    seen = datetime.fromisoformat(mark['seen_at'])
                                    if not a.dry_run and (last_mark_sent is None or
                                            last_mark_sent[0] != mark['identity'] or
                                            last_mark_sent[2] != mark.get('broker_status') or
                                            (seen-last_mark_sent[1]).total_seconds() >= MARK_TELEGRAM_INTERVAL_SECONDS):
                                        last_mark_sent = (mark['identity'], seen, mark.get('broker_status'))
                                        try:
                                            adapter.telegram(('\U0001f7e2 ' if mark['positive'] else '\U0001f534 ') + mark['text'])
                                        except Exception:
                                            logger.warning('%s_MARK_TELEGRAM_DELIVERY_UNKNOWN', a.mode.upper())
                                    last_mark_error = None
                            except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException) as exc:
                                detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                                if detail != last_mark_error:
                                    logger.warning('%s_MARK_UNAVAILABLE %s', a.mode.upper(), detail)
                                    last_mark_error = detail
                    last_stamp, last_error, retry_at = expected, None, None
                    logger.info('CHECKED source=%s data_read=%s signal_detected=%s actions=%s route=%s',
                                result['source_latest'], result.get('source_read_at'),
                                result['signal_detected_at'], len(result['actions']),
                                'FAST_EXIT' if fast_exit else 'FULL_REPLAY')
            except (FeedError, OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
                unavailable = isinstance(exc, (FeedUnavailable, FileNotFoundError, pd.errors.EmptyDataError))
                retry_at = datetime.now(IST)+timedelta(seconds=5) if unavailable else None
                detail = str(exc) if isinstance(exc, (FeedError, ValueError)) else type(exc).__name__
                detail = detail or type(exc).__name__
                error = (now.strftime('%H:%M'), detail)
                if error != last_error:
                    logger.warning('WAITING_FOR_FEED %s; retry_in=%ss', detail, 5 if unavailable else a.poll)
                    last_error = error
            time.sleep(a.poll)
    finally:
        if tracker is not None:tracker.close()
        _rule_summary_log(logger,ledger,a.mode,datetime.now(IST).date().isoformat())
        if ledger is not None:
            ledger.db.close()
        logger.info('STOP: monitor ended; shared collector untouched')


if __name__ == '__main__':
    main()
