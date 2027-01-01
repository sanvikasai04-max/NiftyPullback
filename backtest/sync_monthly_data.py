"""Fill absent master dates from optional December 2026 workbooks."""
from pathlib import Path
import os
import tempfile
import shutil

import numpy as np
import pandas as pd


class MasterLockedError(PermissionError):
    def __init__(self, merged):
        super().__init__('Master CSV is locked; merged data is available in memory.')
        self.merged = merged


def sync_december_data(data_dir):
    data_dir = Path(data_dir)
    source_dirs = [data_dir, data_dir.parent / 'live' / 'nifty_fetch']
    sources = sorted(p for folder in source_dirs if folder.is_dir() for p in folder.iterdir()
                     if p.suffix.lower() == '.xlsx'
                     and p.stem.lower().startswith('nifty_2026_dec')
                     and not p.name.startswith('~$'))
    if not sources:
        return 0
    master_path = data_dir / 'NIFTY_2026_1min.csv'
    # Strings preserve existing OHLC/volume values when writing the master.
    master = pd.read_csv(master_path, dtype=str, keep_default_na=False)
    required = ['datetime', 'open', 'high', 'low', 'close']
    if not set(required).issubset(master.columns):
        raise ValueError(f'{master_path}: missing required OHLC columns')
    timestamps = pd.to_datetime(master.datetime, format='ISO8601', errors='raise')
    present = set(timestamps.dt.strftime('%Y-%m-%d'))
    expected = pd.date_range('2000-01-01 09:15', periods=375, freq='min').strftime('%H:%M').tolist()
    additions = []
    for source in sources:
        raw = pd.read_excel(source, sheet_name=0, engine='openpyxl')
        raw.columns = [str(c).strip().lower() for c in raw.columns]
        if not set(required).issubset(raw.columns):
            raise ValueError(f'{source}: missing required OHLC columns')
        raw['datetime'] = pd.to_datetime(raw.datetime, dayfirst=True, errors='raise')
        if raw.datetime.dt.tz is not None:
            raw['datetime'] = raw.datetime.dt.tz_convert('Asia/Kolkata').dt.tz_localize(None)
        raw = raw[(raw.datetime.dt.year == 2026) & (raw.datetime.dt.month == 12)]
        for day, group in raw.groupby(raw.datetime.dt.strftime('%Y-%m-%d'), sort=True):
            if day in present:
                continue
            group = group.sort_values('datetime').copy()
            prices = group[['open', 'high', 'low', 'close']].apply(pd.to_numeric, errors='raise')
            valid = (group.datetime.dt.strftime('%H:%M').tolist() == expected
                     and group.datetime.eq(group.datetime.dt.floor('min')).all()
                     and np.isfinite(prices.to_numpy()).all()
                     and (prices > 0).all().all()
                     and (prices.high >= prices[['open', 'low', 'close']].max(axis=1)).all()
                     and (prices.low <= prices[['open', 'high', 'close']].min(axis=1)).all())
            if not valid:
                print(f'Data sync: skipped incomplete/invalid {day} in {source.name}', flush=True)
                continue
            group['datetime'] = group.datetime.dt.strftime('%Y-%m-%d %H:%M:%S')
            additions.append(group.reindex(columns=master.columns, fill_value=''))
            present.add(day)
    if not additions:
        print('Data sync: no missing complete December 2026 dates to add.', flush=True)
        return 0
    merged = pd.concat([master, *additions], ignore_index=True).sort_values('datetime', kind='stable')
    # Replace only after a complete write, leaving the original intact on failure.
    fd, temporary = tempfile.mkstemp(dir=data_dir, prefix='.nifty-sync-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as output:
            merged.to_csv(output, index=False)
        try:
            os.replace(temporary, master_path)
        except PermissionError:
            # OneDrive/Windows may allow writes but deny replacing the file.
            # Open without truncation first: a sharing violation leaves it intact.
            try:
                target_file = open(master_path, 'r+b')
            except PermissionError as exc:
                raise MasterLockedError(merged) from exc
            with target_file as target:
                backup_fd, backup = tempfile.mkstemp(
                    dir=data_dir, prefix='NIFTY_2026_1min.pre-sync-', suffix='.bak')
                with os.fdopen(backup_fd, 'wb') as saved:
                    shutil.copyfileobj(target, saved)
                    saved.flush()
                    os.fsync(saved.fileno())
                try:
                    target.seek(0)
                    with open(temporary, 'rb') as incoming:
                        shutil.copyfileobj(incoming, target)
                    target.truncate()
                    target.flush()
                    os.fsync(target.fileno())
                except Exception:
                    target.seek(0)
                    with open(backup, 'rb') as saved:
                        shutil.copyfileobj(saved, target)
                    target.truncate()
                    target.flush()
                    raise
            print(f'Data sync: Windows write fallback used; original backup: {Path(backup).name}', flush=True)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f'Data sync: added {len(additions)} missing dates / {sum(map(len, additions))} rows to {master_path.name}.', flush=True)
    return len(additions)


def sync_year_master(data_dir, year):
    """Add complete monthly sessions to the yearly Excel and CSV masters."""
    data_dir = Path(data_dir)
    required = ['datetime', 'open', 'high', 'low', 'close']
    master_path = data_dir / f'NIFTY_{year}_1min.xlsx'
    source_dirs = [data_dir, data_dir.parent / 'live' / 'nifty_fetch']
    sources = sorted(p for folder in source_dirs if folder.is_dir() for p in folder.iterdir()
                     if p.suffix.lower() == '.xlsx'
                     and p.stem.lower().startswith(f'nifty_{year}_')
                     and p.resolve() != master_path.resolve()
                     and not p.name.startswith('~$'))
    if master_path.exists():
        master = pd.read_excel(master_path, sheet_name='1min', engine='openpyxl')
        master.columns = [str(c).strip().lower() for c in master.columns]
        if not set(required).issubset(master.columns):
            raise ValueError(f'{master_path}: missing required OHLC columns')
        master = master[required].copy()
        master['datetime'] = pd.to_datetime(master.datetime, errors='raise')
    else:
        master = pd.DataFrame(columns=required)
    csv_path = data_dir / f'NIFTY_{year}_1min.csv'
    if csv_path.exists():
        existing = pd.read_csv(csv_path, float_precision='round_trip')
        existing['datetime'] = pd.to_datetime(existing.datetime, format='mixed')
        master = pd.concat([existing, master], ignore_index=True).drop_duplicates('datetime', keep='first')
    present = set(master.datetime.dt.strftime('%Y-%m-%d')) if len(master) else set()
    expected = pd.date_range('2000-01-01 09:15', periods=375, freq='min').strftime('%H:%M').tolist()
    additions = []
    for source in sources:
        raw = pd.read_excel(source, sheet_name=0, engine='openpyxl')
        raw.columns = [str(c).strip().lower() for c in raw.columns]
        if not set(required).issubset(raw.columns):
            raise ValueError(f'{source}: missing required OHLC columns')
        raw = raw[required].copy()
        raw['datetime'] = pd.to_datetime(raw.datetime, dayfirst=True, errors='raise')
        raw = raw[raw.datetime.dt.year == year]
        for day, group in raw.groupby(raw.datetime.dt.strftime('%Y-%m-%d'), sort=True):
            if day in present:
                continue
            group = group.sort_values('datetime').copy()
            prices = group[['open', 'high', 'low', 'close']].apply(pd.to_numeric, errors='raise')
            valid = (group.datetime.dt.strftime('%H:%M').tolist() == expected
                     and group.datetime.eq(group.datetime.dt.floor('min')).all()
                     and np.isfinite(prices.to_numpy()).all()
                     and (prices > 0).all().all()
                     and (prices.high >= prices[['open', 'low', 'close']].max(axis=1)).all()
                     and (prices.low <= prices[['open', 'high', 'close']].min(axis=1)).all())
            if not valid:
                print(f'Data sync: skipped incomplete/invalid {day} in {source.name}', flush=True)
                continue
            additions.append(group)
            present.add(day)
    if not additions and master.empty:
        return 0
    merged = pd.concat([master, *additions], ignore_index=True).sort_values('datetime', kind='stable')
    if not additions and master_path.exists() and csv_path.exists():
        # Repair a missing date in either master even after an interrupted sync.
        excel_dates = set(pd.to_datetime(pd.read_excel(master_path, usecols=['datetime']).datetime))
        csv_dates = set(existing.datetime)
        if excel_dates == csv_dates == set(merged.datetime):
            return 0
    fd, temporary = tempfile.mkstemp(dir=data_dir, prefix=f'.nifty-{year}-', suffix='.xlsx')
    os.close(fd)
    try:
        merged.to_excel(temporary, sheet_name='1min', index=False, engine='openpyxl')
        try:
            os.replace(temporary, master_path)
        except PermissionError as exc:
            raise PermissionError(f'Close {master_path.name} in Excel and rerun the backtest') from exc
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    fd, temporary = tempfile.mkstemp(dir=data_dir, prefix=f'.nifty-{year}-', suffix='.csv')
    os.close(fd)
    try:
        merged.to_csv(temporary, index=False)
        os.replace(temporary, csv_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f'Data sync: added {len(additions)} dates / {sum(map(len, additions))} rows to {master_path.name}.', flush=True)
    return len(additions)


def sync_yearly_masters(data_dir):
    import re
    data_dir = Path(data_dir)
    years = set()
    for folder in (data_dir, data_dir.parent / 'live' / 'nifty_fetch'):
        if folder.is_dir():
            for path in folder.glob('*.xlsx'):
                match = re.match(r'nifty_(\d{4})_', path.stem, re.I)
                if match and int(match[1]) >= 2027:
                    years.add(int(match[1]))
    return sum(sync_year_master(data_dir, year) for year in sorted(years))


def sync_2027_master(data_dir):
    return sync_year_master(data_dir, 2027)
