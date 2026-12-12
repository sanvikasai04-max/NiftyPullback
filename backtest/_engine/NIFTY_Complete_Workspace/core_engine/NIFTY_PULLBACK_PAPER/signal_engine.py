"""Frozen OHLC research signal adapter. No broker, network, or order calls.
Bar timestamp is the START of a minute in Asia/Kolkata; supply completed bars only.
"""
from pathlib import Path
import importlib.util
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pullback_checkpoint',ROOT/'range_transition_next/validate.py')
checkpoint=importlib.util.module_from_spec(spec);spec.loader.exec_module(checkpoint)
KEY=['date','time','side']; METRICS=['entry','sl','risk','mfe','mae','one_minute_late_mfe']
MODELS={'retained':'model_progressive_anchor_close','baseline':'model_baseline_506'}

def normalize(bars):
    g=pd.DataFrame(bars).copy()
    if g.empty: return g
    required=['datetime','open','high','low','close']
    if not set(required)<=set(g): raise ValueError('Missing OHLC columns')
    dt=pd.to_datetime(g.datetime,errors='raise')
    if dt.dt.tz is not None: dt=dt.dt.tz_convert('Asia/Kolkata').dt.tz_localize(None)
    if dt.isna().any() or (dt!=dt.dt.floor('min')).any(): raise ValueError('Invalid minute timestamps')
    g['datetime']=dt
    g=g.sort_values('datetime').reset_index(drop=True)
    if g.datetime.duplicated().any(): raise ValueError('Duplicate candles')
    for c in required[1:]: g[c]=pd.to_numeric(g[c],errors='raise')
    if not np.isfinite(g[required[1:]].to_numpy()).all(): raise ValueError('Invalid OHLC')
    if ((g.high<g[['open','close','low']].max(axis=1))|(g.low>g[['open','close','high']].min(axis=1))).any(): raise ValueError('Inconsistent OHLC')
    g['date']=g.datetime.dt.strftime('%Y-%m-%d');g['t']=g.datetime.dt.strftime('%H:%M')
    return g

def session(bars):
    g=normalize(bars)
    if g.empty:return g
    if g.date.nunique()!=1: raise ValueError('One session only')
    if len(g)>375 or g.t.tolist()!=pd.date_range('2000-01-01 09:15',periods=len(g),freq='min').strftime('%H:%M').tolist(): raise ValueError('Missing or non-session bars; fail closed')
    return g

def audit_session(bars,model='retained'):
    """Research batch mode: includes FUTURE outcomes. Never route orders from it."""
    flag=MODELS[model];g=session(bars)
    if len(g)<2:return pd.DataFrame(columns=KEY+METRICS)
    d=checkpoint.frame(g,g.date.iloc[0])
    if d.empty:return pd.DataFrame(columns=KEY+METRICS)
    return d[d[flag]].copy()

def execution_fields(g,r):
    i=g.index[g.t==r['time']][0];s=1 if r['side']=='BUY' else -1
    col='low' if s==1 else 'high';raw=float(g.iloc[i-1][col]);entry=float(r['entry'])
    if s*(entry-raw)<=1e-7:raw=float(g.iloc[i][col])
    risk=round(s*(entry-raw),2);body=abs(float(g.iloc[i].close-g.iloc[i].open))
    # Unmodified structural stop; do not replace a too-wide stop with a clipped one.
    return {'date':r['date'],'time':r['time'],'side':r['side'],'signal_id':f"NIFTY_PULLBACK:{r['date']}:{r['time']}:{r['side']}",'entry':entry,'research_sl':float(r['sl']),'structural_sl':round(raw,2),'structural_risk':risk,'body':round(body,2),'execution_eligible':bool(0<risk<=25 and body<=25),'reference':str(r.get('reference','')),'anchor':str(r.get('anchor',''))}

def on_closed_bars(bars,model='retained'):
    """Only signals at the last completed bar. No future outcomes exposed.
    Rebuild state from 09:15 each time, even though first candle cannot signal.
    Caller must guarantee the last supplied candle has closed and is fresh.
    """
    g=session(bars)
    if len(g)<2 or g.t.iloc[-1]>='15:09':return [] # 15:09 bar closes at 15:10 cutoff
    a=audit_session(g,model)
    return [execution_fields(g,r) for r in a[a.time==g.t.iloc[-1]].to_dict('records')]
