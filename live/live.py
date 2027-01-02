"""Read-only live/paper signal adapter for Pullback + ICT V38 + quality model. Imports shared engine.
No broker order placement. SMC56 historical parity is not live approval.
Re-entry + new selective protection (R1) and ICT_SECOND_ENTRY_AFTER_WIN
run by default through the shared backtest engine. Maximum two ICT entries/day,
only one active position. No new runtime flags.
PQS V3 fixed-schedule primary scoring enabled in shared backtest.py; do not trade blocked virtual positions.
The standalone shadow evaluator uses completed bars and a separately observed open.
Keep yearly data CSVs current for prior-session volatility. Unified quarterly model snapshots shared with backtest; background preparation, no fitting in minute loop.
"""
from pathlib import Path
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import argparse, json, math, os, sys, time, urllib.request
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
# Avoid thread oversubscription during small, minute-by-minute model predictions.
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backtest'))
import backtest as engine
IST=ZoneInfo('Asia/Kolkata')
_ICT_BUNDLE=None
_QUARTER_JOB=None
_QUARTER_ATTEMPT=None

def _ensure_quarter_prepared(day):
    """Start a detached offline preparation once per day if today's quarter is missing.
    Today's inference stays pinned to the incumbent; activate a completed snapshot next session.
    """
    global _QUARTER_JOB,_QUARTER_ATTEMPT
    if day<'2027-01-01' or day!=datetime.now(IST).date().isoformat():return
    q=engine._pqs_quarter(day)
    manifest=engine._quarter_manifest(day)
    if manifest and manifest['quarter']==q:return
    if _QUARTER_ATTEMPT==day or (_QUARTER_JOB is not None and _QUARTER_JOB.poll() is None):return
    _QUARTER_ATTEMPT=day
    import subprocess
    try:
        directory=engine._quarter_path(q).parent
        directory.mkdir(parents=True,exist_ok=True)
        log=directory/f'{q}.prepare.log'
        with log.open('a',encoding='utf-8') as out:
            _QUARTER_JOB=subprocess.Popen([sys.executable,'-B',str(ROOT/'backtest'/'backtest.py'),
                '--prepare-quarter',q,'--workers','1'],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL)
        print(f'ML {q}: offline preparation launched; existing models stay active for this session. Log: {log}',file=sys.stderr,flush=True)
    except OSError as exc:
        print(f'ML {q}: preparation could not launch; existing models retained: {exc}',file=sys.stderr,flush=True)


def encode(obj):
    if hasattr(obj,'item'):return obj.item()
    if isinstance(obj,(pd.Timestamp,datetime)):return obj.isoformat()
    raise TypeError(type(obj).__name__)

def clean(r):
    keep=('date','signal_time','entry_time','side','setup','reference','entry','sl','reason','net','exit_time','exit_price','decision','mfe','mae')
    return {k:r[k] for k in keep if k in r}

def decision(completed, opening, previous, profile=engine.PROFILE,options=engine.DEFAULT_OPTIONS,pqs_context=None):
    """Use completed 09:15-to-previous-minute OHLC and current-minute open estimate.
    Replay hypothetical index state; this is not actual broker state reconciliation.
    """
    ts=pd.Timestamp(opening['datetime']);price=float(opening['open'])
    if ts.tzinfo is not None:ts=ts.tz_convert('Asia/Kolkata').tz_localize(None)
    if not math.isfinite(price) or price<=0 or ts!=ts.floor('min'):raise ValueError('Invalid current-minute opening price')
    if ts.strftime('%H:%M')<'09:15' or ts.strftime('%H:%M')>'15:29':raise ValueError('Outside regular session')
    day=ts.strftime('%Y-%m-%d')
    if profile!='CORE':
        if day not in engine._QUARTER_DAY_PIN:
            engine._QUARTER_DAY_PIN.clear();engine._QUARTER_PIN_MANIFEST.clear()
            engine._QUARTER_PIN_MANIFEST[day]=engine._quarter_manifest(day)
            engine._QUARTER_DAY_PIN[day]=engine._quarter_models(day)
        _ensure_quarter_prepared(day)
    if completed.empty:
        if ts.strftime('%H:%M')!='09:15':raise ValueError('Missing completed bars from 09:15')
        return dict(profile=profile,mode='SHADOW_ONLY',as_of=str(ts),actions=[],position=None)
    g=engine.le.eng.se.session(completed)
    if g.datetime.iloc[-1]+pd.Timedelta(minutes=1)!=ts:raise ValueError('Entry open must immediately follow last completed bar')
    snapshot={'datetime':ts,'open':price,'high':price,'low':price,'close':price}
    prefix=pd.concat([g[['datetime',*engine.OHLC]],pd.DataFrame([snapshot])],ignore_index=True)
    global _ICT_BUNDLE
    day=ts.strftime('%Y-%m-%d')
    if profile!= 'CORE' and len(prefix)>=32 and _ICT_BUNDLE is None:
        _ICT_BUNDLE=engine._load_live_quality_model()
    trades,audit,pos=engine.run_live_session(day,prefix,previous,profile,options=options,bundle=_ICT_BUNDLE,pqs_context=pqs_context)
    now=ts.strftime('%H:%M');actions=[]
    # Exit before entry at the same observed minute, consistent with research replay.
    for r in trades:
        if r['exit_time']==now:actions.append(dict(action='EXIT',**clean(r)))
    for r in audit:
        if r['entry_time']==now and r['decision'] in ('ENTER','SWITCH'):
            actions.append(dict(action='BUY_OPTION',**clean(r)))
        elif r['entry_time']==now and r['decision']=='AFTER_1430':
            actions.append(dict(action='ENTRY_BLOCKED',blocked_reason='AFTER_1430',**clean(r)))
    if pos:pos={**pos,'row':clean(pos['row'])}
    return dict(profile=profile,mode='SHADOW_ONLY',as_of=str(ts),actions=actions,position=pos,
                completed_exits=[dict(action='EXIT',**clean(r)) for r in trades])

def offline(at,profile,options=engine.DEFAULT_OPTIONS):
    ts=pd.Timestamp(at)
    if ts.tzinfo is not None:ts=ts.tz_convert('Asia/Kolkata').tz_localize(None)
    tasks,_=engine.sessions(sorted((ROOT/'data').glob('NIFTY_*_1min.csv')),date=ts.strftime('%Y-%m-%d'),use_packaged_coverage=True)
    if len(tasks)!=1:raise ValueError('No complete bundled historical session for replay')
    day,g,p=tasks[0];current=g[g.datetime.eq(ts)]
    if len(current)!=1:raise ValueError('Replay timestamp not found')
    closed=g[g.datetime.lt(ts)];return decision(closed,{'datetime':ts,'open':float(current.open.iloc[0])},p,profile,options)

def read_feed(a):
    now=datetime.now(IST);minute=now.replace(second=0,microsecond=0)
    if not ('09:15'<=now.strftime('%H:%M')<='15:29'):raise ValueError('Outside session')
    if now.second>=a.deadline:raise ValueError('Entry evaluation window expired')
    opening=json.loads(a.open_json.read_text(encoding='utf-8'))
    if opening.get('status')!='success' or opening.get('source')!='broker_candle_open':raise ValueError('Observed broker candle-open source required')
    published=float(opening['published_epoch']);age=now.timestamp()-published
    if not math.isfinite(age) or not -2<=age<=a.deadline:raise ValueError('Stale observed opening print')
    stamp=pd.Timestamp(opening['datetime'])
    stamp=stamp.tz_localize('Asia/Kolkata') if stamp.tzinfo is None else stamp.tz_convert('Asia/Kolkata')
    if stamp!=pd.Timestamp(minute):raise ValueError('Opening print belongs to wrong minute')
    raw=engine.read_data([a.completed]);today=minute.date().isoformat()
    if ((raw.date==today)&(raw.datetime>=pd.Timestamp(minute.replace(tzinfo=None)))).any():raise ValueError('Completed feed includes forming/future candle')
    closed=raw[raw.date==today]
    # Prior full session is required for previous-day features, unless explicitly unavailable.
    previous=None
    prior=engine.read_data([a.previous]) if a.previous else raw[raw.date<today]
    old=prior[prior.date<today]
    if not old.empty:
        last=old.date.max();g=old[old.date==last];g=engine.le.eng.se.session(g)
        if len(g)==375 and (pd.Timestamp(today)-pd.Timestamp(last)).days<=4:
            previous=(float(g.high.max()),float(g.low.min()),float(g.close.iloc[-1]))
    if previous is None and not a.allow_no_previous:raise ValueError('Previous complete session missing. Supply --previous or explicitly acknowledge --allow-no-previous.')
    result=decision(closed,opening,previous,a.profile,engine.CORE_OPTIONS if a.profile == "CORE" else engine.DEFAULT_OPTIONS)
    finished=datetime.now(IST)
    if finished.replace(second=0,microsecond=0)!=minute or finished.second>=a.deadline:
        raise ValueError('Decision completed outside entry evaluation window; no alert')
    return result

def telegram(text):
    token=os.environ.get('TELEGRAM_BOT_TOKEN');chat=os.environ.get('TELEGRAM_CHAT_ID')
    if not token or not chat:raise ValueError('Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in environment')
    req=urllib.request.Request('https://api.telegram.org/bot'+token+'/sendMessage',data=json.dumps({'chat_id':chat,'text':text}).encode(),headers={'Content-Type':'application/json'},method='POST')
    try:
        with urllib.request.urlopen(req,timeout=8) as r:
            if not json.load(r).get('ok'):raise RuntimeError('Telegram rejected alert')
    except Exception:raise RuntimeError('Telegram send failed (credentials not logged)') from None

def main():
    global _ICT_BUNDLE
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=['CORE',engine.PROFILE],default=engine.PROFILE)
    p.add_argument('--replay-at',help='Offline historical minute, e.g. 2026-12-11T09:27:00')
    p.add_argument('--completed',type=Path,help='Broker completed-candle CSV, today from 09:15')
    p.add_argument('--open-json',type=Path,help='Observed current minute opening-print JSON')
    p.add_argument('--previous',type=Path,help='Previous complete session CSV (if not in --completed)')
    p.add_argument('--allow-no-previous',action='store_true')
    p.add_argument('--watch',action='store_true');p.add_argument('--poll',type=float,default=1.0);p.add_argument('--deadline',type=int,default=15)
    p.add_argument('--telegram',action='store_true',help='Send clearly labelled SHADOW alerts, not broker orders')
    a=p.parse_args()
    if a.poll<=0 or not 1<=a.deadline<=59:p.error('Invalid timing settings')
    if a.replay_at:
        if a.watch or a.telegram:p.error('Offline replay cannot send live alerts')
        print(json.dumps(offline(a.replay_at,a.profile,engine.CORE_OPTIONS if a.profile == "CORE" else engine.DEFAULT_OPTIONS),indent=2,default=encode,allow_nan=False));return
    if not a.completed or not a.open_json:p.error('Use --replay-at or supply --completed and --open-json')
    if a.telegram and not a.watch:p.error('Telegram requires --watch (continuous de-duplication)')
    print('SHADOW ONLY; no broker orders. Historical research profile.',file=sys.stderr,flush=True)
    # Warm model and previous-session context before minute-loop decisions.
    # A failed context warm-up is retried at the next feed evaluation; no silent bypass.
    if a.watch and a.profile!='CORE':
        try:
            _ICT_BUNDLE=engine._load_live_quality_model()
            engine._pqs_models()
            today=datetime.now(IST).date().isoformat()
            engine._QUARTER_PIN_MANIFEST[today]=engine._quarter_manifest(today)
            engine._QUARTER_DAY_PIN[today]=engine._quarter_models(today)
            engine.print_ml_configuration(today,'LIVE / PAPER',bundle=_ICT_BUNDLE)
            _ensure_quarter_prepared(today)
            engine._pqs_live_context(today)
        except (ValueError,OSError,KeyError,RuntimeError) as exc:
            print('PQS startup context pending:',exc,file=sys.stderr,flush=True)
    seen=set();announced=set();last_error=None;last_minute=None
    def trade_key(event):
        return (event['date'],event['entry_time'],event['side'],event['setup'])
    while True:
        try:
            key=datetime.now(IST).strftime('%Y-%m-%d %H:%M')
            if key!=last_minute:
                result=read_feed(a);last_minute=key;last_error=None
                print(json.dumps(result,default=encode,allow_nan=False),flush=True)
                # Intrabar exits are known only after the candle closes. Recover them
                # for entries announced in this process; don't send stale exits at startup.
                events=[e for e in result.get('completed_exits',[]) if trade_key(e) in announced]
                events+=result['actions']
                for event in events:
                    ident=(trade_key(event),event['action'])
                    if a.telegram and ident not in seen:
                        seen.add(ident) # prevent duplicate alert on ambiguous network timeout
                        if event['action']=='BUY_OPTION':announced.add(trade_key(event))
                        telegram('SHADOW ONLY | '+result['profile']+'\n'+json.dumps(event,default=encode))
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            if not a.watch:raise SystemExit(str(exc))
            if str(exc)!=last_error:print('No decision:',exc,file=sys.stderr,flush=True);last_error=str(exc)
        if not a.watch:return
        time.sleep(a.poll)

if __name__=='__main__':main()
