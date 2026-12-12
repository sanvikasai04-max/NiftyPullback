"""Research-only execution eligibility overlay. No stop or P&L simulation.
Call with an externally confirmed failed-entry event. All times are bar labels.
Range building and breakout confirmation are provisional operational definitions.
"""
from dataclasses import dataclass
from collections import defaultdict
from pullback_engine import E, load, scan, apply_location, Bar
import pandas as pd

@dataclass(frozen=True)
class Failure:
    entry_time: str
    failure_time: str
    side: str

def gate(bars, rows, failure):
    """One supplied failure event; no assumption that later candidates execute/fail.
    Keep original scanner decisions intact; append separate gate decisions.
    A failed SELL anchors the minimum low through failure; then extends the
    recovery high until first same-side qualified structure signal or breakout.
    Mirror for BUY. Breakout is close-only, and cannot be a re-entry. A new
    reference after breakout is required. Closing inside cancels a pending break.
    """
    by=defaultdict(list)
    for a in rows: by[a['time']].append(a)
    out=[]; events=[]; segment=[]; state='OFF'; lo=hi=None; low_t=high_t=''; direction=None; bt=''
    s=failure.side
    if s not in ('BUY','SELL') or failure.failure_time<=failure.entry_time: raise ValueError('Invalid failure event')
    for b in bars:
        candidates=by[b.t]; transition=''
        if failure.entry_time<=b.t<=failure.failure_time: segment.append(b)
        if b.t==failure.failure_time:
            if not segment or segment[0].t!=failure.entry_time: raise ValueError('Missing entry bar')
            lo_bar=min(segment,key=lambda x:x.l);hi_bar=max(segment,key=lambda x:x.h)
            lo,hi=lo_bar.l,hi_bar.h;low_t,high_t=lo_bar.t,hi_bar.t
            state='BUILD';transition='FAILURE_LOCK'
        elif state=='BUILD':
            # Break of the original favourable extreme can occur before a
            # same-side recovery candidate. For an opposite breakout during
            # discovery require new confirmed opposite structure + local BOS.
            same=any(a['decision']=='STRUCTURE_PASS' and a['side']==s for a in candidates)
            opposite=any(a['decision']=='STRUCTURE_PASS' and a['side']!=s and a['local_bos'] for a in candidates)
            fav=(s=='SELL' and b.c<lo-E) or (s=='BUY' and b.c>hi+E)
            opp=(s=='SELL' and b.c>hi+E) or (s=='BUY' and b.c<lo-E)
            if fav or (opposite and opp):
                state='WAIT_PULLBACK';direction='BUY' if b.c>hi else 'SELL';bt=b.t;transition='RANGE_BREAK_'+direction
            else:
                if s=='SELL' and b.h>hi+E: hi,high_t=b.h,b.t
                if s=='BUY' and b.l<lo-E: lo,low_t=b.l,b.t
                if same: state='LOCKED';transition='RANGE_FROZEN'
        elif state in ('LOCKED','WAIT_PULLBACK'):
            side='BUY' if b.c>hi+E else 'SELL' if b.c<lo-E else None
            if side is None:
                if state=='WAIT_PULLBACK': transition='BREAK_CANCELLED'; state='LOCKED';direction=None;bt=''
            elif state=='LOCKED' or side!=direction:
                state='WAIT_PULLBACK';direction=side;bt=b.t;transition='RANGE_BREAK_'+side
        for a in candidates:
            d=a['entry_decision']; result=d
            if d=='STRUCTURE_PASS' and state!='OFF':
                if state in ('BUILD','LOCKED'): result='BLOCK_FAILED_RANGE'
                elif state=='WAIT_PULLBACK':
                    if b.t<=bt or a['reference']<=bt or a['side']!=direction: result='WAIT_FRESH_PULLBACK'
                    else: result='STRUCTURE_PASS';state='OFF';transition='REENTRY_RELEASE_'+direction
            out.append(dict(a,reentry_decision=result,range_state=state,range_low=lo,range_high=hi,range_low_time=low_t,range_high_time=high_t,range_break_time=bt))
        if transition: events.append(dict(time=b.t,event=transition,state=state,low=lo,high=hi,low_time=low_t,high_time=high_t,break_time=bt,close=b.c))
    return out,events

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--entry',required=True);p.add_argument('--failure',required=True);p.add_argument('--side',choices=['BUY','SELL'],required=True);p.add_argument('--out',default='post_failure_audit.csv');a=p.parse_args()
    bars=load(a.source,'2026-12-03');f=Failure(a.entry,a.failure,a.side);rows=apply_location(scan(bars)[0],210);out,events=gate(bars,rows,f)
    pd.DataFrame(out).to_csv(a.out,index=False);pd.DataFrame(events).to_csv(Path(a.out).with_name('post_failure_events.csv'),index=False)
    # Prefix tests include a fresh underlying scan for each cutoff.
    for k in range(1,len(bars)+1):
        r,e=gate(bars[:k],apply_location(scan(bars[:k])[0],210),f)
        assert r==[x for x in out if x['time']<=bars[k-1].t],k
        assert e==[x for x in events if x['time']<=bars[k-1].t],k
    m=[Bar(b.t,-b.o,-b.l,-b.h,-b.c) for b in bars];mo,me=gate(m,apply_location(scan(m)[0],210),Failure(a.entry,a.failure,'BUY' if a.side=='SELL' else 'SELL'))
    assert [(x['time'],x['reentry_decision']) for x in out]==[(x['time'],x['reentry_decision']) for x in mo]
    assert len(events)==len(me) and all(x['time']==y['time'] and abs(x['low']+y['high'])<E and abs(x['high']+y['low'])<E for x,y in zip(events,me))
    print(pd.DataFrame(events).to_string(index=False));print(pd.DataFrame(out).query("entry_decision == 'STRUCTURE_PASS'")[['time','side','reference','close','reentry_decision']].to_string(index=False));print('Prefix checks',len(bars)-1,'mirror passed')
