"""Research-only independent nested-range gate. No trade outcome input.
Uses existing close-confirmed SwingTracker. Freeze the enclosing impulse once
both an internal high and an internal low are confirmed. Close outside releases
range only after fresh same-side reference. Experimental, not final.
"""
from collections import defaultdict
from pullback_engine import E, SwingTracker, Bar, load, scan, apply_location

def range_gate(bars, rows, fresh=True, structural_release=False, lane_events=()):
    by=defaultdict(list)
    for r in rows: by[r['time']].append(r)
    lane_by=defaultdict(list)
    for ev in lane_events: lane_by[ev['time']].append(ev)
    sw=SwingTracker(bars[0]); out=[]; events=[]; state='OFF'; bounds=None; bt=''; direction=None; seen=[]; retired=set()
    for b in bars:
        seen.append(b); n=len(sw.pivots)
        if len(seen)>1: sw.step(b)
        def emit(event):
            events.append(dict(time=b.t,event=event,state=state,range_low=bounds[0],range_high=bounds[1],low_time=bounds[2],high_time=bounds[3],break_time=bt,close=b.c))
        if state=='OFF' and len(sw.pivots)>n and len(sw.pivots)>=4:
            p,q,r,t=sw.pivots[-4:]
            pair=sorted((p,q), key=lambda x:x[0]); low,high=pair[0][1],pair[1][1]
            l,h=low.l,high.h
            inner=[x[1].h if x[0]==1 else x[1].l for x in (r,t)]
            key=(low.t,high.t)
            # Both nested pivots must belong to the same unbroken envelope.
            if bars[0].t not in key and key not in retired and all(l+E<v<h-E for v in inner) and all(l-E<=x.c<=h+E for x in seen if x.t>=q[1].t):
                bounds=(l,h,low.t,high.t);state='LOCKED';bt='';direction=None;emit('RANGE_CONFIRMED')
        if state!='OFF':
            l,h,*_=bounds
            outside='BUY' if b.c>h+E else 'SELL' if b.c<l-E else None
            if outside is None and state=='WAIT':
                state='LOCKED';bt='';direction=None;emit('BREAK_CANCELLED')
            elif outside and (state=='LOCKED' or direction!=outside):
                state='WAIT';bt=b.t;direction=outside;emit('RANGE_BREAK_'+outside)
        # A new external impulse may retire a stale range even when the
        # continuation candle is not clean enough to execute a trade.
        # A later opposite structure can then be judged on its own merits.
        retire=False
        if structural_release and state=='WAIT' and b.t>bt:
            sign=1 if direction=='BUY' else -1
            piv=[(x,ct) for k,x,ct in sw.pivots if k==sign and x.t>=bt and ct<=b.t]
            if piv:
                x,ct=piv[-1]; extreme=x.h if sign==1 else x.l
                fresh_break=any(e['side']==direction and e['event'] in ('BREAK','UNCLEAN_BREAK') and e['reference']>bt and e['reference']>x.t for e in lane_by[b.t])
                retire=fresh_break and sign*(b.c-extreme)>E
        for a in by[b.t]:
            d=a.get('reentry_decision',a['entry_decision']);decision=d
            before=state
            if d=='STRUCTURE_PASS' and state!='OFF':
                if state=='LOCKED':decision='BLOCK_PRICE_RANGE'
                elif direction!=a['side'] or (fresh and (b.t<=bt or a['reference']<=bt)):decision='WAIT_POST_RANGE_PULLBACK'
                else:
                    state='OFF';retired.add((bounds[2],bounds[3]));emit('RANGE_RELEASE_'+direction)
            out.append(dict(a,price_range_decision=decision,price_range_state=before,price_range_low=bounds[0] if bounds and before!='OFF' else None,price_range_high=bounds[1] if bounds and before!='OFF' else None,price_range_low_time=bounds[2] if bounds and before!='OFF' else '',price_range_high_time=bounds[3] if bounds and before!='OFF' else '',price_range_break_time=bt if before!='OFF' else ''))
        if retire and state=='WAIT':
            state='OFF';retired.add((bounds[2],bounds[3]));emit('EXTERNAL_STRUCTURE_ESTABLISHED_'+direction)
    return out,events

if __name__=='__main__':
    import pandas as pd
    from post_failure_gate import gate, Failure
    bars=load('data/NIFTY_1m_RAW.csv','2026-12-03'); rows=apply_location(scan(bars)[0],210)
    rows,_=gate(bars,rows,Failure('09:24','09:26','SELL'))
    out,ev=range_gate(bars,rows,structural_release=True,lane_events=scan(bars)[1])
    print(pd.DataFrame(ev).to_string(index=False))
    print(pd.DataFrame(out).query("entry_decision=='STRUCTURE_PASS'")[["time","side","reference","close","reentry_decision","price_range_decision","price_range_low_time","price_range_high_time"]].to_string(index=False))
