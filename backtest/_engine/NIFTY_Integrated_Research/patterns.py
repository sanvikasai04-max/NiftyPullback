"""Causal, direction-symmetric OHLC pattern candidates. No session/date-specific conditions."""
def structural_and_cisd(bars,audit,seq):
    from pullback_engine import LocalSwings
    from run import calc
    local=LocalSwings(bars[0]);by={}
    for r in audit:by.setdefault(r['time'],[]).append(r)
    breaks={};out=[];E=1e-7
    for i,b in enumerate(bars[1:],1):
        local.step(b);prev=bars[i-1]
        for r in by.get(b.t,[]):
            s=1 if r['side']=='BUY' else -1
            if r['decision']=='STRUCTURE_BREAK_THIS_BAR' and r['direction_before']==-s and r['local_bos'] and r['local_progress'] and r['progressive']:
                breaks[s]=r
            if r['entry_decision']!='STRUCTURE_PASS' or r['price_range_decision'] not in ('BLOCK_FAILED_RANGE','BLOCK_PRICE_RANGE','WAIT_FRESH_PULLBACK','WAIT_POST_RANGE_PULLBACK'):continue
            k=breaks.get(s);adv=[p for p in local.pivots if p[0]==-s];di=[p for p in local.pivots if p[0]==s]
            if not k or k['time']>=b.t or r['direction_before']!=0 or r['direction_after']!=s or not all(r[x] for x in ('body_ok','local_bos','local_progress','progressive')) or r['opposing_ladder']:continue
            old=[p for p in adv if p[1]<k['time']];new=[p for p in adv if p[1]>k['time']];last=[p for p in di if p[1]>k['time']]
            # New adverse swing holds inside the pre-break extreme; close breaks a recent directional pivot.
            if old and new and last and s*(new[-1][2]-old[-1][2])>E and s*(b.c-last[-1][2])>E and s*(b.c-k['protected'])>E:
                out.append(dict(calc(bars,r),setup='STRUCTURE_REVERSAL',prior_break=k['time']))
        if i<6:continue
        for s in (1,-1):
            o,h,l,c=b.transform(s);po,ph,pl,pc=prev.transform(s);span=h-l
            lows=[p for p in local.pivots if p[0]==-s];highs=[p for p in local.pivots if p[0]==s]
            if len(lows)<2 or not highs:continue
            ll,prior=lows[-1],lows[-2];hh=highs[-1]
            # Early reversal: new directional trough after an established adverse leg, a confirmed bounce,
            # then a wick sweep of the opposite candle and reclaim of its entire body (not wick high).
            # All pivots were confirmed at or before the current close.
            if not (s*(ll[2]-prior[2])<-E and ll[1]<hh[1]<prev.t and hh[1]>prior[1] and s*(hh[2]-ll[2])>0 and l>s*ll[2]+E and pc<po-E and l<pl-E and c>po+E and c>o+E and c<=ph+E and span>0 and (min(o,c)-l)>=(c-o) and c>=l+.75*span):continue
            # Only the first one-bar sweep/reclaim after that rebound; do not duplicate normal signals.
            if any(r['side']==('BUY' if s==1 else 'SELL') and r['model_progressive_anchor_close'] for r in by.get(b.t,[])):continue
            side='BUY' if s==1 else 'SELL';raw=dict(time=b.t,side=side,reference=prev.t,anchor=ll[1],entry=b.c,sl=s*l,risk=c-l,setup='CISD_RECLAIM',prior_break='')
            # New setup uses the sweep wick, not the prior candle wick, as the structural stop.
            out.append(raw)
    return out


def ict_retests(bars,seq,enable_mss_delay=False):
    """Sweep of a known pivot, displacement closing beyond pre-sweep swing (MSS)
    or opposing body origin (CISD), then retest an uninvalidated OB or FVG.
    The early CISD reclaim path is separate confirmation strength, not a retest.
    All states advance only after a completed candle; no future price outcomes.
    """
    from pullback_engine import LocalSwings
    local=LocalSwings(bars[0]);state={1:None,-1:None};out=[];E=1e-7
    for i,b in enumerate(bars[1:],1):
        prev=bars[i-1]; piv=list(local.pivots);local.step(b)
        if i<5:continue
        for s in (1,-1):
            o,h,l,c=b.transform(s);po,ph,pl,pc=prev.transform(s)
            A=sum(x.h-x.l for x in bars[max(0,i-10):i])/min(i,10)
            if A<=E:continue
            v=state[s]
            if v and (l<v['extreme']-E or i-v['start']>35):v=None
            lows=[q for q in piv if q[0]==-s];highs=[q for q in piv if q[0]==s]
            if lows and highs and l<s*lows[-1][2]-E and c>s*lows[-1][2]+E:
                # sweep must be of a previously confirmed swing, not merely current candle
                prior=[q for q in highs if q[1]>lows[-1][1]]
                if prior:
                    body_origin=next((x.transform(s)[0] for x in reversed(bars[max(0,i-10):i]) if x.transform(s)[3]<x.transform(s)[0]-E),po)
                    v={'start':i,'extreme':l,'mss':s*prior[-1][2],'cisd':body_origin,'shift':None,'zones':[]}
            if not v:state[s]=None;continue
            if v['shift'] is None:
                mss=c>v['mss']+E;cis=c>v['cisd']+E
                if (mss or cis) and c-o>=.8*A and (c-o)/max(h-l,E)>=.6:
                    v['shift']=i;v['kind']='MSS' if mss else 'CISD'
                    # OB: last opposing candle before the displacement
                    for j in range(i-1,max(-1,v['start']-4),-1):
                        a,hh,ll,z=bars[j].transform(s)
                        if z<a-E:v['zones'].append(('OB',ll,hh,j));break
            if v['shift'] is not None:
                if i>=2 and i-v['shift']<=3:
                    left=bars[i-2].transform(s)[1]
                    if l>left+.1*A:v['zones'].append(('FVG',left,l,i))
                v['zones']=[z for z in v['zones'] if c>=z[1]-E]
                # Require retest on a later bar and directional reclaim above zone midpoint,
                # not just a touch. CISD uses FVG; MSS uses OB (FVG also admissible).
                for kind,lo,hi,j in reversed(v['zones']):
                    if i<=max(j,v['shift']) or (v['kind']=='CISD' and kind!='FVG'):continue
                    if l<=hi+E and h>=lo-E and c>o+E and c>(lo+hi)/2 and c>po+E:
                        stop=min(l,lo);risk=c-stop
                        if 0<risk<=25+E:
                            if not (enable_mss_delay and v['kind']=='MSS' and v['shift']-v['start']>8):
                                out.append(dict(time=b.t,side='BUY' if s==1 else 'SELL',reference=prev.t,entry=b.c,sl=s*stop,setup='SWEEP_'+v['kind']+'_'+kind,prior_break=bars[v['shift']].t))
                            v=None;break
            state[s]=v
    return out
