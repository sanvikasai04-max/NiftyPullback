"""Research-only qualification layer. Inputs are prior saved candidate audit and raw OHLC; no upstream scanner parity claim."""
from pathlib import Path
import sys, pandas as pd, numpy as np
ROOT=Path(__file__).resolve().parent; HOME=ROOT.parent
sys.path.insert(0,str(HOME/'protected_swing'))
from research import Bar,ledger,range_ok,E

def evaluate(bars, rows):
    led={k:ledger(bars,k) for k in (1,2,3)}; ix={b.t:i for i,b in enumerate(bars)}; out=[]
    for r in rows:
        i=ix[r['time']]; b=bars[i]; s=1 if r['side']=='BUY' else -1; v={}
        risk=r['risk']; valid=bool(r['body_ok'] and 0<risk<=25+E and r['signed_extension']<=210+E and not r['opposing_ladder'] and r['decision']!='PENDING_PROBE')
        # A reclaim or genuine external sequence must not be classified as ordinary internal noise.
        explicit=any(r[e] in ('EXTERNAL','FIRST_RECLAIM','RETEST_RECLAIM') for e in ('fail_evidence','parent_evidence')) or bool(r['nested'])
        v['external_evidence']=explicit
        for k,L in led.items():
            d,prot,events,broken,bt,p=L[i]; prev=L[i-1]; p=[x for x in p if x[1]<b.t]; hs=[x for x in p if x[0]==s]; ls=[x for x in p if x[0]==-s]
            good=False; near=False; outside=False; progress=np.nan; efficiency=np.nan; room=np.nan; contraction=False; box=False; chain=False
            if len(hs)>=2 and len(ls)>=2:
                h0,h1=hs[-2:]; l0,l1=ls[-2:]; q=sorted([h0,h1,l0,l1],key=lambda x:x[1]);
                # Comparable extrema from two consecutive cycles, not arbitrary old pivots.
                if all(q[z][0]!=q[z+1][0] for z in range(3)):
                    hi=max(s*h0[2],s*h1[2]);lo=min(s*l0[2],s*l1[2]);span=hi-lo
                    if span>E:
                        dh=s*(h1[2]-h0[2]); dl=s*(l1[2]-l0[2]); progress=min(dh,dl)/span
                        path=sum(abs(q[z+1][2]-q[z][2]) for z in range(3)); efficiency=abs(q[-1][2]-q[0][2])/path if path>E else 0
                        room=hi-s*b.c; box=bool(s*b.c<hi-E and s*b.c>lo+E)
                        contraction=bool(dh<=E and dl>=-E or dh>=-E and dl<=E) # mixed extrema: expanding or contracting; narrow below
                        contraction=bool(dh<=E and dl>=-E)
                        # A gradual leg: both directional extremes advance, latest pullback respects origin, and fresh confirmation follows it.
                        # Last directional impulse must precede pullback; preserve actual candidate pullback boundary and major protection.
                        seg=bars[ix[h1[1]]+1:i+1] if h1[1]<b.t else []
                        chain=bool(dh>E and dl>E and h1[1]<l1[1]<b.t and h1[1]<r['structure_reference'] and h1[1]<r['pullback_extreme_time'] and s*(r['pullback_extreme']-l0[2])>E and seg and min(s*(z.l if s==1 else z.h) for z in seg)>s*l0[2]+E)
                        hierarchy=prev[0] in (0,s) or (prev[1] and s*(b.c-prev[1][2])>E)
                        other=[led[j][i-1] for j in (1,2,3) if j>k]; higher=all(z[0] in (0,s) or (z[1] and s*(b.c-z[1][2])>E) for z in other)
                        clear=bool(chain and range_ok(r,bars,i,s,l1,h1))
                        good=bool(valid and chain and hierarchy and higher and clear)
                        outside=bool(good and s*(b.c-h1[2])>E)
                        near=bool(good and room>=risk-E and prev[0]==s and prev[1] and s*(r['pullback_extreme']-prev[1][2])>=-E and (r['local_bos'] or r['local_progress']))
            v.update({f'progress{k}':progress,f'efficiency{k}':efficiency,f'room{k}':room,f'box{k}':box,f'contract{k}':contraction,f'chain{k}':chain,f'outside{k}':outside,f'gradual{k}':near})
        out.append(dict(date=r['date'],time=r['time'],side=r['side'],**v))
    return out

def metrics(g):
    return dict(signals=len(g),weak=int((g.mfe<20).sum()),mfe50=int((g.mfe>=50).sum()),mfe70=int((g.mfe>=70).sum()),mfe100=int((g.mfe>=100).sum()),late70=int((g.one_minute_late_mfe>=70).sum()),days70=g.loc[g.mfe>=70,'date'].nunique(),dayslate70=g.loc[g.one_minute_late_mfe>=70,'date'].nunique())

def main():
    a=pd.read_csv(HOME/'protected_swing/audit.csv'); raw=pd.read_csv(HOME/'sequence_research/raw.csv');raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16]; raw=raw[raw.t.between('09:15','15:29')]; out=[];checks=[]
    for day,g in raw[raw.date.isin(a.date)].groupby('date'):
        bars=[Bar(x.t,x.open,x.high,x.low,x.close) for x in g.sort_values('t').itertuples()];assert len(bars)==375
        rows=a[a.date==day].to_dict('records'); f=evaluate(bars,rows);out.extend(f)
        def frame(x):return pd.DataFrame(x).reset_index(drop=True)
        ncheck=0
        for n in (90,180,300):
            small=[r for r in rows if r['time']<=bars[n-1].t]; ncheck+=frame(evaluate(bars[:n],small)).equals(frame([x for x in f if x['time']<=bars[n-1].t]))
        mr=[]
        for r in rows:
            z=dict(r);z['side']='BUY' if r['side']=='SELL' else 'SELL';z['pullback_extreme']=-r['pullback_extreme']
            for stem in ('range_','price_range_'):
                z[stem+'low']=-r[stem+'high'];z[stem+'high']=-r[stem+'low'];z[stem+'low_time']=r[stem+'high_time'];z[stem+'high_time']=r[stem+'low_time']
            mr.append(z)
        m=evaluate([Bar(b.t,-b.o,-b.l,-b.h,-b.c) for b in bars],mr)
        for x in m:x['side']='BUY' if x['side']=='SELL' else 'SELL'
        checks.append(dict(date=day,prefix_pass=ncheck,mirror=frame(m).equals(frame(f))))
    d=a.merge(pd.DataFrame(out),on=['date','time','side'],validate='one_to_one');base=d.trial_hierarchy
    # Frozen audit only flags matching keys, so report covered runner losses plus absent keys separately.
    frozen=pd.read_csv(HOME/'oct_nov_completion/final_entries.csv'); print('Frozen columns',frozen.columns.tolist());
    assert len(d)==3270 and base.sum()==392
    variants={'baseline':base}
    for k in (1,2,3):variants[f'gradual_{k}']=base|d[f'gradual{k}']; variants[f'outside_{k}']=base|d[f'outside{k}']
    variants['gradual_any']=base|d[['gradual1','gradual2','gradual3']].any(axis=1)
    variants['gradual_agree']=base|(d[['gradual1','gradual2','gradual3']].sum(axis=1)>=2)
    variants['outside_any']=base|d[['outside1','outside2','outside3']].any(axis=1)
    # Veto when internal, no explicit external setup, insufficient directional progress on two scales.
    # Evaluate broad sensitivity rather than optimize a single value.
    vetoes={}
    for threshold in (0,.05,.10,.20):
        for room in (0.5,1,2):
            conds=[d[f'box{k}']&(d[f'progress{k}']<=threshold)&(d[f'room{k}']<room*d.risk)&~d[f'outside{k}'] for k in (1,2,3)]
            v=(sum(z.astype(int) for z in conds)>=2)&~d.external_evidence
            name=f'veto_{threshold:g}_{room:g}r';vetoes[name]=v;variants[name]=base&~v
    rows=[];monthly=[];daily=[];changes=[]
    for name,m in variants.items():
        d['accept_'+name]=m
        v=vetoes.get(name,pd.Series(False,index=d.index)); removed=d[base&~m];added=d[~base&m]
        rows.append(dict(variant=name,**metrics(d[m]),added=len(added),removed=len(removed),lost70=int((removed.mfe>=70).sum()),frozen_veto70=int((v&d.frozen&(d.mfe>=70)).sum()),frozen_matches=int((m&d.frozen).sum())))
        for mo,g in d.groupby('month'):monthly.append(dict(variant=name,month=mo,sessions=g.date.nunique(),**metrics(g[m.loc[g.index]])))
        for day,g in d.groupby('date'):daily.append(dict(variant=name,date=day,**metrics(g[m.loc[g.index]])))
        if name!='baseline':
            q=d[base!=m][['date','time','side','risk','entry','sl','mfe','mae','one_minute_late_mfe','frozen','decision','price_range_decision','progress1','progress2','progress3','room1','room2','room3']].copy();q['variant']=name;q['change']=m.loc[q.index].map({True:'ADD',False:'REMOVE'});changes.append(q)
    for name,x in [('audit',d),('overall',pd.DataFrame(rows)),('monthly',pd.DataFrame(monthly)),('daily',pd.DataFrame(daily)),('changes',pd.concat(changes)),('checks',pd.DataFrame(checks))]:x.to_csv(ROOT/(name+'.csv'),index=False)
    print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(checks).sum(numeric_only=True)); print(pd.DataFrame(monthly).query('month=="2026-09"').to_string(index=False))
if __name__=='__main__':main()
