from pathlib import Path
import sys, hashlib, json
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'archive'))
from pullback_engine import Bar, scan, apply_location, E
from price_range_gate import range_gate
from post_failure_gate import gate, Failure
from run_validation import run as archived_run, EXPECTED

def stop(bars,i,s):
    p=bars[i].c; prior=bars[i-1]; cur=bars[i]
    raw=prior.l if s==1 else prior.h
    if s*(p-raw)<=E: raw=cur.l if s==1 else cur.h
    return round(s*max(s*raw,s*p-25),2)

def hit(b,sl,s): return s*((b.l if s==1 else b.h)-sl)<=E

def run(bars):
    rows,ev=scan(bars); base=apply_location(rows,210)
    a0,_=range_gate(bars,base,structural_release=True,lane_events=ev)
    first=next((a for a in a0 if a['price_range_decision']=='STRUCTURE_PASS'),None)
    lookup={b.t:i for i,b in enumerate(bars)}
    failure=None
    if first:
        i=lookup[first['time']];s=1 if first['side']=='BUY' else -1;sl=stop(bars,i,s)
        h=next((b for b in bars[i+1:] if hit(b,sl,s)),None)
        if h: failure=Failure(first['time'],h.t,first['side'])
    z,fe=gate(bars,base,failure) if failure else ([dict(a,reentry_decision=a['entry_decision'],range_state='OFF',range_low=None,range_high=None,range_low_time='',range_high_time='',range_break_time='') for a in base],[])
    out,_=range_gate(bars,z,structural_release=True,lane_events=ev)
    return out

def excursion(bars,i,s,entry,sl):
    mfe=mae=0.; ft=ht=''
    for b in bars[i:]:
        if b.t>'15:10':break
        if hit(b,sl,s):
            mae=max(mae,s*(entry-sl),s*(entry-b.o));ht=b.t;break
        f=s*((b.h if s==1 else b.l)-entry);a=s*(entry-(b.l if s==1 else b.h))
        if f>mfe+E:mfe=f;ft=b.t
        mae=max(mae,a)
    return [round(mfe,2),round(mae,2),ht,ft]

def calc(bars,a):
    lookup={b.t:i for i,b in enumerate(bars)};i=lookup[a['time']];b=bars[i];s=1 if a['side']=='BUY' else -1;sl=stop(bars,i,s);risk=round(s*(b.c-sl),2)
    r=dict(a,entry=b.c,sl=sl,risk=risk)
    r.update(dict(zip(['mfe','mae','sl_hit','mfe_time'],excursion(bars,i+1,s,b.c,sl))))
    for n,label in [(1,'next_open'),(2,'one_minute_late')]:
        eligible=i+n<len(bars) and bars[i+n].t<'15:10'
        p=bars[i+n].o if eligible else None;rr=round(s*(p-sl),2) if eligible else None
        eligible=eligible and E<rr<=25+E and not any(hit(z,sl,s) for z in bars[i+1:i+n])
        r.update({label+'_entry':p,label+'_risk':rr,label+'_status':'ELIGIBLE' if eligible else 'CANCEL'})
        r.update(dict(zip([label+'_mfe',label+'_mae',label+'_hit',label+'_mfe_time'],excursion(bars,i+n,s,p,sl) if eligible else [None,None,'',''])))
    return r

def summary(g):
    return dict(signals=len(g),buy=int((g.side=='BUY').sum()),sell=int((g.side=='SELL').sum()),weak=int((g.mfe<20).sum()),mfe50=int((g.mfe>=50).sum()),mfe70=int((g.mfe>=70).sum()),mfe100=int((g.mfe>=100).sum()),best=round(g.mfe.max(),2) if len(g) else 0,eligible_next=int((g.next_open_status=='ELIGIBLE').sum()),next70=int((g.next_open_mfe>=70).sum()),eligible_late=int((g.one_minute_late_status=='ELIGIBLE').sum()),late70=int((g.one_minute_late_mfe>=70).sum()),late100=int((g.one_minute_late_mfe>=100).sum()))

def main():
    data=pd.read_csv(ROOT/'raw.csv');data['date']=data.datetime.str[:10];data['t']=data.datetime.str[11:16];data=data[(data.t>='09:15')&(data.t<='15:29')]; all_a=[]; all_e=[]; daily=[];checks=[]
    # Retain only dates with exactly the expected 375 unique minute labels.
    expected=pd.date_range('2000-01-01 09:15','2000-01-01 15:29',freq='min').strftime('%H:%M').tolist()
    frozen=pd.read_csv(ROOT/'frozen_270_entries.csv'); regression=set(frozen.date)
    for day,g in data.groupby('date'):
        if not(day.startswith('2026-09') or day in regression):continue
        g=g.sort_values('t');
        if g.t.tolist()!=expected:print('excluded',day,len(g));continue
        bars=[Bar(x.t,x.open,x.high,x.low,x.close) for x in g.itertuples()];a=run(bars); selected=[]; aud=[]
        for row in a:
            if row['time']>='15:10':continue
            r=dict(date=day,**calc(bars,row));r['accepted']=row['price_range_decision']=='STRUCTURE_PASS';aud.append(r)
            if r['accepted']:selected.append(r)
        all_a.extend(aud);all_e.extend(selected)
        m=pd.DataFrame(selected,columns=['side','mfe','next_open_status','next_open_mfe','one_minute_late_status','one_minute_late_mfe']) if not selected else pd.DataFrame(selected)
        daily.append(dict(date=day,bars=len(bars),candidates=len(aud),day_range=round(max(b.h for b in bars if b.t<='15:10')-min(b.l for b in bars if b.t<='15:10'),2),**summary(m)))
        if day.startswith('2026-09'):
            key=lambda aa:[(r['time'],r['side'],r['reference'],r['price_range_decision']) for r in aa]
            prefix=all(key(run(bars[:k]))==key([r for r in a if r['time']<=bars[k-1].t]) for k in [60,120,180,240,300,355]);mir=run([Bar(b.t,-b.o,-b.l,-b.h,-b.c) for b in bars]); mirror=key(a)==[(r['time'],'SELL' if r['side']=='BUY' else 'BUY',r['reference'],r['price_range_decision']) for r in mir]; checks.append(dict(date=day,prefix_6=prefix,mirror=mirror))
    a=pd.DataFrame(all_a);e=pd.DataFrame(all_e);d=pd.DataFrame(daily);sep=e[e.date.str.startswith('2026-09')];sa=a[a.date.str.startswith('2026-09')];sd=d[d.date.str.startswith('2026-09')];
    for name,x in [('september_entries',sep),('september_audit',sa),('september_daily',sd),('archive_regression_entries',e[~e.date.str.startswith('2026-09')]),('archive_daily',d),('checks',pd.DataFrame(checks))]:x.to_csv(ROOT/(name+'.csv'),index=False)
    missed=sa[(~sa.accepted)&(sa.one_minute_late_mfe>=70)].sort_values('one_minute_late_mfe',ascending=False);missed.to_csv(ROOT/'september_missed.csv',index=False)
    print('SEPTEMBER DAILY\n',sd.to_string(index=False)); print('SUMMARY',summary(sep),'days',int((sd.mfe70>0).sum()),int((sd.late70>0).sum()));print('CHECKS',pd.DataFrame(checks).sum(numeric_only=True).to_dict());print('MISSED',len(missed),missed.price_range_decision.value_counts().to_dict());print('MISSED PER DAY\n',missed.drop_duplicates('date')[['date','time','side','risk','mfe','mae','one_minute_late_mfe','price_range_decision']].sort_values('date').to_string(index=False))
    base=e[~e.date.str.startswith('2026-09')]; keys=['date','time','side']; merged=frozen.merge(base,on=keys,suffixes=('_saved','_archive'));print('regression archive',len(base),'matches',len(merged),'matched major',(merged.mfe_saved>=70).sum(),'metric exact',((merged.sl_saved-merged.sl_archive).abs()<1e-6).sum());print('archive reg',summary(base));
    parity=frozen.merge(base[keys+['entry','sl','risk','mfe','mae']],on=keys,how='outer',suffixes=('_saved','_archive'),indicator=True);parity.to_csv(ROOT/'checkpoint_parity.csv',index=False)
    for m,g in e.groupby(e.date.str[:7]):print(m,summary(g))
    for _,g in sd.groupby(pd.to_datetime(sd.date).dt.to_period('W-SUN')): print('week',g.date.min(),g.date.max(),g[['signals','weak','mfe70','mfe100','late70']].sum().to_dict(),int((g.mfe70>0).sum()),int((g.late70>0).sum()))
    # Archive original checkpoint (original failure and stop behavior).
    for day,expected_signals in EXPECTED.items():
        g=data[data.date==day]; bars=[Bar(x.t,x.open,x.high,x.low,x.close) for x in g.itertuples()]; aa,*_=archived_run(bars,210); actual=[(r['time'],r['side'],r['reference']) for r in aa if r['price_range_decision']=='STRUCTURE_PASS'];print('archive original',day,actual==expected_signals,len(actual))
if __name__=='__main__':main()
