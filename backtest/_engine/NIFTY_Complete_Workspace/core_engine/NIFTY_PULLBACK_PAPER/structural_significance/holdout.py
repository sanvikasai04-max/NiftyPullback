"""Untuned August diagnostic: archived scanner -> nested -> protected hierarchy -> significance experiments."""
from pathlib import Path
import sys, importlib.util, pandas as pd, numpy as np
ROOT=Path(__file__).resolve().parent; HOME=ROOT.parent
sys.path.insert(0,str(HOME/'range_ownership'));import ownership as own
sys.path.insert(0,str(HOME/'protected_swing'));import research as prot
spec=importlib.util.spec_from_file_location('significance_layer',ROOT/'research.py');sig=importlib.util.module_from_spec(spec);spec.loader.exec_module(sig)

def frames(bars, day):
    a=own.run_day(bars)
    d=pd.DataFrame([dict(date=day,**own.calc(bars,r)) for r in a if r['time']<'15:10'])
    if d.empty:return d,a
    d['month']=day[:7];d['frozen']=False;d['accept_nested']=d.base|d.opening|d.fresh_direct|d.pending|d.nested
    p=prot.evaluate(bars,d.to_dict('records'));d=d.merge(pd.DataFrame(p),on=['date','time','side'],validate='one_to_one')
    s=d.side.map({'BUY':1,'SELL':-1});d['trial_hierarchy']=d.accept_nested|(d.fresh1&(d.dir2!=-s)&(d.dir3!=-s))|(d.fresh2&(d.dir3!=-s))|d.fresh3
    p=sig.evaluate(bars,d.to_dict('records'));d=d.merge(pd.DataFrame(p),on=['date','time','side'],validate='one_to_one')
    return d,a

def variants(d):
    base=d.trial_hierarchy;out={'archive':d.base,'nested':d.accept_nested,'hierarchy':base,'two_cycle_breakout':base|d[['outside1','outside2','outside3']].any(axis=1),'gradual_agreement':base|(d[['gradual1','gradual2','gradual3']].sum(axis=1)>=2)}
    for room in (0.5,1,2):
        v=(sum((d[f'contract{k}']&d[f'box{k}']&(d[f'room{k}']<room*d.risk)).astype(int) for k in (1,2,3))>=2)&~d.external_evidence&~d.local_bos&~d.local_progress&~d.local_sequence&~d.major_sequence
        out[f'contraction_no_sequence_{room:g}r']=base&~v
    return out

def main():
    raw=pd.read_csv(HOME/'sequence_research/raw.csv');raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];raw=raw[raw.t.between('09:15','15:29')]; frames0=[]; checks=[];days=[]
    # First verify full combined implementation on 63-session saved population by regenerating a full selected subset of sessions.
    prior=pd.read_csv(HOME/'protected_swing/audit.csv')
    sample=['2026-09-01','2026-09-15','2026-10-28','2026-11-06','2026-12-03']
    def signature(d):
        m=variants(d);return [(r.time,r.side,*[bool(mask.loc[r.Index]) for mask in m.values()]) for r in d.itertuples()]
    for day,g in raw[raw.date.isin(sample)|raw.date.str.startswith('2026-08')].groupby('date'):
        g=g.sort_values('t');assert len(g)==375 and g.t.nunique()==375
        bars=[own.Bar(x.t,x.open,x.high,x.low,x.close) for x in g.itertuples()];d,a=frames(bars,day);days.append(day)
        if day in sample:
            prev=prior[prior.date==day];k=['time','side'];keys=set(map(tuple,d[d.trial_hierarchy][k].values));old=set(map(tuple,prev[prev.trial_hierarchy][k].values));print('development full replay',day,len(keys),len(old),keys==old,flush=True);assert keys==old;continue
        if not len(d):continue
        frames0.append(d)
        # Check entire layered decisions on truncated bars and mirror, not just new features. MFE is never in signature.
        full=signature(d);pref=0
        for n in (90,180,300):
            small,_=frames(bars[:n],day);pref+=signature(small)==[r for r in full if r[0]<=bars[n-1].t]
        mirror,_=frames([own.Bar(b.t,-b.o,-b.l,-b.h,-b.c) for b in bars],day);m=[(r[0],'BUY' if r[1]=='SELL' else 'SELL',*r[2:]) for r in signature(mirror)]
        checks.append(dict(date=day,prefix_pass=pref,mirror=m==full));print(day,len(d),int(d.trial_hierarchy.sum()),pref,m==full,flush=True)
    d=pd.concat(frames0,ignore_index=True);d.to_csv(ROOT/'august_audit.csv',index=False);days=sorted(x for x in days if x.startswith('2026-08'));assert len(days)==21
    old=pd.read_csv(ROOT/'audit.csv'); tables=[];daily=[];changed=[]
    for scope,df in [('development_63',old),('august_21',d)]:
        for name,mask in variants(df).items():
            g=df[mask]; removed=df[df.trial_hierarchy&~mask]; added=df[~df.trial_hierarchy&mask]
            tables.append(dict(dataset=scope,variant=name,**sig.metrics(g),removed=len(removed),added=len(added),lost70=int((removed.mfe>=70).sum()),frozen_matches=int(g.frozen.sum()),frozen_veto70=int((df.frozen&~mask&df.trial_hierarchy&(df.mfe>=70)).sum())))
            for day in (days if scope=='august_21' else sorted(df.date.unique())):daily.append(dict(dataset=scope,variant=name,date=day,**sig.metrics(g[g.date==day])))
            for tag,z in [('ADD',added),('REMOVE',removed)]:
                z=z[['date','time','side','entry','sl','risk','mfe','mae','one_minute_late_mfe','frozen','decision','price_range_decision']].copy();z['dataset']=scope;z['variant']=name;z['change']=tag;changed.append(z)
    for name,x in [('holdout_comparison',pd.DataFrame(tables)),('holdout_daily',pd.DataFrame(daily)),('holdout_changes',pd.concat(changed)),('holdout_checks',pd.DataFrame(checks))]:x.to_csv(ROOT/(name+'.csv'),index=False)
    print(pd.DataFrame(tables).to_string(index=False));print(pd.DataFrame(checks).sum(numeric_only=True));print(pd.DataFrame(daily).query('dataset=="august_21" and variant=="hierarchy"').to_string(index=False));d[d.trial_hierarchy].to_csv(ROOT/'august_hierarchy_entries.csv',index=False)
if __name__=='__main__':main()
