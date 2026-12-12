"""Research-only. Range crossing/ownership hypotheses defined before any July results.
All decisions depend on completed OHLC, scanner candidate and verified range event metadata.
"""
from pathlib import Path
import sys,importlib.util,pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent; HOME=ROOT.parent

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
anc=load('ancestry_layer',HOME/'ancestry_research/research.py')
fc=load('continuation_layer',HOME/'fresh_continuation/research.py')
KEY=anc.KEY;E=anc.E;S=anc.SCALES

def evaluate(g,rows):
 h,l,c=[g[x].to_numpy() for x in ('high','low','close')];ts=g.t.tolist();ix={t:i for i,t in enumerate(ts)}
 led={(s,k):anc.ledger(h if s==1 else -l,l if s==1 else -h,s*c,k) for s in (1,-1) for k in S};out=[]
 for r in rows:
  i=ix[r['time']];s=1 if r['side']=='BUY' else -1;hh=h if s==1 else -l;ll=l if s==1 else -h;cc=s*c;ref=ix.get(r['structure_reference'],-1);pi=ix.get(r['pullback_extreme_time'],-1);anchor=ix.get(r['anchor'],-1)
  eligible=bool(r['body_ok'] and abs(r['body'])<=25+E and 0<r['risk']<=25+E and r['signed_extension']<=210+E and r['decision']!='PENDING_PROBE' and 0<=anchor<ref<i and anchor<pi<i and cc[i]>s*r['breakout']+E)
  d={};bounds=[]
  for stem,short in [('range_','failed'),('price_range_','parent')]:
   state=r[stem+'state'];f=ix.get(r[short+'_freeze'],-1);near=s*r[stem+('low' if s==1 else 'high')];far=s*r[stem+('high' if s==1 else 'low')];valid=f>=0 and np.isfinite(near+far) and far>near
   # New crossing from inside on confirmation. Existing range must have been frozen before impulse and pullback.
   cross=bool(valid and f<anchor<ref<i and f<pi<i and near-E<=cc[i-1]<=far+E and cc[i]>far+E)
   firstcross=bool(cross and np.max(cc[f:i])<=far+E)
   # Both edges contained all closes since freeze, no preceding opposite sweep.
   clean=bool(firstcross and np.min(cc[f:i])>=near-E)
   d[short+'_cross']=cross;d[short+'_first_cross']=firstcross;d[short+'_clean_cross']=clean
   bounds.append((state,f,near,far,valid,cross,firstcross,clean,bool(r[short+'_clear'])))
  d['all_clear_or_cross']=all(x[-1] or x[5] for x in bounds);d['all_clear_or_first_cross']=all(x[-1] or x[6] for x in bounds);d['all_clear_or_clean_cross']=all(x[-1] or x[7] for x in bounds)
  d['any_cross']=any(x[5] for x in bounds);d['both_internal']=all(x[4] and x[2]+E<cc[i]<x[3]-E for x in bounds)
  for k in S:
   active,new=led[s,k][i];op=led[-s,k][i][0];prior=led[s,k][i-1][0] if i else ();oldop=led[-s,k][i-1][0] if i else ();e=prior[-1] if prior else None
   # Fresh structural event must own actual scanner pullback and clear its entire prior wick excursion.
   fresh=bool(eligible and new and new['progress'] and new['outerbreak'] and new['j']<ref and new['j']<pi and abs(new['protect']-s*r['pullback_extreme'])<=E)
   # Prior directional state is independent of trade qualification. Newer active opposition cannot be ignored.
   owns=bool(eligible and e and e['i']<=anchor and e['i']<pi and ll[ref:i].min()>e['protect']+E and ll[i]>e['protect']+E and cc[i]>hh[anchor:ref].max()+E)
   progressive=bool(owns and hh[anchor:ref].max()>e['level']+E and ll[ref:i].min()>e['protect']+E)
   origin=new['p'] if fresh else e['i'] if owns else -1
   # New active range can only be crossed by a leg created after freeze, not a stale antecedent.
   after=bool(origin>=0 and all(not x[5] or origin>=x[1] for x in bounds))
   # The old opposite leg is invalidated by a completed close prior to the fresh scanner pullback.
   previous=led[-s,k][max(0,anchor)][0] if anchor>=0 else ()
   old=previous[-1] if previous else None
   invalidated=bool(old and ref>anchor and np.max(cc[anchor:ref+1])>-old['protect']+E and not op)
   d.update({f'fresh_outer{k}':fresh,f'owned_anchor{k}':owns,f'owned_progress{k}':progressive,f'after_freeze{k}':after,f'no_opp{k}':not bool(op),f'invalidated_opp{k}':invalidated,f'opp_active{k}':bool(op),f'prior_active{k}':bool(prior)})
  out.append({**{k:r[k] for k in KEY},**d})
 return pd.DataFrame(out).sort_values(KEY).reset_index(drop=True)

def masks(d):
 count=lambda x:pd.concat(x,axis=1).sum(axis=1);any_=lambda x:count(x)>0
 base=d.model_progressive_anchor_close;fresh=[d[f'fresh_outer{k}']&d[f'no_opp{k}'] for k in S];owned=[d[f'owned_progress{k}']&d[f'no_opp{k}'] for k in S];qual=[(x|y)&d[f'after_freeze{k}'] for x,y,k in zip(fresh,owned,S)]
 new_cross=d.any_cross & d.all_clear_or_cross & any_(qual)
 first=d.any_cross & d.all_clear_or_first_cross & any_(qual)
 clean=d.any_cross & d.all_clear_or_clean_cross & any_(qual)
 inv=[(x|y)&d[f'invalidated_opp{k}'] for x,y,k in zip(fresh,owned,S)]
 # A veto only where both recorded ranges remain internal, opposing ownership across all scales,
 # no fresh direction evidence, and neither range has a valid external/reclaim episode.
 veto=d.both_internal & (count([d[f'opp_active{k}'] for k in S])==3)&~any_([d[f'prior_active{k}'] for k in S])&~d.local_bos&~d.local_progress&~d.exact_clear&~d.external_evidence
 return {'baseline_506':d.model_baseline_506,'continuation_514':base,'cross_established_leg':base|new_cross,'first_cross':base|first,'clean_first_cross':base|clean,'two_scale_cross':base|(d.any_cross&d.all_clear_or_first_cross&(count(qual)>=2)),'prior_protection_invalidated':base|(d.exact_strict&any_(inv)),'prior_protection_invalidated_two_scales':base|(d.exact_strict&(count(inv)>=2)),'owned_anchor_clear':base|(d.exact_strict&(count(owned)>=2)),'conservative_nested_veto':base&~veto}

def main():
 a=pd.read_csv(HOME/'causal_pullback/features.csv',low_memory=False);b=pd.read_csv(HOME/'fresh_continuation/audit.csv',low_memory=False);a=a.merge(b[[x for x in b if x in KEY or x not in a]],on=KEY,validate='one_to_one');raw=pd.read_csv(HOME/'sequence_research/raw.csv');raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];raw=raw[raw.date.isin(a.date)&raw.t.between('09:15','15:29')];target=pd.read_csv(HOME/'fresh_continuation/target137.csv');tar=set(map(tuple,target[KEY].values));out=[];checks=[]
 for day,g in raw.groupby('date'):
  g=g.sort_values('t').reset_index(drop=True);rows=a[a.date==day].to_dict('records');f=evaluate(g,rows);out.append(f);p=0
  for n in (90,180,300):p+=int(evaluate(g.iloc[:n],[r for r in rows if r['time']<=g.t.iloc[n-1]]).equals(f[f.time<=g.t.iloc[n-1]].reset_index(drop=True)))
  gm=g.copy();gm[['open','high','low','close']]=-g[['open','low','high','close']].to_numpy();mr=[]
  for r in rows:
   z=dict(r);z['side']='BUY' if r['side']=='SELL' else 'SELL';z['pullback_extreme']=-r['pullback_extreme'];z['breakout']=-r['breakout']
   for st in ('range_','price_range_'):z[st+'low']=-r[st+'high'];z[st+'high']=-r[st+'low']
   mr.append(z)
  m=evaluate(gm,mr);m.side=m.side.map({'BUY':'SELL','SELL':'BUY'});checks.append(dict(date=day,prefix=p,mirror=m.sort_values(KEY).reset_index(drop=True).equals(f)))
  if len(checks)%21==0:print('checks',len(checks),flush=True)
 d=a.merge(pd.concat(out),on=KEY,validate='one_to_one');is_tar=pd.Series([tuple(x) in tar for x in d[KEY].values],index=d.index);base=d.model_progressive_anchor_close;assert base.sum()==514 and is_tar.sum()==137
 models=masks(d);overall=[];changes=[];monthly=[];daily=[]
 for name,m in models.items():
  ad=d[m&~base];rm=d[base&~m];overall.append(dict(model=name,**anc.metrics(d[m]),added=len(ad),addedweak=int((ad.mfe<20).sum()),removed=len(rm),lost70=int((rm.mfe>=70).sum()),target=int((m&is_tar).sum()),frozen=int((m&d.frozen).sum()),frozen_removed=int((~m&base&d.frozen).sum())))
  for tag,z in [('ADD',ad),('REMOVE',rm)]:
   z=z[KEY+['entry','sl','risk','mfe','mae','one_minute_late_mfe','decision','price_range_decision','frozen','failed_type','parent_type']].copy();z['model']=name;z['change']=tag;z['target']=is_tar.loc[z.index];changes.append(z)
  for mo,g in d.groupby('month'):monthly.append(dict(model=name,month=mo,**anc.metrics(g[m.loc[g.index]])))
  for day,g in d.groupby('date'):daily.append(dict(model=name,date=day,**anc.metrics(g[m.loc[g.index]])))
  d['next_'+name]=m
 cols=KEY+['entry','sl','risk','mfe','mae','one_minute_late_mfe','decision','price_range_decision','frozen','failed_type','parent_type','exact_clear','exact_strict','failed_freeze','parent_freeze']+[x for x in out[0] if x not in KEY]+[x for x in d if x.startswith('next_')]
 for name,obj in [('overall',pd.DataFrame(overall)),('changes',pd.concat(changes)),('monthly',pd.DataFrame(monthly)),('daily',pd.DataFrame(daily)),('checks',pd.DataFrame(checks)),('target137',d.loc[is_tar,cols]),('audit',d[cols])]:obj.to_csv(ROOT/(name+'.csv'),index=False)
 print(pd.DataFrame(overall).to_string(index=False));print(pd.DataFrame(checks).sum(numeric_only=True).to_dict())
if __name__=='__main__':main()
