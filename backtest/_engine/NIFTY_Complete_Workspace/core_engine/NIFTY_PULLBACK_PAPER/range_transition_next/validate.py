"""Freeze prior research rules, reproduce full 84-session pipeline, then run July once.
July is not used for parameter selection. Full pipeline uses raw OHLC only.
"""
from pathlib import Path
import sys,importlib.util,pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent; HOME=ROOT.parent
sys.path.insert(0,str(HOME/'structural_significance'))
import holdout as hold
# holdout imported protected_swing/research under generic module name; avoid collision.
sys.modules.pop('research',None)
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('range_transition_layer',ROOT/'research.py');rt=module_from_spec(spec);spec.loader.exec_module(rt)
KEY=rt.KEY; S=rt.S

def frame(g,day):
 g=g.sort_values('t').reset_index(drop=True);bars=[hold.own.Bar(x.t,x.open,x.high,x.low,x.close) for x in g.itertuples()]
 d,_=hold.frames(bars,day)
 if d.empty:return d
 for stem in ('range_','price_range_'):
  for col in ('low','high'):d[stem+col]=pd.to_numeric(d[stem+col],errors='coerce')
 a=rt.anc.evaluate(g,d.to_dict('records'));d=d.merge(a,on=KEY,validate='one_to_one')
 d['model_baseline_506']=d.trial_hierarchy
 ancestry=d.trial_hierarchy|(pd.concat([d[f'a_fresh{k}']&d[f'a_own{k}']&d[f'a_no_opp{k}'] for k in S],axis=1).sum(axis=1)>=2)
 d['model_ancestry_509']=ancestry
 f=rt.fc.evaluate(g,d.to_dict('records'));d=d.drop(columns=[x for x in f if x in d and x not in KEY]).merge(f,on=KEY,validate='one_to_one')
 p=[d[f'owned{k}']&d[f'opp_ok{k}']&d[f'advanced{k}']&d[f'progressive_pull{k}']&d[f'progressive_impulse{k}']&d[f'anchor_close{k}'] for k in S]
 d['model_progressive_anchor_close']=ancestry|(pd.concat(p,axis=1).any(axis=1)&d.exact_strict)
 a=rt.evaluate(g,d.to_dict('records'));d=d.merge(a,on=KEY,validate='one_to_one')
 for name,m in rt.masks(d).items():d['next_'+name]=m
 return d.sort_values(KEY).reset_index(drop=True)

def signature(d,mirror=False):
 if d.empty:return []
 cols=['time','side','model_baseline_506','model_ancestry_509','model_progressive_anchor_close']+[x for x in d if x.startswith('next_') and not x.startswith('next_open_')]
 v=d[cols].copy()
 if mirror:v.side=v.side.map({'BUY':'SELL','SELL':'BUY'})
 return list(v.sort_values(['time','side']).itertuples(index=False,name=None))

def main():
 raw=pd.read_csv(HOME/'sequence_research/raw.csv');raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];raw=raw[raw.t.between('09:15','15:29')];old=pd.read_csv(HOME/'fresh_continuation/audit.csv',low_memory=False);oldnext=pd.read_csv(ROOT/'audit.csv');frozen=pd.read_csv(HOME/'oct_nov_completion/final_entries.csv');fields=['entry','sl','risk','mfe','mae','one_minute_late_mfe'];flags=['model_baseline_506','model_ancestry_509','model_progressive_anchor_close'];newflags=[x for x in oldnext if x.startswith('next_') and not x.startswith('next_open_')];expect=pd.date_range('2000-01-01 09:15','2000-01-01 15:29',freq='min').strftime('%H:%M').tolist();all_d=[];checks=[];july=[];jc=[];days=[]
 # Development pass first, then independent July. No selection after July is run.
 for scope in ['dev','july']:
  use=raw.date.isin(old.date) if scope=='dev' else raw.date.str.startswith('2026-07')
  for day,g in raw[use].groupby('date'):
   g=g.sort_values('t').reset_index(drop=True)
   if g.t.tolist()!=expect:print('excluded incomplete',day,len(g),flush=True);continue
   d=frame(g,day)
   if scope=='dev':
    prev=old[old.date==day];prev2=oldnext[oldnext.date==day];all_d.append(d)
    z=d.merge(prev[KEY+fields+flags],on=KEY,how='outer',suffixes=('_new','_old'),indicator=True);both=z._merge.eq('both');exact=both.copy();same=both.copy()
    for x in fields:exact&=np.isclose(z[x+'_new'],z[x+'_old'],atol=1e-7,rtol=0,equal_nan=True)
    for x in flags:same&=z[x+'_new'].eq(z[x+'_old'])
    n=d[KEY+newflags].merge(prev2[KEY+newflags],on=KEY,how='outer',suffixes=('_new','_old'),indicator=True);q=n._merge.eq('both')
    for x in newflags:q&=n[x+'_new'].eq(n[x+'_old'])
    checks.append(dict(date=day,candidates=len(z),keys_match=int(both.sum()),metrics_match=int(exact.sum()),prior_flags_match=int(same.sum()),new_flags_match=int(q.sum())))
    if len(checks)%21==0:print('dev',len(checks),checks[-1],flush=True)
   else:
    days.append(day);july.append(d);full=signature(d);pref=0
    for n in (90,180,300):pref+=int(signature(frame(g.iloc[:n],day))==[x for x in full if x[0]<=g.t.iloc[n-1]])
    gm=g.copy();gm[['open','high','low','close']]=-g[['open','low','high','close']].to_numpy();mirror=signature(frame(gm,day),True)==full
    jc.append(dict(date=day,candidates=len(d),prefix=pref,mirror=mirror));print('july',day,len(d),pref,mirror,flush=True)
  if scope=='dev':
   pd.DataFrame(checks).to_csv(ROOT/'full_replay_checks.csv',index=False);d=pd.concat(all_d,ignore_index=True);print('dev totals',pd.DataFrame(checks).sum(numeric_only=True).to_dict(),flush=True)
   for x in flags:print(x,int(d[x].sum()),flush=True)
   if not all(pd.DataFrame(checks)[x].sum()==len(d) for x in ['keys_match','metrics_match','prior_flags_match','new_flags_match']):raise RuntimeError('Development replay discrepancy; July not run')
   # Exact metrics parity, separate from timestamp-key match. Original benchmark is not used in decisions.
   q=d[d.model_progressive_anchor_close & d.date.isin(frozen.date)];p=frozen.merge(q[KEY+fields],on=KEY,how='outer',indicator=True,suffixes=('_frozen','_replay'));match=p._merge.eq('both');exact=match.copy()
   for x in fields:exact &= np.isclose(p[x+'_frozen'],p[x+'_replay'],atol=1e-7,rtol=0,equal_nan=True)
   p['exact_metrics']=exact;p.to_csv(ROOT/'frozen_parity.csv',index=False);print('frozen',p._merge.value_counts().to_dict(),'exact',int(exact.sum()),flush=True)
   d[d.model_progressive_anchor_close][KEY+fields+['one_minute_late_status','one_minute_late_risk','body','decision','price_range_decision']].to_csv(ROOT/'replayed_514_entries.csv',index=False)
 d=pd.concat(july,ignore_index=True);pd.DataFrame(jc).to_csv(ROOT/'july_checks.csv',index=False);print('July tests',pd.DataFrame(jc).sum(numeric_only=True).to_dict(),flush=True)
 daily=[];overall=[]
 for name in ['baseline_506','continuation_514']:
  m=d['next_'+name];q=d[m];overall.append(dict(model=name,sessions=len(days),**rt.anc.metrics(q),delay_eligible=int(q.one_minute_late_status.eq('ELIGIBLE').sum()),body_over25=int((q.body.abs()>25+rt.E).sum())))
  for day in days:
   g=raw[(raw.date==day)&(raw.t<='15:10')].sort_values('t');r=d[d.date==day];a=r[r['next_'+name]];eligible=r[(r.body.abs()<=25+rt.E)&r.body_ok&(r.risk<=25+rt.E)&(r.risk>rt.E)&(r.one_minute_late_mfe>=70)];hi=g.high.iloc[::-1].cummax().iloc[::-1].shift(-1);lo=g.low.iloc[::-1].cummin().iloc[::-1].shift(-1);daily.append(dict(model=name,date=day,day_range=round(g.high.max()-g.low.min(),2),raw_potential=round(max((hi-g.close).max(),(g.close-lo).max()),2),candidates=len(r),eligible_candidates=len(eligible),**rt.anc.metrics(a),best_mfe=a.mfe.max() if len(a) else 0,best_late_mfe=a.one_minute_late_mfe.max() if len(a) else 0))
  q[KEY+fields+['one_minute_late_status','one_minute_late_risk','body','decision','price_range_decision']].to_csv(ROOT/f'july_{name}_entries.csv',index=False)
 pd.DataFrame(overall).to_csv(ROOT/'july_overall.csv',index=False);pd.DataFrame(daily).to_csv(ROOT/'july_daily.csv',index=False)
 d[KEY+fields+['body','body_ok','one_minute_late_status','one_minute_late_risk','decision','price_range_decision','model_baseline_506','model_ancestry_509','model_progressive_anchor_close']].to_csv(ROOT/'july_audit.csv',index=False)
 print(pd.DataFrame(overall).to_string(index=False),flush=True);print(pd.DataFrame(daily).query('model=="continuation_514"').to_string(index=False),flush=True)
if __name__=='__main__':main()
