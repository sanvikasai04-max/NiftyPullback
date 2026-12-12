from pathlib import Path
import inspect,numpy as np,pandas as pd
import strategy_reconstructed as old
R=Path(__file__).resolve().parent; D=R.parent; KEY=['date','signal_time','side']
def load():
 g={};cs=[];raws=[]
 for file,core in [('NIFTY_V14_2023/regular.csv','NIFTY_V14_2023/core_signals.csv'),('NIFTY_1m_ANALYSIS (1).csv','NIFTY_V14_Mar_Dec_2026/core_signals.csv')]:
  x=pd.read_csv(D/file,usecols=['datetime','open','high','low','close']);raws.append(x);x['date']=x.datetime.str[:10];x['t']=x.datetime.str[11:16];x=x[x.t.between('09:15','15:29')];expected=pd.date_range('2000-01-01 09:15',periods=375,freq='min').strftime('%H:%M').tolist()
  for day,z in x.groupby('date'):
   z=z.sort_values('t');t=z.t.tolist()
   if t==expected:g[day]=(*z[['open','high','low','close']].to_numpy(float).T,t,{v:i for i,v in enumerate(t)})
  cs.append(pd.read_csv(D/core))
 return g,pd.concat(cs,ignore_index=True),pd.concat(raws,ignore_index=True)
def stats(z):return dict(entries=len(z),wins=int((z.net>0).sum()),losses=int((z.net<0).sum()),net=round(z.net.sum(),2))
def compare(a,b):
 q=a.merge(b,on=KEY,how='outer',suffixes=('_old','_new'),indicator=True);both=q._merge=='both';win=q.net_old>0;exact=both&(q.entry_time_old==q.entry_time_new)&(q.exit_time_old==q.exit_time_new)&np.isclose(q.net_old,q.net_new,atol=.0001,rtol=0)&(q.reason_old==q.reason_new)
 return dict(matched=int(both.sum()),exact=int(exact.sum()),missing_winners=int((win&~both).sum()),winner_to_nonwin=int((win&both&(q.net_new<=0)).sum()),winners_pnl_reduced=int((win&both&(q.net_new<q.net_old-1e-5)).sum()),extra=int((q._merge=='right_only').sum()))
# Parameterize existing reconstruction: not an original-source recovery.
src=inspect.getsource(old.manage).replace('def manage(o,h,l,c,t,start,s,sl,version):','def candidate(o,h,l,c,t,start,s,sl,version,kwidth=5,min_peak=0,min_depth=0,mss=True):').replace('k=i-5','k=i-kwidth').replace('start+5','start+kwidth').replace('k-5:k+6','k-kwidth:k+kwidth+1').replace('k-5:k','k-kwidth:k').replace('if major_ext is not None and','if mss and major_ext is not None and').replace('if eligible:\n','if eligible and peak>=min_peak and (min_depth<=0 or s*(ext[major_ext]-adverse[eligible[-1]])>=min_depth*risk):\n').replace('if s*(c[i]-protected)<0:','if mss and s*(c[i]-protected)<0:')
exec(src,old.__dict__);candidate=old.candidate
fsrc=inspect.getsource(old.filters).replace('def filters(o,h,l,c,i,s,p,risk):','def reference_filters(o,h,l,c,i,s,p,risk,j):').replace('j=i-1;body=','body=')
exec(fsrc,old.__dict__);reference_filters=old.reference_filters

def filter_audit(groups,core,stages):
 c=core.set_index(['date','time','side']);out=[]
 for r in stages[0].itertuples():
  o,h,l,cl,t,ix=groups[r.date];s=1 if r.side=='BUY' else -1;i=ix[r.signal_time];q=c.loc[(r.date,r.signal_time,r.side)];j=ix[q.reference];risk=s*(r.entry-r.sl);a=old.filters(o,h,l,cl,i,s,r.pullback,risk);b=reference_filters(o,h,l,cl,i,s,r.pullback,risk,j);out.append(dict(date=r.date,signal_time=r.signal_time,side=r.side,reference=q.reference,immediate=t[i-1],old_rules=';'.join(a),new_rules=';'.join(b),net=r.net))
 f=pd.DataFrame(out);f.to_csv(R/'reference_candle_audit.csv',index=False);print('Reference differs',int((f.reference!=f.immediate).sum()),'of',len(f),flush=True);res=[]
 for n,(lo,hi) in enumerate([(1,4),(5,11),(12,16),(17,23)]):
  a,b=stages[n:n+2];q=a[KEY+['net']].merge(b[KEY],on=KEY,how='left',indicator=True).merge(f,on=KEY,suffixes=('','_f'));e=q._merge=='left_only';q['expected_removed']=e
  for col in ['old_rules','new_rules']:
   mask=q[col].map(lambda x:any(f'R{k}' in x.split(';') for k in range(lo,hi+1)));q[col+'_removed']=mask;res.append(dict(stage=f'V{n+6}',feature_mode=col,expected_removed=int(e.sum()),expected_winners_removed=int((e&(q.net>0)).sum()),expected_saved=round(-q.loc[e,'net'].sum(),2),candidate_removed=int(mask.sum()),correct_removed=int((mask&e).sum()),false_removed=int((mask&~e).sum()),missed_removed=int((~mask&e).sum()),candidate_winners_removed=int((mask&(q.net>0)).sum())))
  q.to_csv(R/f'V{n+6}_filter_audit.csv',index=False)
 pd.DataFrame(res).to_csv(R/'filter_stage_summary.csv',index=False);print(pd.DataFrame(res).to_string(index=False),flush=True)
def fixed_grid(groups,orig):
 orig=orig.copy();orig.side=orig.side.map({'BUY':'CE','SELL':'PE'});res=[];rows=[]
 for k in [3,5,8,12,20]:
  for peak in [0,40,70,100]:
   for depth in [0,1,2]:
    z=[]
    for r in orig.itertuples():
     o,h,l,c,t,ix=groups[r.date];s=1 if r.side=='CE' else -1;i=ix[r.entry_time];end,price,why,_,_=candidate(o,h,l,c,t,i,s,r.sl,'V5',k,peak,depth,True);z.append(dict(date=r.date,signal_time=r.signal_time,side=r.side,entry_time=r.entry_time,exit_time=t[end],reason=why,net=round(s*(price-o[i])-2,6)))
    z=pd.DataFrame(z);res.append(dict(k=k,min_peak=peak,min_pull_R=depth,mss=int((z.reason=='MAJOR_MSS').sum()),**stats(z),**compare(orig,z)));rows.append(z)
 df=pd.DataFrame(res);df.to_csv(R/'major_mss_grid.csv',index=False);best=df.sort_values(['exact','winner_to_nonwin','winners_pnl_reduced'],ascending=[False,True,True]).index[0];rows[best].to_csv(R/'major_mss_best_fixed.csv',index=False);print('Best calibrated MSS',df.loc[best].to_dict(),flush=True);return (int(df.loc[best,'k']),float(df.loc[best,'min_peak']),float(df.loc[best,'min_pull_R']),True)
def features(g,i,s,j,risk,p):
 o,h,l,c,t,ix=g;body=abs(c[i]-o[i]);rng=max(h[i]-l[i],1e-8);a=max(0,i-10);avg=max(np.mean(h[a:i]-l[a:i]),1e-8);rb=abs(c[j]-o[j]);rr=max(h[j]-l[j],1e-8);room=max(h[a:i])-c[i] if s==1 else c[i]-min(l[a:i]);dist=s*(c[i]-(h[j] if s==1 else l[j]));wick=h[i]-max(o[i],c[i]) if s==1 else min(o[i],c[i])-l[i];ow=min(o[i],c[i])-l[i] if s==1 else h[i]-max(o[i],c[i]);overlap=max(0,min(h[i],h[j])-max(l[i],l[j]))/rng;opp=int(np.sum(s*np.diff(c[max(0,i-5):i+1])<0));net3=s*(c[i]-c[max(0,i-3)]);return dict(body=body,risk=risk,body_ratio=body/rng,bodyatr=body/avg,ref_strength=rb/rr,roomatr=room/avg,breakatr=dist/avg,wick_ratio=wick/rng,oppwick=ow/rng,overlap=overlap,opposite=opp,net3atr=net3/avg,atr=avg,riskatr=risk/avg,dir5=s*(c[i]-c[max(0,i-5)])/avg,dir10=s*(c[i]-c[max(0,i-10)])/avg,pullback=p)
def sequential(groups,core,params=(5,0,0,True),ref=False,extra=None,version='V14'):
 out=[];audit=[]
 for day,gg in core.groupby('date'):
  if day not in groups:continue
  o,h,l,c,t,ix=groups[day];last=-1;locked=False;prev=None;count=0
  for r in gg.sort_values(['time','side']).itertuples():
   count=count+1 if prev==r.side else 1;prev=r.side;s=1 if r.side=='BUY' else -1;i=ix[r.time];start=i+1;sl=float(r.sl);risk=s*(o[start]-sl) if start<len(o) else -1;reason=''
   if count>3:reason='PULLBACK_LIMIT'
   elif start>=len(t) or t[start]>=('15:00' if version=='V14' else '15:10'):reason='CUTOFF'
   elif start<=last:reason='ACTIVE_POSITION'
   elif locked:reason='DAILY_LOCK'
   elif risk<=0:reason='INVALID_RISK'
   elif version=='V14':
    reason=';'.join(reference_filters(o,h,l,c,i,s,count,risk,ix[r.reference]) if ref else old.filters(o,h,l,c,i,s,count,risk))
    if not reason and extra and extra(features(groups[day],i,s,ix[r.reference],risk,count)):reason='RESEARCH_FILTER'
   audit.append(dict(date=day,signal_time=r.time,side=r.side,status=reason or 'ACCEPTED'))
   if reason:continue
   end,price,why,mfe,mae=candidate(o,h,l,c,t,start,s,sl,version,*params);net=round(s*(price-o[start])-2,6);last=end;locked=version=='V14' and net>=150
   out.append(dict(date=day,signal_time=r.time,entry_time=t[start],side='CE' if s==1 else 'PE',pullback=count,entry=o[start],sl=sl,exit_time=t[end],exit_price=price,reason=why,net=net,mfe=round(mfe,2),mae=round(mae,2)))
 return pd.DataFrame(out),pd.DataFrame(audit)
def main():
 groups,core,raw=load();print('sessions',len(groups),'core',len(core),flush=True)
 stages=[pd.read_csv(D/(x+'.csv')).query('version=="V5"').copy() for x in ['NIFTY_V5_major_structure_test','V5_loss_only_candidate_trades','V6_deep_candidate_trades','V8_trades','V9_trades']];filter_audit(groups,core,stages);best=fixed_grid(groups,stages[0]);
 orig=pd.read_csv(D/'V14_conservative_fixed_entry_report.csv').rename(columns={'net':'v9_net','v14_net':'net','v14_exit':'exit_time','v14_reason':'reason'}).merge(pd.read_csv(D/'V13_combined_replay.csv')[KEY+['entry_time']],on=['date','entry_time','side']);orig.to_csv(R/'original_V14_immutable_reference.csv',index=False)
 base=pd.concat([pd.read_csv(D/'NIFTY_V14_2023/trades.csv'),pd.read_csv(D/'NIFTY_V14_Mar_Dec_2026/trades.csv')]);variants={'baseline':base};hcore=core[core.date.between('2026-09-01','2026-12-08')];v3,_=sequential(groups,hcore,version='V3');v3orig=pd.read_csv(D/'NIFTY_V5_major_structure_test.csv').query('version=="V3"').copy();v3orig.side=v3orig.side.map({'BUY':'CE','SELL':'PE'});print('V3',stats(v3),compare(v3orig,v3),flush=True);v3.to_csv(R/'V3_sequential_trades.csv',index=False)
 for name,params,ref in [('MSS_off',(5,0,0,False),False),('MSS_calibrated',best,False),('MSS_calibrated_ref',best,True)]:
  z,a=sequential(groups,core,params,ref);z.to_csv(R/(name+'_trades.csv'),index=False);a.to_csv(R/(name+'_decisions.csv'),index=False);variants[name]=z;print(name,stats(z),flush=True)
 rows=[];mon=[]
 for name,z in variants.items():
  for month,g in z.groupby(z.date.str[:7]):mon.append(dict(variant=name,month=month,**stats(g)))
  h=z[z.date.between('2026-09-01','2026-12-08')];rows.append(dict(variant=name,scope='historical_2026_sep_dec',**stats(h),**compare(orig,h)))
  for y,g in z.groupby(z.date.str[:4]):rows.append(dict(variant=name,scope=y,**stats(g),**compare(base[base.date.str[:4]==y],g)))
 pd.DataFrame(rows).to_csv(R/'sequential_summary.csv',index=False);pd.DataFrame(mon).to_csv(R/'monthly_candidates.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
if __name__=='__main__':main()
