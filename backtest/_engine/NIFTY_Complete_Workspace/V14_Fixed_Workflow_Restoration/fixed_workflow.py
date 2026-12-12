"""Stagewise fixed-entry candidate, not exact original V5–V9 recovery.
Preserve V5 schedule through filtering/exit overlays; no new entries after filters or overlays.
No archived trade keys or future outcomes are used for candidate generation.
"""
from restore_overlays import *
import inspect
import research as prior
EPS=1e-7
# Use the earlier closest MSS candidate (not certified); no new loss-reduction rules.
MSS_PARAMS=(3,40,2,True)

def zones(o,h,l,c,i,s,j):
 fvg=ob=None
 for k in range(max(2,i-20),i-1):
  lo,hi=(h[k-2],l[k]) if s==1 else (h[k],l[k-2]);
  if hi-lo<.1-EPS:continue
  if (min(c[k+1:i+1])<lo-EPS if s==1 else max(c[k+1:i+1])>hi+EPS):continue
  if any(l[z]<=hi+EPS and h[z]>=lo-EPS for z in range(max(k+1,j),i+1)):fvg=(lo,hi)
 for a in range(max(0,i-31),i-3):
  if s*(c[a]-o[a])>=0:continue
  lo,hi=l[a],h[a]
  if (min(c[a+1:i+1])<lo-EPS if s==1 else max(c[a+1:i+1])>hi+EPS):continue
  gap=any(k>=2 and (l[k]>h[k-2]+EPS if s==1 else h[k]<l[k-2]-EPS) for k in range(a+1,min(i-1,a+4)))
  br=any(s*(c[k]-(h[a] if s==1 else l[a]))>EPS for k in range(a+1,min(i-1,a+4)))
  if gap and br and min(l[j:i+1])<=hi and max(h[j:i+1])>=lo:ob=(lo,hi)
 return fvg,ob

# Preserve documented R1–23 predicates, replace zone calculation with audited candidates.
source=inspect.getsource(prior.reference_filters) if False else inspect.getsource(prior.old.filters)
source=source.replace('def filters(o,h,l,c,i,s,p,risk):','def restored_filters(o,h,l,c,i,s,p,risk,j):').replace('j=i-1;body=','body=')
start=source.index('    zone=False');end=source.index('    parent=',start)
source=source[:start]+'    fvg,ob=zones(o,h,l,c,i,s,j);zone=bool(fvg or ob)\n'+source[end:]
exec(source,globals())

def generate_v5(core):
 trades=[]
 for day,gg in core.groupby('date'):
  if day not in groups:continue
  o,h,l,c,t,ix=groups[day];last=-1;prev=None;count=0
  for r in gg.sort_values(['time','side']).itertuples():
   count=count+1 if prev==r.side else 1;prev=r.side;s=1 if r.side=='BUY' else -1;i=ix[r.time];a=i+1;sl=float(r.sl)
   if count>3 or a>=len(t) or t[a]>='15:10' or a<=last or s*(o[a]-sl)<=0:continue
   b,price,reason,mfe,mae=prior.candidate(o,h,l,c,t,a,s,sl,'V5',*MSS_PARAMS);last=b
   j=ix[r.reference];rs=restored_filters(o,h,l,c,i,s,count,s*(o[a]-sl),j)
   trades.append(dict(date=day,signal_time=r.time,entry_time=t[a],side='CE' if s==1 else 'PE',pullback=count,entry=o[a],sl=sl,exit_time=t[b],exit_price=price,reason=reason,net=round(s*(price-o[a])-2,6),reference=r.reference,rules=';'.join(rs)))
 return pd.DataFrame(trades)

def filtered(x,limit):return x[~x.rules.fillna('').map(lambda r:any(int(k[1:])<=limit for k in r.split(';') if k))].copy().reset_index(drop=True)

def overlays(v9):
 v10=apply(v9,'BMP');v11=apply(v9,'BMP',v11=True);v12=apply(v11,'FSE',trigger=180,momentum=0)
 v13=earlier(apply(v11,'FSE',k=5,trigger=30,momentum=15),apply(v11,'ASG',lookback=3,mult=0));v14=apply(v13,'RR')
 return {'V10':v10,'V11':v11,'V12':v12,'V13':v13,'V14':v14}

def main():
 # Cached core signals generated earlier by the exact original core engine on identical OHLC.
 core=pd.read_csv(D/'V14_Exact_Filename_Mar_Dec/core_signals.csv');core=core[core.date.between('2026-03-01','2026-12-08')]
 # Archived reference baseline: test all exit overlays end-to-end, not seeded with V13 exits.
 ar=pd.read_csv(D/'V13_combined_replay.csv');a=overlays(ar);res=[]
 cols={'V10':('candidate_exit','candidate_net','candidate_reason'),'V11':('final_exit','final_net','final_reason'),'V13':('combined_exit','combined_net','combined_reason')}
 for stage,cs in cols.items():res.append(compare(a[stage],fixture(ar,cs),'chain_'+stage))
 ref12=pd.read_csv(D/'V12_safe_fixed_replay.csv');res.append(compare(a['V12'],fixture(ref12,['v12_exit','v12_net','v12_reason']),'chain_V12'))
 ref14=pd.read_csv(D/'V14_conservative_fixed_entry_report.csv');res.append(compare(a['V14'],fixture(ref14,['v14_exit','v14_net','v14_reason']),'chain_V14'))
 a['V14'].to_csv(OUT/'archived_V9_to_V14_replay.csv',index=False);pd.DataFrame(res).to_csv(OUT/'chain_parity.csv',index=False);print('CHAIN\n',pd.DataFrame(res).to_string(index=False),flush=True)
 # Entry filter audit on archived V5; labels used only to compare outputs, never decide them.
 v5=pd.read_csv(D/'V5_FVG_OB_pullback_audit.csv');r=[]
 for q in v5.itertuples():
  o,h,l,c,t,ix=groups[q.date];i=ix[q.signal_time];j=ix[q.reference];s=1 if q.side=='BUY' else -1;f,ob=zones(o,h,l,c,i,s,j);rs=restored_filters(o,h,l,c,i,s,q.pullback,abs(q.entry-q.sl),j);r.append(dict(date=q.date,signal_time=q.signal_time,side=q.side,rules=';'.join(rs),fvg=bool(f),ob=bool(ob),fvg_expected=q.fvg,ob_expected=q.ob,fvg_zone=str(f),ob_zone=str(ob)))
 audit=pd.DataFrame(r);audit.to_csv(OUT/'entry_feature_audit.csv',index=False);print('zone flags',int((audit.fvg==audit.fvg_expected).sum()),int((audit.ob==audit.ob_expected).sum()),flush=True)
 key=['date','signal_time','side'];compare_rows=[]
 for stage,limit,file in [('V6',4,'V5_loss_only_candidate_trades.csv'),('V7',11,'V6_deep_candidate_trades.csv'),('V8',16,'V8_trades.csv'),('V9',23,'V9_trades.csv')]:
  ref=pd.read_csv(D/file);m=audit.merge(ref[key],on=key,how='left',indicator=True);m['expected_keep']=m._merge=='both';m['candidate_keep']=~m.rules.map(lambda r:any(int(k[1:])<=limit for k in r.split(';') if k));m['match']=m.expected_keep==m.candidate_keep;m.to_csv(OUT/f'entry_{stage}_audit.csv',index=False);compare_rows.append(dict(stage=stage,archived_keep=len(ref),candidate_keep=int(m.candidate_keep.sum()),exact_mask=int(m.match.sum()),missed_removals=int((~m.expected_keep&m.candidate_keep).sum()),false_removals=int((m.expected_keep&~m.candidate_keep).sum())))
 pd.DataFrame(compare_rows).to_csv(OUT/'entry_filter_parity.csv',index=False);print(pd.DataFrame(compare_rows).to_string(index=False),flush=True)
 # Generate full fresh candidate schedule, freeze it after filtering.
 base=generate_v5(core);v6=filtered(base,4);v7=filtered(base,11);v8=filtered(base,16);v9=filtered(base,23);v9c=v9[v9.entry_time<'15:00'].reset_index(drop=True)
 stages={'V5':base,'V6':v6,'V7':v7,'V8':v8,'V9':v9,'V9C':v9c,**overlays(v9c)};monthly=[];check=[]
 for stage,z in stages.items():
  z.to_csv(OUT/f'fresh_{stage}_candidate.csv',index=False)
  for month,g in z.groupby(z.date.str[:7]):monthly.append(dict(stage=stage,month=month,**stats(g)))
  for name,g in [('Mar-Aug',z[z.date<'2026-09-01']),('Sep-Dec',z[z.date>='2026-09-01'])]:check.append(dict(stage=stage,period=name,**stats(g)))
 pd.DataFrame(monthly).to_csv(OUT/'monthly_candidate.csv',index=False);pd.DataFrame(check).to_csv(OUT/'stage_candidate_summary.csv',index=False);print('CANDIDATE STAGES\n',pd.DataFrame(check).to_string(index=False));print('V14 MONTHLY\n',pd.DataFrame(monthly).query('stage=="V14"').to_string(index=False));
 q=compare(stages['V14'][stages['V14'].date>='2026-09-01'],fixture(ref14,['v14_exit','v14_net','v14_reason']),'fresh_V14_historical');print(q)
if __name__=='__main__':main()
