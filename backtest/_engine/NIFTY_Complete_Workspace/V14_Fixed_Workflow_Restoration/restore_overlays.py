"""Fixed-entry research only; historical fixtures used for regression only."""
from pathlib import Path
import sys
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent.parent; OUT=Path(__file__).parent
sys.path.insert(0,str(D/'V14_Restoration_Audit'))
from v14_exits import rapid_signal
groups={} # Populated from current OHLC session by run_integrated.candidates.

KEY=['date','entry_time','side']
def arrays(r):
 o,h,l,c,t,ix=groups[r.date];i,j=ix[r.entry_time],ix[r.exit_time];return o[i:j+1],h[i:j+1],l[i:j+1],c[i:j+1],t[i:j+1],1 if r.side in ('CE','BUY') else -1

def overlay(r,kind,**kw):
 o,h,l,c,t,s=arrays(r);entry=r.entry;idx=len(t)-1;net=r.net;reason=r.reason;peak=0.;risk=abs(entry-r.sl);stop=None;sr=None;hp=[];lp=[];k=kw.get('k',5);eps=1e-7
 for i in range(len(t)-1):
  if kind=='BMP' and stop is not None and s*((l[i] if s==1 else h[i])-stop)<=eps:
   idx=i;net=s*((min(stop,o[i]) if s==1 else max(stop,o[i]))-entry)-2;reason=sr;break
  peak=max(peak,s*((h[i] if s==1 else l[i])-entry));gain=s*(c[i]-entry)
  if kind=='BMP':
   if peak>=180-eps:
    fraction=.7 if kw.get('v11',False) and risk>=20-eps else .3
    stop=entry+s*fraction*peak;sr='ADDITIONAL_PEAK_PROTECTION' if fraction==.7 else 'BIG_MOVE_PROTECTION'
  elif kind=='FSE':
   j=i-k
   if j>=k:
    if h[j]>=max(h[j-k:j+k+1]) and h[j]>max(h[j-k:j]):hp.append(j)
    if l[j]<=min(l[j-k:j+k+1]) and l[j]<min(l[j-k:j]):lp.append(j)
   ext=h if s==1 else l; adverse=l if s==1 else h;piv=hp if s==1 else lp;opp=lp if s==1 else hp
   if peak>=kw.get('trigger',30)-eps and peak-gain>=kw.get('giveback',.5)*peak-eps and len(piv)>=2 and i>0:
    a,b=piv[-2:];bt=[z for z in opp if a<z<b]
    if bt and s*(ext[b]-ext[a])<0 and s*(c[i]-adverse[bt[-1]])<0 and s*(c[i]-c[i-1])<=-kw.get('momentum',15)+eps:
     idx=i+1;net=s*(o[idx]-entry)-2;reason='FAILED_SWING_EXIT';break
  elif kind=='ASG':
   n=kw.get('lookback',3);mult=kw.get('mult',2)
   if i>=n and peak>=100-eps and gain<=.25*peak+eps:
    prev=np.r_[o[0],c[:i]];tr=np.maximum(h[:i+1]-l[:i+1],np.maximum(abs(h[:i+1]-prev),abs(l[:i+1]-prev)));atr=tr[-10:].mean();swing=c[i]<min(l[i-n:i]) if s==1 else c[i]>max(h[i-n:i]);adverse2=s*(c[i]-c[i-1])<0 and s*(c[i-1]-c[i-2])<0
    if swing and adverse2 and -s*(c[i]-c[i-2])>=mult*atr-eps:
     idx=i+1;net=s*(o[idx]-entry)-2;reason='ADAPTIVE_SWING_GIVEBACK';break
  elif kind=='RR':
   rr=rapid_signal(o,h,l,c,entry,s,risk,i)
   if rr:idx=i+1;net=s*(o[idx]-entry)-2;reason=rr;break
 if kind in ('FSE','ASG') and idx==len(t)-1: net,reason=r.net,r.reason
 return dict(exit_time=t[idx],net=round(net,6),reason=reason)
def apply(x,kind,**kw):
 z=x.copy();vals=pd.DataFrame([overlay(r,kind,**kw) for r in z.itertuples()],index=z.index);z[vals.columns]=vals;return z

def earlier(a,b):
 z=a.copy();m=b.exit_time<a.exit_time;z.loc[m,['exit_time','net','reason']]=b.loc[m,['exit_time','net','reason']];return z

def stats(z):return dict(entries=len(z),wins=int((z.net>0).sum()),losses=int((z.net<0).sum()),net=round(z.net.sum(),6))
def compare(z,exp,tag):
 q=exp[KEY+['exit_time','net','reason']].merge(z[KEY+['exit_time','net','reason']],on=KEY,how='outer',indicator=True,suffixes=('_expected','_candidate'));q['exact']=(q._merge=='both')&(q.exit_time_expected==q.exit_time_candidate)&(q.reason_expected==q.reason_candidate)&np.isclose(q.net_expected,q.net_candidate,atol=1e-5,rtol=0);q.to_csv(OUT/(tag+'_audit.csv'),index=False);return dict(stage=tag,expected=len(exp),expected_net=round(exp.net.sum(),6),exact=int(q.exact.sum()),**stats(z))
def fixture(x,cols):
 y=x.copy();y[['exit_time','net','reason']]=y[list(cols)].to_numpy();y['net']=y.net.astype(float);return y

def main():
 a=pd.read_csv(D/'V13_combined_replay.csv');v10=fixture(a,['candidate_exit','candidate_net','candidate_reason']);v11=fixture(a,['final_exit','final_net','final_reason']);v12=pd.read_csv(D/'V12_safe_fixed_replay.csv');v12=fixture(v12,['v12_exit','v12_net','v12_reason']);v13=fixture(a,['combined_exit','combined_net','combined_reason']);res=[]
 for name,z,e in [('V10_BMP',apply(a,'BMP'),v10),('V11_BMP',apply(a,'BMP',v11=True),v11),('V12_FSE_SAFE',apply(v11,'FSE',trigger=180,momentum=0),v12)]:res.append(compare(z,e,name))
 candidates=[]
 fs={(k,m):apply(v11,'FSE',k=k,trigger=30,momentum=m) for k in [3,5,7] for m in [0,10,15]};ags={(n,mult):apply(v11,'ASG',lookback=n,mult=mult) for n in [3,5,10] for mult in [0,1,2]}
 for (k,m),f in fs.items():
  for (n,mult),ag in ags.items():
   z=earlier(f,ag);exact=((z.exit_time==v13.exit_time)&(z.reason==v13.reason)&np.isclose(z.net,v13.net,atol=1e-5,rtol=0)).sum();candidates.append((int(exact),k,m,n,mult,z))
 best=max(candidates,key=lambda x:x[0]);pd.DataFrame([dict(exact=x[0],pivot=x[1],momentum=x[2],swing=x[3],atr_multiple=x[4],**stats(x[5])) for x in candidates]).to_csv(OUT/'V13_overlay_grid.csv',index=False);print('V13 best',best[:5]);res.append(compare(best[5],v13,'V13_combined_candidate'));print(pd.DataFrame(res).to_string(index=False));pd.DataFrame(res).to_csv(OUT/'overlay_parity.csv',index=False)
if __name__=='__main__':main()
