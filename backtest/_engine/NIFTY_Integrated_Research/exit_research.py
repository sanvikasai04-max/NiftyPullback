"""Causal MSS/CISD exit replay on freshly generated signals, not frozen trades."""
import argparse,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
import run_integrated as eng
import quality_grid as q
P,W,E=eng.P,eng.W,eng.E
Base=eng.Position
class StructurePosition(Base):
 def __init__(self,r,k,mode):
  super().__init__(r,k,mode);self.ms_level=None;self.ms_id=-1;self.origin=None;self.origin_i=-1;self.drive=None
 def close_bar(self,o,h,l,c,i):
  old_peak=self.peak
  super().close_bar(o,h,l,c,i)
  if self.pending or i<=self.k or not self.mode.startswith('research_'):return
  s=self.s;k=self.k;z=s*c;oo=s*o;ext=s*(h if s==1 else l);adv=s*(l if s==1 else h)
  A=max(1e-9,float(np.mean((h-l)[max(0,i-10):i])))
  if z[i]>oo[i]+E:
   if z[i-1]<=oo[i-1]+E or self.drive is None:self.drive=(i,oo[i])
   if ext[i]-s*self.entry>old_peak+E:self.origin_i,self.origin=self.drive
  else:self.drive=None
  p=self.hi[5] if s==1 else self.lo[5];qq=self.lo[5] if s==1 else self.hi[5]
  for j in reversed(p):
   if j<=self.ms_id:break
   eligible=[a for a in qq if j<a<i]
   if eligible and z[i]>ext[j]+E:
    a=eligible[-1]
    if ext[j]-adv[a]>=A:
     self.ms_level=max(self.ms_level if self.ms_level is not None else -np.inf,adv[a]);self.ms_id=j
    break
  _,kind,minpeak,give,disp=self.mode.split('_');minpeak=float(minpeak);give=float(give);disp=float(disp)
  gain=z[i]-s*self.entry
  if self.peak<minpeak or self.peak-gain<give*self.peak or oo[i]-z[i]<disp*A or (oo[i]-z[i])/max(h[i]-l[i],E)<.6:return
  mss=self.ms_level is not None and z[i]<self.ms_level-.15*A and z[i-1]>=self.ms_level-.15*A
  cisd=self.origin is not None and i>self.origin_i and z[i]<self.origin-.15*A and z[i-1]>=self.origin-.15*A and i>=k+3 and z[i]<min(adv[i-3:i])
  if kind in ('M','B') and mss:self.pending='CONFIRMED_MSS_EXIT'
  elif kind in ('C','B') and cisd:self.pending='CISD_DISPLACEMENT_EXIT'
CONFIGS=[('quality','mss_only','standard'),('all','mss_only','standard')]+[(l,'mss_only',f'research_{kind}_{peak}_{give}_{disp}') for l in ('quality','all') for kind,peak,give,disp in [('M',40,.35,.8),('C',40,.35,.8),('B',40,.35,.8),('B',60,.5,1),('B',100,.5,1),('C',30,.5,1),('M',30,.5,1)]]
def worker(pair):
 day,g,rows=pair;o,h,l,c=g[['open','high','low','close']].to_numpy(float).T;t=g.t.tolist();data=(o,h,l,c,t,dict(zip(t,range(len(t)))))
 eng.Position=StructurePosition;out={}
 for cfg in CONFIGS:
  rr=[dict(r,qualified=q.mask(r,data,cfg)) for r in rows];mode='unlimited_ict' if cfg[2]=='standard' else cfg[2];tr,au=eng.replay(data,rr,mode);out['_'.join(cfg)]=tr
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--date');p.add_argument('--out',type=Path,default=P/'exit_grid');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 fresh=pd.read_csv(P/'full/fresh_candidates.csv').fillna('');coverage=pd.read_csv(P/'full/coverage.csv');groups={d:g.to_dict('records') for d,g in fresh.groupby('date')};pairs=[]
 for yr,src in [(2023,W/'NIFTY_V14_2023/regular.csv'),(2026,P.parent/'NIFTY_1m_ANALYSIS (1)(1).csv')]:
  raw=pd.read_csv(src,usecols=['datetime','open','high','low','close']);raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];raw=raw[raw.t.between('09:15','15:29') & raw.date.isin(coverage.date)]
  for day,g in raw.groupby('date'):
   if not a.date or day==a.date:pairs.append((day,g.sort_values('t'),groups.get(day,[])))
 alltr={'_'.join(x):[] for x in CONFIGS}
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for i,rr in enumerate(pool.map(worker,pairs,chunksize=3),1):
   for mode,ts in rr.items():alltr[mode].extend(ts)
   if i%50==0:print('exit replay',i,flush=True)
 old=pd.read_csv(P.parent/'NIFTY_Major_OSRE/final_trade_comparison.csv');win=old[old.net_old>0][['date','signal_time','side','net_old']];summary=[]
 for mode,ts in alltr.items():
  d=pd.DataFrame(ts);d.to_csv(a.out/(mode+'_trades.csv'),index=False);m=win.merge(d[['date','signal_time','side','net']],how='left');dec=d[d.date.eq('2026-12-09')];net=d.groupby(d.date.str[:4]).net.sum();summary.append(dict(mode=mode,entries=len(d),wins=sum(d.net>0),losses=sum(d.net<0),net=d.net.sum(),net2023=net.get('2023',0),net2026=net.get('2026',0),missing_winners=m.net.isna().sum(),reduced_winners=sum(m.net<m.net_old-1e-6),switches=sum(d.reason.str.startswith('OSRE')),old_mss=sum(d.reason.eq('MAJOR_MSS')),new_mss=sum(d.reason.eq('CONFIRMED_MSS_EXIT')),cisd=sum(d.reason.eq('CISD_DISPLACEMENT_EXIT')),late=sum(d.pullback>3),ict=sum(d.setup.str.startswith('SWEEP_')),dec9=dec.net.sum(),both_dec9=set(zip(dec.signal_time,dec.side))>={('10:17','PE'),('14:01','CE')}))
 df=pd.DataFrame(summary).sort_values('net',ascending=False);df.to_csv(a.out/'summary.csv',index=False);print(df.to_string(index=False),flush=True)
if __name__=='__main__':main()
