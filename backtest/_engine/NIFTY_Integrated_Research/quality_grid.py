"""Replay newly generated candle candidates; no archived trade list is used in execution.
Quality conditions only use completed bars and next-open execution risk.
"""
import argparse,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,numpy as np
from run_integrated import replay,P,W,E
# Finite predefined quality variants: vary late continuation/retest strength; no date or time gates.
CONFIGS=[(l,z,m) for l,z,m in itertools.product(('all','quality','strong'),('mss_only','quality','strong','none'),('standard',))]+[('quality','quality','mss'),('strong','strong','mss')]
def mask(r,data,cfg):
 l,z,m=cfg
 if not r['qualified']:return False
 if r['setup']=='CORE' and r['pullback']>3:
  if l=='quality' and not(r['body_A']>=1.0 and r['bodypct']>=.65 and r['daypos']<=.85 and r['risk_A']<=2.5):return False
  if l=='strong' and not(r['body_A']>=1.2 and r['bodypct']>=.75 and r['daypos']<=.8 and r['risk_A']<=2):return False
 if r['setup'].startswith('SWEEP_'):
  if z=='none':return False
  if z=='mss_only' and not r['setup'].startswith('SWEEP_MSS_'):return False
  if z in ('quality','strong'):
   o,h,lw,c,t,ix=data;i=ix[r['signal_time']];j=ix[r['reference']];s=1 if r['side']=='CE' else -1
   br=s*(c[i]-(h[j] if s==1 else lw[j]))/r['A']
   if z=='quality' and not(r['body_A']>=.8 and r['bodypct']>=.65 and r['daypos']<=.85 and r['risk_A']<=2 and br>0):return False
   if z=='strong' and not(r['body_A']>=1.2 and r['bodypct']>=.75 and r['daypos']<=.8 and r['risk_A']<=2 and br>=.1):return False
 return True
def worker(x):
 day,g,rows=x;o,h,l,c=g[['open','high','low','close']].to_numpy(float).T;t=g.t.tolist();data=(o,h,l,c,t,dict(zip(t,range(len(t)))))
 out={}
 for cfg in CONFIGS:
  rr=[dict(r,qualified=mask(r,data,cfg)) for r in rows];mode='unlimited_ict_mss' if cfg[2]=='mss' else 'unlimited_ict';tr,au=replay(data,rr,mode);out['_'.join(cfg)]=tr
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--out',type=Path,default=P/'quality');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 fresh=pd.read_csv(P/'full/fresh_candidates.csv').fillna('');coverage=pd.read_csv(P/'full/coverage.csv');groups={d:g.to_dict('records') for d,g in fresh.groupby('date')};pairs=[]
 for yr,src in [(2023,W/'NIFTY_V14_2023/regular.csv'),(2026,P.parent/'NIFTY_1m_ANALYSIS (1)(1).csv')]:
  raw=pd.read_csv(src,usecols=['datetime','open','high','low','close']);raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];raw=raw[raw.t.between('09:15','15:29') & raw.date.isin(coverage.date)]
  for day,g in raw.groupby('date'):pairs.append((day,g.sort_values('t'),groups.get(day,[])))
 alltr={ '_'.join(x):[] for x in CONFIGS}
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for i,rr in enumerate(pool.map(worker,pairs,chunksize=3),1):
   for mode,ts in rr.items():alltr[mode].extend(ts)
   if i%50==0:print('quality replay',i,flush=True)
 old=pd.read_csv(P.parent/'NIFTY_Major_OSRE/final_trade_comparison.csv');win=old[old.net_old>0][['date','signal_time','side','net_old']];summary=[]
 for mode,ts in alltr.items():
  d=pd.DataFrame(ts);d.to_csv(a.out/(mode+'_trades.csv'),index=False);m=win.merge(d[['date','signal_time','side','net']],how='left');dec=d[d.date.eq('2026-12-09')];net=d.groupby(d.date.str[:4]).net.sum();summary.append(dict(mode=mode,entries=len(d),wins=sum(d.net>0),losses=sum(d.net<0),net=d.net.sum(),net2023=net['2023'],net2026=net['2026'],missing_winners=m.net.isna().sum(),reduced_winners=sum(m.net<m.net_old-1e-6),switches=sum(d.reason.str.startswith('OSRE')),mss=sum(d.reason.eq('MAJOR_MSS')),late=sum(d.pullback>3),ict=sum(d.setup.str.startswith('SWEEP_')),dec9=dec.net.sum(),both_dec9=set(zip(dec.signal_time,dec.side))>={('10:17','PE'),('14:01','CE')}))
 df=pd.DataFrame(summary).sort_values('net',ascending=False);df.to_csv(a.out/'summary.csv',index=False);print(df.to_string(index=False),flush=True)
if __name__=='__main__':main()
