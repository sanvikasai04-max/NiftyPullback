import sys,json,argparse,os
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent; W=P.parent/'NIFTY_Complete_Workspace'
sys.path[:0]=[str(W/'core_engine/NIFTY_PULLBACK_PAPER'),str(W),str(P.parent/'Dec09_Early_Reversal')]
import signal_engine as se, sequence as seq
from patterns import structural_and_cisd, ict_retests
sys.path.insert(0,str(W/'V14_Fixed_Workflow_Stage2'));sys.modules.pop('research',None)
import filter_search as fs
from restore_overlays import groups
from v14_exits import rapid_signal
from V14_Stage2_Loss_Research import loss_guard as fg
from V14_July_Structure_Research import structure_guard as jg
R=json.loads((W/'V14_Fixed_Workflow_Stage2/selected_rules.json').read_text());JR=json.loads((W/'V14_July_Structure_Research/rules.json').read_text()); E=1e-7
MODES=('previous','unlimited','unlimited_reversal','unlimited_ict','unlimited_ict_tight','unlimited_ict_mss','unlimited_ict_mss_tight')
def candidates(day,g,enable_mss_delay=False):
 g=se.session(g);o,h,l,c=g[['open','high','low','close']].to_numpy(float).T;t=g.t.tolist();ix=dict(zip(t,range(len(t))));groups.clear();groups[day]=(o,h,l,c,t,ix);bars={day:((o,h,l,c),ix)}
 b=[seq.Bar(r.t,r.open,r.high,r.low,r.close) for r in g.itertuples()];d=se.checkpoint.frame(g,day);core=[] if d.empty else d[d.model_progressive_anchor_close][['time','side','entry','sl','reference']].to_dict('records');extra=structural_and_cisd(b,d.to_dict('records'),seq);ict=ict_retests(b,seq,enable_mss_delay=enable_mss_delay);rows=[];prev=None;n=0
 # General release of reversal pullback restrictions only when causal structural evidence is present.
 from run import calc
 seen={(r['time'],r['side']) for r in core+extra}
 release=[]
 for r in d.to_dict('records'):
  if (r['time'],r['side']) in seen:continue
  if not all(r.get(x,False) for x in ('body_ok','local_bos','local_progress','progressive')) or r.get('opposing_ladder',False):continue
  if r['decision'] not in ('STRUCTURE_PASS','STRUCTURE_BREAK_THIS_BAR','OPPOSITE_STRUCTURE_ACTIVE','OPENING_STRUCTURE_SHIFT'):continue
  if r['direction_before']!= ( -1 if r['side']=='BUY' else 1) and r['decision']!='STRUCTURE_PASS':continue
  release.append(dict(calc(b,r),setup='REVERSAL_PULLBACK_RELEASE'))
 # Single candidate stream; standard core has precedence over alternative descriptions.
 stream=[dict(r,setup='CORE') for r in core]+extra+release+ict
 uniq={}
 for r in stream:uniq.setdefault((r['time'],r['side']),r)
 for r in sorted(uniq.values(),key=lambda r:(r['time'],r['side'],r['setup'])):
  s=1 if r['side']=='BUY' else -1;i=ix[r['time']];k=i+1
  if r['setup']=='CORE':n=n+1 if prev==r['side'] else 1;prev=r['side'];pn=n
  else:pn=1
  if k>=len(t) or t[k]>='15:00' or s*(o[k]-r['sl'])<=0:continue
  row=dict(date=day,signal_time=r['time'],entry_time=t[k],side='CE' if s==1 else 'PE',pullback=pn,entry=o[k],sl=float(r['sl']),reference=r['reference'],setup=r['setup']);rr=SimpleNamespace(**row);risk=s*(o[k]-r['sl']);j=ix[r['reference']];rules=[x for x in fs.fw.restored_filters(o,h,l,c,i,s,pn,risk,j) if int(x[1:])<=4];f=fs.features(rr)
  for name,spec in R.items():
   ok=True
   for key,op,v in spec:
    x=f[key];y=f[v] if isinstance(v,str) else v;ok &= {'<=':x<=y+E,'>=':x>=y-E,'>':x>y+E,'==':x==y}[op]
   if ok:rules.append('R'+name)
  F=fg.block_entry(rr,bars);J=jg.matched_rules(jg.features(rr,bars),JR);A=max(1e-9,np.mean((h-l)[max(0,i-10):i]));dh=h if s==1 else -l;dl=l if s==1 else -h;z=s*c;body=s*(c[i]-o[i]);bp=body/max(1e-9,h[i]-l[i]);daypos=(z[i]-dl[:i+1].min())/max(A,dh[:i+1].max()-dl[:i+1].min());clpos=(z[i]-dl[max(0,i-20):i+1].min())/max(A,dh[max(0,i-20):i+1].max()-dl[max(0,i-20):i+1].min());strict=not(rules or F or J)
  sweep_ok=set(rules)<={'R3','R12','R13','R14','R15','R19'} and set(F)<={'F2'} and not J and bp>=.4 and clpos>=.4
  qualified=strict if row['setup']=='CORE' else strict and daypos<=.8 and risk/A<=2 and body/A>=1.2 and bp>=.75 if row['setup'] in ('STRUCTURE_REVERSAL','REVERSAL_PULLBACK_RELEASE') else sweep_ok if row['setup']=='CISD_RECLAIM' else strict and risk<=25 and risk/A<=2.5 and bp>=.5 and clpos>=.5
  rows.append(dict(row,rules=';'.join(rules),F_matches=';'.join(F),J_matches=';'.join(J),qualified=qualified,A=A,body_A=body/A,bodypct=bp,daypos=daypos,clpos20=clpos,risk_A=risk/A))
 return (o,h,l,c,t,ix),rows,len(core),len(extra)+len(release)+len(ict)
class Position:
 def __init__(self,r,k,mode):
  self.r=r.copy();self.k=k;self.s=1 if r['side']=='CE' else -1;self.entry=r['entry'];self.risk=abs(r['entry']-r['sl']);self.stop=r['sl'];self.sr='SL';self.protected=r['sl'];self.peak=0.;self.peak_i=k;self.mae=0.;self.pending=None;self.hi={3:[],5:[]};self.lo={3:[],5:[]};self.major=None;self.mode=mode;self.piv8hi=[];self.piv8lo=[];self.major8=None
 def finish(self,t,px,reason):return dict(self.r,exit_time=t,exit_price=px,reason=reason,net=round(self.s*(px-self.entry)-2,6),mfe=self.peak,mae=self.mae)
 def close_bar(self,o,h,l,c,i):
  s=self.s;k=self.k;ext=h if s==1 else l;adv=l if s==1 else h;fav=s*(ext[i]-self.entry)
  if fav>self.peak:self.peak=fav;self.peak_i=i
  self.mae=max(self.mae,s*(self.entry-adv[i]));gain=s*(c[i]-self.entry)
  for w in (3,5):
   j=i-w
   if j>=k+w:
    if h[j]>=max(h[j-w:j+w+1]) and h[j]>max(h[j-w:j]):self.hi[w].append(j)
    if l[j]<=min(l[j-w:j+w+1]) and l[j]<min(l[j-w:j]):self.lo[w].append(j)
  piv=self.hi[3] if s==1 else self.lo[3];opp=self.lo[3] if s==1 else self.hi[3]
  if self.major is None and piv:self.major=piv[0]
  if self.major is not None and s*(c[i]-ext[self.major])>0:
   eligible=[j for j in opp if self.major<j<i]
   if eligible and self.peak>=40 and s*(ext[self.major]-adv[eligible[-1]])>=2*self.risk:self.protected=s*max(s*self.protected,s*adv[eligible[-1]]);self.major=i
  if 'mss' in self.mode:
   j=i-8
   if j>=k+8:
    if h[j]>max(h[j-8:j]) and h[j]>=max(h[j+1:i+1]):self.piv8hi.append(j)
    if l[j]<min(l[j-8:j]) and l[j]<=min(l[j+1:i+1]):self.piv8lo.append(j)
   p8=self.piv8hi if s==1 else self.piv8lo;a8=self.piv8lo if s==1 else self.piv8hi
   if self.major8 is None and p8:self.major8=p8[0]
   if self.major8 is not None and s*(c[i]-ext[self.major8])>E:
    swings=[j for j in a8 if self.major8<j<i]
    if swings and self.peak>=40 and s*(ext[self.major8]-adv[swings[-1]])>=self.risk:
     self.protected=s*max(s*self.protected,s*adv[swings[-1]]);self.major8=i
  if s*(c[i]-self.protected)<0:self.pending='MAJOR_MSS';return
  if self.peak>=180-E:
   fraction=.7 if self.risk>=20-E else .3;self.stop=self.entry+s*fraction*self.peak;self.sr='ADDITIONAL_PEAK_PROTECTION' if fraction==.7 else 'BIG_MOVE_PROTECTION'
  piv=self.hi[5] if s==1 else self.lo[5];opp=self.lo[5] if s==1 else self.hi[5]
  if self.peak>=30-E and self.peak-gain>=.5*self.peak-E and len(piv)>=2 and i>k:
   a,b=piv[-2:];between=[j for j in opp if a<j<b]
   if between and s*(ext[b]-ext[a])<0 and s*(c[i]-adv[between[-1]])<0 and s*(c[i]-c[i-1])<=-15+E:self.pending='FAILED_SWING_EXIT';return
  if i>=k+3 and self.peak>=100-E and gain<=.25*self.peak+E:
   swing=c[i]<min(l[i-3:i]) if s==1 else c[i]>max(h[i-3:i]);adverse=s*(c[i]-c[i-1])<0 and s*(c[i-1]-c[i-2])<0
   if swing and adverse:self.pending='ADAPTIVE_SWING_GIVEBACK';return
  self.pending=rapid_signal(o[k:i+1],h[k:i+1],l[k:i+1],c[k:i+1],self.entry,s,self.risk,i-k)
def replay(data,rows,mode):
 o,h,l,c,t,ix=data;by={};active=None;locked=False;out=[];audit=[];piv=[]
 for r in rows:by.setdefault(ix[r['entry_time']],[]).append(r)
 def finish(i,px,reason):
  nonlocal active,locked
  tr=active.finish(t[i],px,reason);out.append(tr);locked|=tr['net']>=150;active=None
 for i in range(len(t)):
  j=i-9
  if j>=8:
   hi=h[j]>max(h[j-8:j].max(),h[j+1:j+9].max());lo=l[j]<min(l[j-8:j].min(),l[j+1:j+9].min())
   if hi!=lo:piv.append((j,1 if hi else -1,h[j] if hi else l[j]))
  if active:
   if active.pending:finish(i,o[i],active.pending)
   elif t[i]>='15:10':finish(i,o[i],'EOD')
   elif active.s*(o[i]-active.stop)<=E:finish(i,o[i],active.sr)
  for r in by.get(i,[]):
   p=active
   allowed=r['qualified']
   if mode=='previous' and (r['pullback']>3 or r['setup'] in ('REVERSAL_PULLBACK_RELEASE',) or r['setup'].startswith('SWEEP_')):allowed=False
   if mode=='unlimited' and (r['setup']=='REVERSAL_PULLBACK_RELEASE' or r['setup'].startswith('SWEEP_')):allowed=False
   if mode=='unlimited_reversal' and r['setup'].startswith('SWEEP_'):allowed=False
   if not allowed:decision='FILTER_BLOCK'
   elif locked:decision='DAILY_LOCK'
   elif active is None:active=Position(r,i,mode);decision='ENTER'
   elif active.r['side']==r['side']:decision='SAME_SIDE_ACTIVE'
   else:
    s=active.s;profit=s*(c[i-1]-active.entry);ret=profit/max(active.peak,1e-9);pp=[z for z in piv if active.k<=z[0]<active.peak_i and z[1]==-s];level=pp[-1][2] if pp else active.r['sl'];br=-s*(c[i-1]-level)/r['A'];ok=(active.peak>=100 and ret>=.7) if r['setup']=='CISD_RECLAIM' else br>=.5
    if 'tight' in mode and r['setup']!='CISD_RECLAIM':ok=br>=1.0 and r['body_A']>=1.0 and r['bodypct']>=.65
    if ok:
     finish(i,o[i],'OSRE_'+r['setup']);decision='SWITCH' if not locked else 'EXIT_ONLY_DAILY_LOCK'
     if not locked:active=Position(r,i,mode)
    else:decision='MAJOR_STRUCTURE_BLOCK'
   audit.append(dict(r,mode=mode,decision=decision,active_before=None if p is None else p.r['signal_time']))
  if active:
   adv=l[i] if active.s==1 else h[i]
   if active.s*(adv-active.stop)<=E:finish(i,min(active.stop,o[i]) if active.s==1 else max(active.stop,o[i]),active.sr)
   else:active.close_bar(o,h,l,c,i)
 assert active is None
 assert all(a['exit_time']<=b['entry_time'] for a,b in zip(out,out[1:]))
 return out,audit
def worker(pair):
 day,g=pair;data,rows,nc,ne=candidates(day,g);return day,nc,ne,rows,{m:replay(data,rows,m) for m in MODES}
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--out',type=Path,default=P);p.add_argument('--date');p.add_argument('--year',type=int);a=p.parse_args();out=a.out;out.mkdir(exist_ok=True,parents=True);pairs=[];expected=pd.date_range('2000-01-01 09:15',periods=375,freq='min').strftime('%H:%M').tolist();excluded=[]
 for yr,src in [(2023,W/'NIFTY_V14_2023/regular.csv'),(2026,P.parent/'NIFTY_1m_ANALYSIS (1)(1).csv')]:
  if a.year and a.year!=yr:continue
  raw=pd.read_csv(src,usecols=['datetime','open','high','low','close']);raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];raw=raw[raw.t.between('09:15','15:29') & raw.date.between('2023-01-01' if yr==2023 else '2026-03-01', '2023-12-31' if yr==2023 else '2026-12-09')]
  for day,g in raw.groupby('date'):
   if a.date and day!=a.date:continue
   g=g.sort_values('t')
   if g.t.tolist()!=expected:excluded.append((day,len(g)));continue
   pairs.append((day,g))
 allrows=[];trades={m:[] for m in MODES};aud={m:[] for m in MODES};coverage=[]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for day,nc,ne,rows,res in pool.map(worker,pairs,chunksize=2):
   coverage.append(dict(date=day,core=nc,extra=ne));allrows.extend(rows)
   for m,(tr,au) in res.items():trades[m].extend(tr);aud[m].extend(au)
   if len(coverage)%20==0 or day=='2026-12-09':print('completed',len(coverage),'/',len(pairs),day,flush=True)
 pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False);pd.DataFrame(excluded,columns=['date','rows']).to_csv(out/'excluded.csv',index=False);pd.DataFrame(allrows).to_csv(out/'fresh_candidates.csv',index=False)
 for m in MODES:
  pd.DataFrame(trades[m]).to_csv(out/(m+'_trades.csv'),index=False);pd.DataFrame(aud[m]).to_csv(out/(m+'_audit.csv'),index=False)
 print('FINISHED',len(pairs),flush=True)
if __name__=='__main__':main()
