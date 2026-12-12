"""Consolidated runtime predicates for the final historical research configuration.
All predicate bodies originate from included research sources; do not re-optimize on execution.
"""
import sys,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'NIFTY_Integrated_Research'))
import run_integrated as eng
from quality_grid import mask
from exit_research import StructurePosition
sys.path.insert(0,str(ROOT/'NIFTY_LossOnly_Research'))
from loss_only_guard import matched_rules
sys.path.insert(0,str(ROOT/'NIFTY_ProfitLock_Research'))
from selected_guard import compressed_entry,consolidation_veto,ProtectedPosition
E=1e-6
CFG=('quality','mss_only','research_B_100_0.5_1')
KEY=['date','signal_time','side']
RULES=(('reject',10,2,0,.8),('range',20,3,0,.1))
SPECS=json.loads((ROOT/'NIFTY_100Loss_Research/extended/selected.json').read_text())['spec']
J=json.loads((ROOT/'NIFTY_100Loss_Research/lock_selected.json').read_text())
LOCK_CONFIG=tuple(J['config']); LOCK_SCOPE=tuple(J['scope'])
NEXT_SPECS=json.loads((ROOT/'NIFTY_Next_Loss_Research/selected.json').read_text())['spec']


# Source: NIFTY_LossOnly_Research/search.py :: feature
def prior_feature(r,data):
 o,h,l,c,t,ix=data;i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1
 if i<10:return {}
 A=r['A'];z=s*c;hi=h if s==1 else -l;lo=l if s==1 else -h
 f=eng.fg.feature(SimpleNamespace(**r),{r['date']:((o,h,l,c),ix)})
 for n in (5,10,20,30):
  if i<n:continue
  a=i-n;H=hi[a:i];L=lo[a:i];Z=z[a:i];O=s*o[a:i]
  f.update({f'adverse_highs{n}':np.mean(np.diff(H)<0),f'adverse_lows{n}':np.mean(np.diff(L)<0),f'failed_attempts{n}':sum((H[1:]>H[:-1])&(Z[1:]<=H[:-1])),f'path{n}':(Z[-1]-Z[0])/max(1e-9,np.abs(np.diff(Z)).sum()),f'overextension{n}':(z[i]-min(L))/A,f'adverse_body{n}':np.maximum(O-Z,0).sum()/max(np.abs(O-Z).sum(),1e-9)})
 return f


# Source: NIFTY_FailedBreak_Research/range_rejection_research.py :: features
def range_features(r,data):
 o,h,l,c,t,ix=data;i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1
 if i<10:return {}
 H=h if s==1 else -l; L=l if s==1 else -h; C=s*c; O=s*o; A=np.mean(h[i-10:i]-l[i-10:i]);f={}
 if A<=0:return f
 for n in (10,15,20,30):
  if i<n+5:continue
  a=i-n;hi=max(H[a:i]);lo=min(L[a:i]);failures=[]
  for j in range(a,i):
   hh=max(H[j-5:j])
   if H[j]>hh+E and C[j]<=hh+E:failures.append(hh)
  f[f'unresolved{n}']=sum(C[i]<=level+E for level in failures)
  f[f'room{n}']=(hi-C[i])/A
  f[f'eff{n}']=abs(C[i]-C[a])/max(E,np.abs(np.diff(C[a:i+1])).sum())
  f[f'overlap{n}']=np.mean(np.maximum(0,np.minimum(H[a+1:i],H[a:i-1])-np.maximum(L[a+1:i],L[a:i-1]))/np.maximum(E,np.minimum(H[a+1:i]-L[a+1:i],H[a:i-1]-L[a:i-1])))
  touches=H[a:i]>=hi-.5*A;f[f'tests{n}']=int(touches[0])+int(np.sum(touches[1:]&~touches[:-1]));f[f'rejects{n}']=sum((H[a:i]>=hi-.5*A)&(C[a:i]<hi-A))
  adv=O[a:i]-C[a:i];j=a+int(np.argmax(adv));f[f'wall{n}']=adv.max()/A;f[f'wallroom{n}']=(O[j]-C[i])/A
 return f


# Source: NIFTY_FailedBreak_Research/range_rejection_research.py :: blocked
def blocked(r,data,spec):
 f=range_features(r,data);family,n,k,room,v=spec
 metric,rm,fm={'failed':('unresolved','room','overlap'),'range':('tests','room','eff'),'wall':('wall','wallroom','eff'),'reject':('rejects','room','overlap')}[family]
 return f.get(f'{metric}{n}',-1)>=k and f.get(f'{rm}{n}',-99)>=room and (f.get(f'{fm}{n}',99)<=v if fm=='eff' else f.get(f'{fm}{n}',-1)>=v)


# Source: NIFTY_100Loss_Research/extended.py :: extra
def extra(r,data):
 o,h,l,c,t,ix=data;i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1;f={}
 if i<10:return f
 A=np.mean(h[i-10:i]-l[i-10:i]);H=h if s==1 else -l;L=l if s==1 else -h;C=s*c;O=s*o
 if A<=0:return f
 # Last completed aggregates only. Confirmation cannot be a future bar.
 for step in (5,15):
  k=(i+1)//step*step
  for n in (3,4,6):
   if k<step*n:continue
   a=k-step*n;hh=H[a:k].reshape(-1,step).max(1);ll=L[a:k].reshape(-1,step).min(1);cc=C[a:k].reshape(-1,step)[:,-1];oo=O[a:k:step];tag=f'{step}m{n}'
   f.update({f'room{tag}':(hh.max()-C[i])/A,f'adverse_highs{tag}':np.mean(np.diff(hh)<0),f'adverse_lows{tag}':np.mean(np.diff(ll)<0),f'progress{tag}':(cc[-1]-oo[0])/A,f'adverse_body{tag}':np.maximum(oo-cc,0).sum()/max(E,np.abs(oo-cc).sum()),f'overlap{tag}':np.mean(np.maximum(0,np.minimum(hh[1:],hh[:-1])-np.maximum(ll[1:],ll[:-1]))/np.maximum(E,np.minimum(hh[1:]-ll[1:],hh[:-1]-ll[:-1]))),f'width{tag}':(hh.max()-ll.min())/A})
 # Confirmed pivots, external room and direction of swing ladder.
 for k in (2,3,5):
  highs=[];lows=[]
  for j in range(max(k,i-60),i-k+1):
   if H[j]>max(H[j-k:j]) and H[j]>=max(H[j+1:j+k+1]):highs.append(H[j])
   if L[j]<min(L[j-k:j]) and L[j]<=min(L[j+1:j+k+1]):lows.append(L[j])
  if len(highs)>=2 and len(lows)>=2:
   f[f'adverse_highs_pivot{k}']=np.mean(np.diff(highs[-3:])<0);f[f'adverse_lows_pivot{k}']=np.mean(np.diff(lows[-3:])<0);f[f'room_pivot{k}']=(highs[-1]-C[i])/A
 return f


# Source: NIFTY_100Loss_Research/lock.py :: feat
def feat(r,data):
 f=prior_feature(r,data);f.update({'range_'+k:v for k,v in range_features(r,data).items()});f.update(extra(r,data));return f


# Source: NIFTY_100Loss_Research/lock.py :: matches
def matches(f,spec):return all(np.isfinite(f.get(k,np.nan)) and (f[k]>=v if op=='>=' else f[k]<=v) for k,op,v in spec)


# Source: NIFTY_100Loss_Research/lock.py :: scopeok
def scopeok(r,scope):
 k,v,op=scope
 if k=='ALL':return True
 if k=='setup':return r['setup']==v
 x=r.get('lock_features',{}).get(k,np.nan)
 return np.isfinite(x) and (x>=v if op=='>=' else x<=v)


# Source: NIFTY_100Loss_Research/lock.py :: condition
def condition(kind,v,o,h,l,c,i,k,s,peak,entry,A):
 if kind=='always':return True
 if kind=='giveback':return peak-s*(c[i]-entry)>=v*peak
 if kind=='stall':return i>=k+5 and s*(c[i]-c[i-5])<=v*A
 if kind=='failed':return i>=k+3 and s*(c[i]-o[i])<=-.5*A and s*(c[i]-c[i-3])<=-v*A
 if kind=='opposing':return s*(c[i]-o[i])<=-v*A
 if kind=='cisd':
  if i<k+3:return False
  j=i-1
  while j>k and s*(c[j]-o[j])>0:j-=1
  return j<i-1 and s*(c[i]-o[j+1])<0 and s*(c[i]-o[i])<=-v*A
 if kind=='overlap':
  if i<k+5:return False
  H=h[i-5:i+1];L=l[i-5:i+1];return np.mean(np.maximum(0,np.minimum(H[1:],H[:-1])-np.maximum(L[1:],L[:-1]))/np.maximum(E,np.minimum(H[1:]-L[1:],H[:-1]-L[:-1])))>=v
 if kind=='swing':
  if i<k+3:return False
  z=l if s==1 else -h
  return s*c[i]<min(z[i-3:i])-v*A
 return False


# Source: NIFTY_ProfitLock_Research/run_profit_lock.py :: prepare
def prior_prepare(data,rows,prequalified=False):
    result=[]
    for r in rows:
        eligible=r['qualified'] if prequalified else mask(r,data,CFG) and not matched_rules(r,data)
        blocked=eligible and consolidation_veto(r,data)
        result.append(dict(r,qualified=eligible and not blocked,compressed_entry=compressed_entry(r,data),consolidation_veto=blocked))
    return result


# Source: NIFTY_FailedBreak_Research/run_range_rejection.py :: qualify
def qualify(data,rows):
 out=[]
 for r in rows:
  matches=[f'RANGE_REJECTION_{i+1}' for i,spec in enumerate(RULES) if r['qualified'] and blocked(r,data,spec)]
  out.append(dict(r,qualified=r['qualified'] and not matches,range_rejection_matches=';'.join(matches)))
 return out


# Source: NIFTY_100Loss_Research/lock.py :: prepare
def prepare(data,rows):
 out=[]
 for r in qualify(data,prior_prepare(data,rows)):
  f=feat(r,data) if r['qualified'] else {};b=any((sc=='ALL' or r['setup']==sc) and matches(f,sp) for sc,sp in SPECS)
  out.append(dict(r,qualified=r['qualified'] and not b,lock_features=f))
 return out


# Source: NIFTY_Next_Loss_Research/research.py :: features
def next_features(r,data):
 o,h,l,c,t,ix=data;i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1
 if i<10:return {}
 A=np.mean(h[i-10:i]-l[i-10:i]);H=h if s==1 else -l;L=l if s==1 else -h;C=s*c;O=s*o;f={}
 if A<=0:return f
 for n in (5,10,15,20,30):
  if i<n:continue
  a=i-n;hh=H[a:i];ll=L[a:i];cc=C[a:i];oo=O[a:i];rr=np.maximum(E,hh-ll);b=cc-oo
  f[f'wick_pressure{n}']=np.sum(hh-np.maximum(cc,oo))/max(E,np.sum(rr));f[f'weak_closes{n}']=np.mean((cc-ll)/rr<=.35);f[f'failed_impulses{n}']=np.sum((b>=.75*A)&(hh-cc>=.5*A));f[f'adverse_engulf{n}']=np.sum((cc[1:]<oo[1:])&(cc[1:]<=np.minimum(cc[:-1],oo[:-1]))&(oo[1:]>=np.maximum(cc[:-1],oo[:-1])))
  f[f'close_room{n}']=(max(cc)-C[i])/A;f[f'wick_room{n}']=(max(hh)-C[i])/A;f[f'prior_close_progress{n}']=(cc[-1]-cc[0])/A;f[f'body_imbalance{n}']=np.maximum(-b,0).sum()/max(E,np.abs(b).sum());f[f'range_position{n}']=(C[i]-min(ll))/max(E,max(hh)-min(ll))
  f[f'unbroken_origins{n}']=np.sum((b<=-1.25*A)&((-b)/rr>=.65)&(oo>C[i]+.25*A));f[f'failed_sweep{n}']=sum(H[j]>max(H[j-3:j])+E and C[j]<=max(H[j-3:j])+E and C[i]<=max(H[j-3:j])+E for j in range(max(3,a),i))
 return f



def work(pair):
    day,g=pair
    data,rows,_,_=eng.candidates(day,g)
    eligible=prepare(data,rows)
    final=[]
    for r in eligible:
        f=next_features(r,data) if r['qualified'] else {}
        veto=any((sc=='ALL' or sc==r['setup']) and matches(f,sp) for sc,sp in NEXT_SPECS)
        final.append(dict(r,qualified=r['qualified'] and not veto))
    class Position(ProtectedPosition):
        def __init__(self,r,k,mode):
            super().__init__(r,k,mode);self.lock=LOCK_CONFIG if scopeok(r,LOCK_SCOPE) else None
        def close_bar(self,o,h,l,c,i):
            super().close_bar(o,h,l,c,i)
            if self.pending or self.lock is None:return
            a,b,kind,v=self.lock;s=self.s
            if self.peak<a-E or s*(c[i]-self.entry)<b-E or s*(self.stop-self.entry)>=b-E:return
            if condition(kind,v,o,h,l,c,i,self.k,s,self.peak,self.entry,self.r['A']):self.stop=self.entry+s*b;self.sr='STRUCTURAL_MIN_PROFIT_LOCK'
    eng.Position=Position
    tr,audit=eng.replay(data,final,CFG[2])
    for r in tr+audit:r.pop('lock_features',None)
    return day,tr,audit
