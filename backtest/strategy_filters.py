"""SMC57 consolidation gate, copied from the historical research implementation."""
import numpy as np

def structural_pullback_veto(m):
    """SMC59 research predicate; requires the reference channel feature mapping.

    Not wired into replay until the persistent-channel feature implementation
    is supplied. SMC58 parent-range features are not interchangeable inputs.
    """
    if m is None:
        return False

    if not 0 <= m["depth"] <= 0.25:
        return False

    # SMC59-A: Channel exhaustion
    if m["setup"] == "CORE":
        return (
            m["rr"] <= 0
            and m["eff"] <= 0.10
            and m["bodyA"] >= 2.0
            and m["riskA"] >= 2.0
            and m["bodypct"] >= 0.90
        )

    # SMC59-B: Premature structural reversal
    if m["setup"] == "STRUCTURE_REVERSAL":
        return (
            m["rr"] <= 0.40
            and m["opening"] <= 0
            and m["eff"] <= 0.05
            and m["riskA"] >= 1.50
        )

    return False

W=(25,40,60,90)
def measures(h,l,c,i,s,n):
 if i<n:return None
 h0=h[i-n:i];l0=l[i-n:i];c0=c[i-n:i];x=np.arange(n);slope=np.polyfit(x,c0,1)[0]
 H=h0-slope*x;L=l0-slope*x;C=c0-slope*x;hi=H.max();lo=L.min();width=hi-lo
 if width<1e-8:return None
 a=np.mean(h[i-10:i]-l[i-10:i]);a=max(a,1e-6)
 # independent touches; collapse same-side contacts, ignore simultaneous crossing bars
 seq=[]
 for j in range(n):
  u=H[j]>=hi-.2*width;d=L[j]<=lo+.2*width
  if u==d:continue
  z=1 if u else -1
  if not seq or z!=seq[-1][0]:seq.append((z,j))
 # Count alternating visits with at least 3 bars between them (avoid one wide candle noise)
 clean=[]
 for z,j in seq:
  if not clean or (z!=clean[-1][0] and j-clean[-1][1]>=3):clean.append((z,j))
 eff=abs(c0[-1]-c0[0])/max(1e-8,np.abs(np.diff(c0)).sum())
 drift=abs(slope)*(n-1)/width
 pos=(c[i]-slope*n-lo)/width
 b=(pos-1 if s==1 else -pos)*width/a
 # distance to opposing target boundary, relative width
 room=(1-pos if s==1 else pos)
 # net prior signal through range; no accepted breakout if signal under boundary or weak breach
 return dict(n=n,visits=len(clean),eff=eff,drift=drift,b=b,room=room,widthA=width/a,slope=slope,lo=lo+slope*n,hi=hi+slope*n,seq=clean)
def flags(m):
 if m is None:return [False]*5
 v,e,d,b,r,w=(m[k] for k in ('visits','eff','drift','b','room','widthA'))
 common=v>=4 and e<=.25 and d<=.85 and w>=2
 return [common and b<=.25 and r>=-.1, common and b<=.25 and -.1<=r<=.25, v>=4 and e<=.15 and d<=.60 and w>=2 and b<=.25 and -.1<=r<=.25, v>=4 and e<=.10 and d<=.40 and w>=2 and b<=.10 and -.1<=r<=.20, v>=4 and e<=.20 and d<=.65 and w>=2 and b<=.25 and -.1<=r<=.25]
SPECS={'SMC_NEW_DOUBLE':(1,2),'SWEEP_MSS_FVG':(1,2),'REVERSAL_PULLBACK_RELEASE':(2,2),'SMC_NEW_FVG':(3,1),'SWEEP_MSS_OB':(1,2)}
class ConsolidationGate:
 def __init__(self):self.lock=None;self.nb=0
 def log(self,event,row,m,windows):
  print(f"{event} date={row['date']} signal={row['signal_time']} side={row['side']} setup={row['setup']} lower={m['lo']:.6f} upper={m['hi']:.6f} slope={m['slope']:.6f} matching_windows={windows}",flush=True)
 def allow(self,row,data):
  o,h,l,c,t,ix=data;i=ix[row['signal_time']];s=1 if row['side']=='CE' else -1
  if self.lock is not None:
   origin,m,buffer=self.lock
   released=False
   for j in range(origin+2,i+1):
    k=j-1
    hi1=m['hi']+m['slope']*(k-origin);hi2=m['hi']+m['slope']*(j-origin)
    lo1=m['lo']+m['slope']*(k-origin);lo2=m['lo']+m['slope']*(j-origin)
    if (c[k]>hi1+buffer and c[j]>hi2+buffer) or (c[k]<lo1-buffer and c[j]<lo2-buffer):released=True;break
   if released:
    self.log('SMC57_CONSOLIDATION_RELEASE',row,m,self.windows);self.lock=None
   else:
    self.nb+=1;self.log('SMC57_CONSOLIDATION_BLOCK',row,m,self.windows);return False
  if row['setup'] not in SPECS:return True
  k,minimum=SPECS[row['setup']];ms=[m for n in W if (m:=measures(h,l,c,i,s,n)) is not None and flags(m)[k]]
  if len(ms)>=minimum:
   self.nb+=1;self.lock=(i,ms[-1],.5*np.mean(h[i-10:i]-l[i-10:i]));self.windows=[m['n'] for m in ms]
   self.log('SMC57_CONSOLIDATION_BLOCK',row,ms[-1],self.windows);return False
  return True

from numpy.lib.stride_tricks import sliding_window_view as sw

def pivots(h,l,k):
 H=sw(h,2*k+1);L=sw(l,2*k+1);return sorted([(j+k,1,h[j+k]) for j in np.where((H[:,k]>H[:,:k].max(1))&(H[:,k]>=H[:,k+1:].max(1)))[0]]+[(j+k,-1,l[j+k]) for j in np.where((L[:,k]<L[:,:k].min(1))&(L[:,k]<=L[:,k+1:].min(1)))[0]])
def features(h,l,c,i,s,ps,k):
 if i<30:return None
 a=max(.01,np.mean(h[i-10:i]-l[i-10:i]));p=[]
 for j,z,v in ps:
  if j+k>i:break
  if j<i-150:continue
  if p and p[-1][1]==z:
   if z*v>=z*p[-1][2]:p[-1]=(j,z,v)
  else:p.append((j,z,v))
 opts=[]
 for (j,z,v),(q,zz,vv) in zip(p,p[1:]):
  hi=max(v,vv);lo=min(v,vv);w=hi-lo
  if w<4*a or q-j<8 or i-q>100:continue
  cc=c[q+1:i+1];above=cc>hi+.5*a;below=cc<lo-.5*a
  if np.any(above[:-1]&above[1:]) or np.any(below[:-1]&below[1:]):continue
  pos=(c[i]-lo)/w
  if not 0<=pos<=1:continue
  # actual high/low pivots since parent origin, retrace back into parent
  path=c[j:i+1]; eff=abs(path[-1]-path[0])/max(1e-8,np.abs(np.diff(path)).sum()); room=(1-pos if s==1 else pos)
  opts.append(dict(k=k,j=j,q=q,hi=hi,lo=lo,age=i-q,span=q-j,w=w/a,room=room,eff=eff,ret=abs(c[i]-vv)/w,leg=z,vis=len([1 for x in p if x[0]>=j]),last_leg=(zz),refdist=(hi-c[i] if s==1 else c[i]-lo)/a))
 return max(opts,key=lambda f:f['w']) if opts else None

class MajorRangeGate:
 def __init__(self): self.old=ConsolidationGate()
 def allow(self,r,d):
  if not self.old.allow(r,d):return False
  o,h,l,c,t,ix=d;i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1
  if r['setup']=='SMC_NEW_RANGE':k=8;w,e,room,vis,age=8,.2,.15,2,100
  elif r['setup']=='CORE':k=5;w,e,room,vis,age=10,.2,.35,4,40
  else:return True
  if i<30:return True
  f=features(h,l,c,i,s,pivots(h[:i+1],l[:i+1],k),k)
  if f and f['w']>=w and f['eff']<=e and f['room']>=room and f['vis']>=vis and f['age']<=age:
   return False
  return True

