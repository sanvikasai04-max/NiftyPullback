"""SMC57 consolidation gate, copied from the historical research implementation."""
import numpy as np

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
