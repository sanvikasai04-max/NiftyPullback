"""Two additions to the L1/L2 historical chronological engine; no clock/date gates."""
import numpy as np
from exit_research import StructurePosition

def compressed_entry(r,data):
    o,h,l,c,t,ix=data;i=ix[r['signal_time']]
    if i<30:return False
    A=float(np.mean(h[i-10:i]-l[i-10:i]))
    return A>0 and max(h[i-30:i])-min(l[i-30:i])<=4*A

def consolidation_veto(r,data):
    o,h,l,c,t,ix=data;i=ix[r['signal_time']]
    if i<20:return False
    H=h[i-20:i];L=l[i-20:i];C=c[i-20:i+1]
    overlap=np.mean(np.maximum(0,np.minimum(H[1:],H[:-1])-np.maximum(L[1:],L[:-1]))/np.maximum(1e-8,np.minimum(H[1:]-L[1:],H[:-1]-L[:-1])))
    efficiency=abs(C[-1]-C[0])/max(np.abs(np.diff(C)).sum(),1e-8)
    inside=(C[-1]<=max(H)) if r['side']=='CE' else (C[-1]>=min(L))
    return bool(overlap>=.8 and efficiency<=.1 and inside)

class ProtectedPosition(StructurePosition):
    def close_bar(self,o,h,l,c,i):
        super().close_bar(o,h,l,c,i)
        if self.pending or not self.r.get('compressed_entry',False):return
        # Arm after a completed candle. The existing replay applies it from the next bar;
        # gap-through is filled at the worse open. Never loosen an existing stop.
        if self.peak>=40-1e-6 and self.s*(c[i]-self.entry)>=12-1e-6 and self.s*(self.stop-self.entry)<12-1e-6:
            self.stop=self.entry+self.s*12;self.sr='MIN_PROFIT_LOCK'
