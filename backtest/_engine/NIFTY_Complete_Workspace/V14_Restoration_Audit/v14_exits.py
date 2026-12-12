"""Reconstructed V14 rapid-reversal layer. Completed bars only; no date-specific exceptions."""
from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class RapidRule:
    mfe:float; retrace:float; swing:int; atr_multiple:float; peak_age:int; min_risk:float=0; min_speed:float=0
RULES=(RapidRule(30,.40,7,2,3,0,2),RapidRule(80,.20,7,1.5,3,20),RapidRule(90,.40,2,1,5,20))

def rapid_signal(o,h,l,c,entry,side,risk,i):
    """Arrays start at fill bar; i is the last COMPLETED bar. Returns rule name or None."""
    if i<3:return None
    fav=(h[:i+1]-entry) if side==1 else (entry-l[:i+1]); peak=max(0.,float(fav.max())); peak_i=int(np.argmax(fav)); gain=side*(c[i]-entry)
    prev=np.r_[o[0],c[:i]];tr=np.maximum(h[:i+1]-l[:i+1],np.maximum(abs(h[:i+1]-prev),abs(l[:i+1]-prev)));atr=float(tr[-10:].mean())
    momentum=-side*(c[i]-c[i-3]); age=i-peak_i; speed=peak/(peak_i+1)
    for rule in RULES:
        if i<rule.swing or peak+1e-8<rule.mfe or risk+1e-8<rule.min_risk or age>rule.peak_age or speed+1e-8<rule.min_speed:continue
        swing=(c[i]<min(l[i-rule.swing:i])) if side==1 else (c[i]>max(h[i-rule.swing:i]))
        if swing and peak-gain+1e-8>=rule.retrace*peak and momentum+1e-8>=rule.atr_multiple*atr:
            return f'RAPID_REVERSAL_{int(rule.mfe)}'
    return None
