"""Two experimental loss vetoes; completed one-minute candles only.
No date/time, outcome, trade-count, or entry-price conditions. Missing history fails open.
Requires candidate's setup, side, signal_time and the session arrays used by run_integrated.
"""
import numpy as np

def matched_rules(r,data):
    o,h,l,c,t,ix=data
    i=ix[r['signal_time']]
    if i<20:return []
    A=float(np.mean(h[i-10:i]-l[i-10:i]))
    if not np.isfinite(A) or A<=0:return []
    s=1 if r['side']=='CE' else -1
    z=s*c
    hi=h if s==1 else -l
    lo=l if s==1 else -h
    extension=(z[i]-min(lo[i-20:i]))/A
    result=[]
    if r['setup']=='REVERSAL_PULLBACK_RELEASE' and i>=30:
        adverse=np.mean(np.diff(hi[i-30:i])<0)
        if extension>=3 and adverse>=.60:result.append('L1_EXTENDED_COUNTERTREND')
    if extension>=5 and (z[i]-z[i-10])/A<=1:
        result.append('L2_STALLED_EXTENDED_MOVE')
    return result
