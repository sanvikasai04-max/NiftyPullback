"""Experimental fixed-workflow veto; not live-approved. No outcome or date/time conditions.
Call with row-like entry candidate and session OHLC arrays through confirmation, plus next open for entry.
Missing lookback means no veto for any condition needing it. No exit changes.
"""
import numpy as np
import json
from pathlib import Path

def feature(r, bars):
 (o,h,l,c),ix=bars[r.date];i=ix[r.signal_time];j=ix[r.reference];s=1 if r.side=='CE' else -1;assert ix[r.entry_time]==i+1 and j<=i
 if i<10:return {}
 A=np.mean(h[i-10:i]-l[i-10:i]);rg=h[i]-l[i];body=abs(c[i]-o[i]);refbody=abs(c[j]-o[j]);refrange=h[j]-l[j];risk=abs(r.entry-r.sl);lv=h[j] if s==1 else l[j];den=lambda x:max(x,1e-8);wick=(h[i]-max(o[i],c[i])) if s==1 else (min(o[i],c[i])-l[i]);ow=(min(o[i],c[i])-l[i]) if s==1 else (h[i]-max(o[i],c[i]));z={'body_A':body/den(A),'range_A':rg/den(A),'body_ratio':body/den(rg),'wick_ratio':wick/den(rg),'opp_wick_ratio':ow/den(rg),'ref_body_ratio':refbody/den(refrange),'ref_range_A':refrange/den(A),'break_A':s*(c[i]-lv)/den(A),'risk_A':risk/den(A),'pullback':r.pullback,'gap_A':s*(r.entry-c[i])/den(A),'overlap_ref':max(0,min(h[i],h[j])-max(l[i],l[j]))/den(min(rg,refrange))}
 for n in (5,10,20,30):
  if i<n:continue
  a=i-n;hh=h[a:i];ll=l[a:i];cc=c[a:i];oo=o[a:i];rs=hh-ll;delta=np.diff(c[a:i+1]);ext=max(hh) if s==1 else min(ll);width=max(hh)-min(ll);inter=np.maximum(0,np.minimum(hh[1:],hh[:-1])-np.maximum(ll[1:],ll[:-1]));
  z.update({f'progress{n}':s*(c[i]-c[a])/den(A),f'prior_progress{n}':s*(c[i-1]-o[a])/den(A),f'efficiency{n}':s*(c[i]-c[a])/den(np.abs(delta).sum()),f'room{n}':s*(ext-c[i])/den(A),f'width{n}':width/den(A),f'overlap{n}':np.mean(inter/np.maximum(np.minimum(rs[1:],rs[:-1]),1e-8)),f'opposition{n}':np.mean(s*(cc-oo)<0),f'location{n}':((c[i]-min(ll)) if s==1 else (max(hh)-c[i]))/den(width),f'compression{n}':np.mean(rs[-min(n,3):])/den(np.mean(rs)),f'retests{n}':sum((abs((hh if s==1 else ll)-ext)<=.3*A)&(s*(cc-ext)<0)),f'dist_mean{n}':s*(c[i]-np.mean(cc))/den(A)})
 return z

RULES = json.loads(Path(__file__).with_name('rules.json').read_text())
def matched_rules(features):
    matches=[]
    for i, r in enumerate(RULES, 1):
        if all(np.isfinite(features.get(col, np.nan)) and (features[col] <= v if op == '<=' else features[col] >= v) for col,op,v in r['rule']):
            matches.append(f'F{i}')
    return matches

def block_entry(row, bars):
    return matched_rules(feature(row, bars))
