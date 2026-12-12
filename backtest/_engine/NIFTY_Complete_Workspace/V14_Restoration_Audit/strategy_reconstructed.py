"""Research reconstruction of the V3–V14 sequential stack.
Not the lost original V5–V13 implementation. Approximate features and MSS/FSE/ASG
are explicitly defined here; benchmark reports are never read for trade decisions.
The V14 rapid_signal layer is independently regression-matched on the frozen V13 baseline.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from v14_exits import rapid_signal
EPS=1e-8

def filters(o,h,l,c,i,s,p,risk):
    # Reference candle: immediate prior bar. Archived exact anchor not retained.
    j=i-1;body=abs(c[i]-o[i]);rng=max(h[i]-l[i],EPS);rb=abs(c[j]-o[j]);rr=max(h[j]-l[j],EPS)
    start=max(0,i-10);avg=max(float(np.mean(h[start:i]-l[start:i])),EPS)
    opp=int(np.sum(s*np.diff(c[max(0,i-5):i+1])<0));net3=s*(c[i]-c[max(0,i-3)])
    room=(max(h[start:i])-c[i]) if s==1 else (c[i]-min(l[start:i]));wick=(h[i]-max(o[i],c[i])) if s==1 else (min(o[i],c[i])-l[i]);ow=(min(o[i],c[i])-l[i]) if s==1 else (h[i]-max(o[i],c[i]));dist=s*(c[i]-(h[j] if s==1 else l[j]));overlap=max(0,min(h[i],h[j])-max(l[i],l[j]))/rng
    # FVG/OB proxy: same-direction 3-bar gap and last opposite candle before directional close beyond its extreme. Must overlap reference and not be invalidated by intervening closes.
    zone=False
    for k in range(max(2,i-30),i):
        zones=[]
        if s==1 and l[k]>h[k-2]:zones.append((h[k-2],l[k]))
        if s==-1 and h[k]<l[k-2]:zones.append((h[k],l[k-2]))
        if s*(c[k-1]-o[k-1])<0 and s*(c[k]-(h[k-1] if s==1 else l[k-1]))>0:zones.append((l[k-1],h[k-1]))
        for lo,hi in zones:
            valid=(min(c[k:i+1])>=lo if s==1 else max(c[k:i+1])<=hi)
            if valid and l[j]<=hi and h[j]>=lo:zone=True
    parent=any(np.all(h[k+1:i+1]<=h[k]+EPS) and np.all(l[k+1:i+1]>=l[k]-EPS) for k in range(max(0,i-7),i-1))
    # Opening range assumption: first 15 completed bars, or available prefix.
    early=min(15,i);opbound=max(h[:early]) if s==1 else min(l[:early]);vsopen=s*(c[i]-opbound)
    level=h[j] if s==1 else l[j];lo8=max(0,i-8);ext=h[lo8:i] if s==1 else l[lo8:i];cl=c[lo8:i];retests=int(np.sum(np.abs(ext-level)<=3));failed=int(np.sum((s*(ext-level)>=-3)&(s*(cl-level)<=0)))
    stretch=s*(c[i]-np.mean(c[lo8:i]));press=float(np.maximum(0,-s*(c[max(0,i-4):i+1]-o[max(0,i-4):i+1])).sum()/avg)
    # Efficiency proxy: sign of 3-bar net progress. Retest tolerance and zone test are research assumptions.
    rules=[p==3 and not zone,p==2 and not zone and risk<=10,p==1 and body<=5,parent,p==1 and overlap>=.85 and risk<=15,p==2 and risk<=15 and body/avg<=.75,p==2 and room<=5 and opp>=3,p==3 and body<=10 and opp>=3,room<=5 and net3<=0,wick>2 and risk<=10,body<=10 and opp>=4,p==1 and body<=rb and risk<=15,dist<=1 and room<=10,ow/rng>=.30 and not zone,net3<=2 and room<=5,net3<=0 and wick>2,p==2 and rb/rr<=.50 and body/avg<=1,p==2 and vsopen<=0 and retests>=3,rb/rr<=.25 and dist<=3,p==1 and press>=2 and room<=5,press>=2 and opp>=4,failed>=3 and stretch<=0,rb/rr<=.25 and opp>=4]
    return [f'R{k+1}' for k,flag in enumerate(rules) if flag]

def manage(o,h,l,c,t,start,s,sl,version):
    entry=o[start];risk=s*(entry-sl);peak=0.;mae=0.;stop=sl;stop_reason='SL';protected=sl;pending=None;hi_p=[];lo_p=[];major_ext=None
    # Pivots confirmed with five right bars. Major-protected level advances on break of the prior directional pivot.
    for i in range(start,len(t)):
        if pending:return i,o[i],pending,peak,mae
        if t[i]>='15:10':return i,o[i],'EOD',peak,mae
        if s*((l[i] if s==1 else h[i])-stop)<=EPS:
            price=min(stop,o[i]) if s==1 else max(stop,o[i]);return i,price,stop_reason,peak,mae
        peak=max(peak,s*((h[i] if s==1 else l[i])-entry));mae=max(mae,s*(entry-(l[i] if s==1 else h[i])))
        if version=='V3':continue
        k=i-5
        if k>=start+5:
            if h[k]>=max(h[k-5:k+6]) and h[k]>max(h[k-5:k]):hi_p.append(k)
            if l[k]<=min(l[k-5:k+6]) and l[k]<min(l[k-5:k]):lo_p.append(k)
        ext=h if s==1 else l; piv=hi_p if s==1 else lo_p; opp=lo_p if s==1 else hi_p; adverse=l if s==1 else h
        if major_ext is None and piv:major_ext=piv[0]
        if major_ext is not None and s*(c[i]-ext[major_ext])>0:
            eligible=[z for z in opp if z>major_ext and z<i]
            if eligible:
                protected=s*max(s*protected,s*adverse[eligible[-1]]);major_ext=i
        if s*(c[i]-protected)<0:pending='MAJOR_MSS';continue
        if version=='V5':continue
        if peak>=180:
            fraction=.70 if risk>=20 else .30;new=entry+s*fraction*peak
            if s*(new-stop)>EPS:stop=new;stop_reason='ADDITIONAL_PEAK_PROTECTION' if fraction==.70 else 'BIG_MOVE_PROTECTION'
        gain=s*(c[i]-entry)
        if peak>=30 and peak-gain>=.50*peak and len(piv)>=2 and i>start:
            a,b=piv[-2:];between=[z for z in opp if a<z<b]
            if between and s*(ext[b]-ext[a])<0 and s*(c[i]-adverse[between[-1]])<0 and s*(c[i]-c[i-1])<=-15:pending='FAILED_SWING_EXIT';continue
        if peak>=100 and i>=start+3:
            prev=np.r_[o[start],c[start:i]];tr=np.maximum(h[start:i+1]-l[start:i+1],np.maximum(abs(h[start:i+1]-prev),abs(l[start:i+1]-prev)));atr=tr[-10:].mean()
            swing=c[i]<min(l[i-3:i]) if s==1 else c[i]>max(h[i-3:i]);adverse2=(s*(c[i]-c[i-1])<0 and s*(c[i-1]-c[i-2])<0)
            if gain<=.25*peak and swing and adverse2 and -s*(c[i]-c[i-2])>=2*atr:pending='ADAPTIVE_SWING_GIVEBACK';continue
        rr=rapid_signal(o[start:i+1],h[start:i+1],l[start:i+1],c[start:i+1],entry,s,risk,i-start)
        if rr:pending=rr
    raise ValueError('Missing EOD candle')

def run(raw,core,version):
    trades=[];audit=[];raw=raw.copy();raw.datetime=pd.to_datetime(raw.datetime);raw['date']=raw.datetime.dt.strftime('%Y-%m-%d');raw['t']=raw.datetime.dt.strftime('%H:%M');raw=raw[raw.t.between('09:15','15:29')]
    for day,g in raw.groupby('date'):
        g=g.sort_values('datetime').reset_index(drop=True);t=g.t.tolist();expected=pd.date_range('2000-01-01 09:15',periods=375,freq='min').strftime('%H:%M').tolist()
        if t!=expected:continue
        o,h,l,c=g[['open','high','low','close']].to_numpy(float).T; ix={v:i for i,v in enumerate(t)};last=-1;locked=False;prev=None;count=0
        for r in core[core.date==day].sort_values(['time','side']).itertuples():
            count=count+1 if prev==r.side else 1;prev=r.side;s=1 if r.side=='BUY' else -1;i=ix[r.time];start=i+1;sl=float(r.sl)
            reason='';matches=[];risk=s*(o[start]-sl) if start<len(o) else -1
            if count>3:reason='PULLBACK_LIMIT'
            elif start>=len(t) or t[start]>=('15:00' if version=='V14' else '15:10'):reason='CUTOFF'
            elif start<=last:reason='ACTIVE_POSITION'
            elif locked:reason='DAILY_LOCK'
            elif risk<=0:reason='INVALID_RISK'
            elif version=='V14' and i>=1:
                matches=filters(o,h,l,c,i,s,count,risk);reason=';'.join(matches)
            if reason:audit.append(dict(date=day,signal_time=r.time,side=r.side,pullback=count,status=reason));continue
            end,price,why,mfe,mae=manage(o,h,l,c,t,start,s,sl,version);net=round(s*(price-o[start])-2,6);last=end;locked=version=='V14' and net>=150
            trades.append(dict(date=day,signal_time=r.time,entry_time=t[start],side='CE' if s==1 else 'PE',pullback=count,entry=o[start],sl=sl,exit_time=t[end],exit_price=price,reason=why,net=net,mfe=round(mfe,2),mae=round(mae,2)));audit.append(dict(date=day,signal_time=r.time,side=r.side,pullback=count,status='ACCEPTED'))
    return pd.DataFrame(trades),pd.DataFrame(audit)

def main():
 p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--core',required=True,help='Freshly generated core_signals.csv from run_core.py on the same data');p.add_argument('--out',required=True);p.add_argument('--version',choices=['V3','V5','V14'],default='V14');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);z,audit=run(pd.read_csv(a.csv),pd.read_csv(a.core),a.version);z.to_csv(out/'trades.csv',index=False);audit.to_csv(out/'signal_decisions.csv',index=False);print(a.version,'RECONSTRUCTION',len(z),int((z.net>0).sum()),int((z.net<0).sum()),round(z.net.sum(),2))
if __name__=='__main__':main()
