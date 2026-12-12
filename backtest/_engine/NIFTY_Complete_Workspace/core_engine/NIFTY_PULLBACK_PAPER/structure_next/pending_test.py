"""One-candle shadow pending-reference recovery; base scanner state untouched."""
import sys
from pathlib import Path
import pandas as pd
from run import Bar,E,stop,hit,calc,scan,apply_location,range_gate,Failure,gate,run
from pullback_engine import Lane,Structure
ROOT=Path(__file__).parent

def probes(bars):
 lanes=[Lane(1,bars[0]),Lane(-1,bars[0])];st=Structure(bars[0]);pending={};rows=[];events=[]
 for b in bars[1:]:
  candidates=[];proposed=[];new={}
  for lane in lanes:
   s=lane.s;o,h,l,c=b.transform(s);side='BUY' if s==1 else 'SELL'
   if s in pending:
    a=dict(pending[s]);body=c-o;span=h-l
    if span>E and 0<body<=25+E and body/span>=.60-E and (h-c)/span<=.25+E and c>s*a['breakout']+E:
     a.update(time=b.t,close=b.c,body=round(body,2),body_pct=round(100*body/span,2),body_ok=True);proposed.append(a)
   # Snapshot original pullback before the archived lane consumes the unclean break.
   snap=None
   if lane.ref is not None:
    snap=dict(side=side,reference=lane.ref.t,ref_high=lane.ref.h,ref_low=lane.ref.l,breakout=s*h,breakout_source=b.t,anchor=lane.anchor.t,structure_reference=lane.structure_ref or lane.ref.t,pullback_extreme=s*lane.pull_ext,pullback_extreme_time=lane.pull_ext_t)
   a,es=lane.step(b)
   if a:candidates.append(a)
   for ev,ref in es:
    events.append(dict(time=b.t,side=side,event=ev,reference=ref))
    if ev=='UNCLEAN_BREAK' and snap is not None:new[s]=snap
  normal=st.step(b,candidates);rows.extend(normal);normal_sides={r['side'] for r in normal}
  for a in proposed:
   if a['side'] in normal_sides:continue
   s=1 if a['side']=='BUY' else -1;ev=st.local.evidence(a,b);a.update(ev);a.update(signed_extension=round(s*(b.c-bars[0].o),2),decision='PENDING_PROBE',entry_decision='PENDING_PROBE',structure='PENDING_PROBE',direction_after=st.direction,qualification='PENDING_PROBE');rows.append(a)
  pending=new
 return rows,events

def run_pending(bars):
 rows,events=probes(bars);base=apply_location(rows,210);a0,_=range_gate(bars,base,structural_release=True,lane_events=events);first=next((a for a in a0 if a['price_range_decision']=='STRUCTURE_PASS'),None);lookup={b.t:i for i,b in enumerate(bars)};failure=None
 if first:
  i=lookup[first['time']];s=1 if first['side']=='BUY' else -1;sl=stop(bars,i,s);h=next((b for b in bars[i+1:] if hit(b,sl,s)),None)
  if h:failure=Failure(first['time'],h.t,first['side'])
 z,_=gate(bars,base,failure) if failure else ([dict(a,reentry_decision=a['entry_decision'],range_state='OFF',range_low=None,range_high=None,range_low_time='',range_high_time='',range_break_time='') for a in base],[])
 out,_=range_gate(bars,z,structural_release=True,lane_events=events)
 for a in out:
  s=1 if a['side']=='BUY' else -1
  a['probe_pass']=a['decision']=='PENDING_PROBE' and a['local_bos'] and a['local_progress'] and not a['opposing_ladder'] and a['direction_after'] in (0,s) and a['range_state']=='OFF' and a['price_range_state']=='OFF' and a['signed_extension']<=210+E
 return out

def main():
 raw=pd.read_csv(sys.argv[1]);raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];raw=raw[raw.t.between('09:15','15:29')];f=pd.read_csv(sys.argv[2]);days=set(f.date)|set(raw[raw.date.str.startswith('2026-09')].date);rr=[];checks=[];expected=pd.date_range('2000-01-01 09:15','2000-01-01 15:29',freq='min').strftime('%H:%M').tolist();k=lambda a:[(r['time'],r['side'],r['reference'],r['price_range_decision'],r['probe_pass']) for r in a]
 for day,g in raw[raw.date.isin(days)].groupby('date'):
  g=g.sort_values('t');
  if g.t.tolist()!=expected:continue
  bars=[Bar(x.t,x.open,x.high,x.low,x.close) for x in g.itertuples()];r=run_pending(bars);old=run(bars);old_key=lambda x:[(a['time'],a['side'],a['reference'],a['price_range_decision']) for a in x if a['decision']!='PENDING_PROBE'];assert old_key(r)==old_key(old),day
  rr.extend(dict(date=day,**calc(bars,a)) for a in r if a['decision']=='PENDING_PROBE' and a['time']<'15:10')
  mir=[dict(a,side='BUY' if a['side']=='SELL' else 'SELL') for a in run_pending([Bar(b.t,-b.o,-b.l,-b.h,-b.c) for b in bars])];n=sum(k(run_pending(bars[:i]))==k([a for a in r if a['time']<=bars[i-1].t]) for i in (90,180,300));checks.append(dict(date=day,mirror=k(r)==k(mir),prefix_pass=n,base_unchanged=True))
 d=pd.DataFrame(rr);d['frozen']=d.set_index(['date','time','side']).index.isin(f.set_index(['date','time','side']).index);d.to_csv(ROOT/'pending_audit.csv',index=False);a=d[d.probe_pass];a[['date','time','side','reference','entry','sl','risk','mfe','mae','one_minute_late_mfe','frozen']].to_csv(ROOT/'pending_entries.csv',index=False);pd.DataFrame(checks).to_csv(ROOT/'pending_checks.csv',index=False);print('probes',len(d),'pass',len(a),'70+',sum(a.mfe>=70),'weak',sum(a.mfe<20),'frozen',sum(a.frozen));print(a[['date','time','side','risk','mfe','mae','one_minute_late_mfe','frozen']].to_string(index=False));print(pd.DataFrame(checks).sum(numeric_only=True))
if __name__=='__main__':main()
