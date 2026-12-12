"""Research-only: independent structural qualification over archived scanner.
All decisions are based on completed candles, not frozen outputs or outcomes.
"""
import sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'structure_next'))
from run import Bar,E,stop,hit,calc,apply_location,range_gate,Failure,gate
from pullback_engine import SwingTracker,LocalSwings
from pending_test import probes

def raw_audit(bars):
 rows,events=probes(bars);base=apply_location(rows,210)
 a0,_=range_gate(bars,base,structural_release=True,lane_events=events)
 first=next((a for a in a0 if a['price_range_decision']=='STRUCTURE_PASS'),None)
 ix={b.t:i for i,b in enumerate(bars)};failure=None
 if first:
  i=ix[first['time']];s=1 if first['side']=='BUY' else -1;sl=stop(bars,i,s)
  h=next((b for b in bars[i+1:] if hit(b,sl,s)),None)
  if h:failure=Failure(first['time'],h.t,first['side'])
 z,fe=gate(bars,base,failure) if failure else ([dict(a,reentry_decision=a['entry_decision'],range_state='OFF',range_low=None,range_high=None,range_low_time='',range_high_time='',range_break_time='') for a in base],[])
 out,pe=range_gate(bars,z,structural_release=True,lane_events=events)
 return out,fe,pe

def seq(p,b,r):
 s=1 if r['side']=='BUY' else -1
 pre=[x for x in p if x[1]<b.t and x[3]<=b.t]
 trend=[x for x in pre if x[0]==s and x[1]<r['structure_reference']]
 if not trend:return False,False,None
 h=trend[-1];old=[x for x in pre if x[0]==-s and x[1]<h[1]];newer=[x for x in pre if x[0]==-s and h[1]<x[1]<b.t]
 if not old or not newer:return False,False,None
 l=newer[-1];prior=old[-1]
 fresh=h[1]<r['structure_reference'] and h[1]<r['pullback_extreme_time']<b.t
 intact=s*(r['pullback_extreme']-prior[2])>E and s*(l[2]-prior[2])>E and s*(b.c-h[2])>E
 staircase=len(trend)>=2 and s*(h[2]-trend[-2][2])>E
 return bool(fresh and intact),staircase,l

def direction(p,b):
 h=[x for x in p if x[0]==1];l=[x for x in p if x[0]==-1]
 if min(len(h),len(l))<2:return 0
 if h[-1][2]>h[-2][2]+E and l[-1][2]>l[-2][2]+E and b.c>l[-1][2]+E:return 1
 if h[-1][2]<h[-2][2]-E and l[-1][2]<l[-2][2]-E and b.c<h[-1][2]-E:return -1
 return 0

def range_evidence(r,b,bars,events,stem,s,p):
 state=r.get(stem+'state','OFF')
 if state=='OFF':return 'CLEAR',True
 if state=='BUILD':return 'BUILD',False
 lo=r.get(stem+'low');hi=r.get(stem+'high')
 if lo is None or hi is None:return 'UNKNOWN',False
 start=next((e['time'] for e in events if e['time']<=b.t and e['state']!='BUILD' and abs(e.get('low',e.get('range_low'))-lo)<E and abs(e.get('high',e.get('range_high'))-hi)<E),None)
 if start is None:return 'UNKNOWN',False
 boundary=hi if s==1 else lo;opp=lo if s==1 else hi;bs=[x for x in bars if start<=x.t<=b.t]
 if s*(b.c-boundary)>E:
  last_in=max([x.t for x in bs if s*(x.c-boundary)<=E],default='')
  br=next((x.t for x in bs if x.t>last_in and s*(x.c-boundary)>E),None)
  if br and p and r['structure_reference']>br and p[1]>br and s*(r['pullback_extreme']-boundary)>E:return 'EXTERNAL',True
  return 'WAIT_EXTERNAL',False
 swept=[x for x in bs if s*(x.c-opp)<-E]
 if swept and s*(b.c-opp)>E and s*(b.c-boundary)<-E:
  last=swept[-1];prev_inside=max([x.t for x in bs if x.t<last.t and s*(x.c-opp)>=-E],default='')
  sweep=[x for x in bs if prev_inside<x.t<=last.t]
  first=next((x.t for x in bs if x.t>last.t and s*(x.c-opp)>E),None)
  depth=s*opp-min(s*(x.l if s==1 else x.h) for x in sweep);room=s*(boundary-b.c);risk=s*(b.c-stop(bars,len(bars)-1,s))
  if p and p[1]>sweep[0].t and depth>=risk-E and room>=risk-E and (b.t==first or p[1]>=first):
   # A subsequent reclaim must actually retest the reclaimed boundary.
   retest=next((x for x in bs if x.t==p[1]),None)
   if b.t==first:return 'FIRST_RECLAIM',True
   if retest and s*((retest.l if s==1 else retest.h)-opp)<=E:return 'RETEST_RECLAIM',True
   return 'STALE_RECLAIM',True
 return 'INTERNAL',False

def run_day(bars):
 audit,fe,pe=raw_audit(bars);by={}
 for r in audit:by.setdefault(r['time'],[]).append(r)
 local=LocalSwings(bars[0]);major=SwingTracker(bars[0]);out=[];env=None;retired=set()
 for i,b in enumerate(bars[1:],1):
  local.step(b);major.step(b)
  # A nested four-pivot local envelope becomes observable only after the fourth pivot confirms.
  if env and (b.c>env[1]+E or b.c<env[0]-E):retired.add(env[2]);env=None
  if env is None and len(local.pivots)>=4:
   a,c,d,e=local.pivots[-4:];lo,hi=sorted((a[2],c[2]));key0=(a[1],c[1]);
   if key0 not in retired and lo+E<d[2]<hi-E and lo+E<e[2]<hi-E and all(lo-E<=x.c<=hi+E for x in bars[:i+1] if x.t>=c[1]):env=(lo,hi,key0)
  pp=[(s,x.t,x.h if s==1 else x.l,ct) for s,x,ct in major.pivots];md=direction(pp,b);ld=direction(local.pivots,b)
  for r in by.get(b.t,[]):
   s=1 if r['side']=='BUY' else -1;l,stairs,p=seq(local.pivots,b,r);m,ms,mp=seq(pp,b,r)
   fail,fc=range_evidence(r,b,bars[:i+1],fe,'range_',s,p);parent,pc=range_evidence(r,b,bars[:i+1],pe,'price_range_',s,p);clear=fc and pc;reclaim=any('RECLAIM' in x for x in (fail,parent)); fresh_range=not any(x=='STALE_RECLAIM' for x in (fail,parent))
   piv=[x for x in pp if x[0]==s and x[1]<b.t];major_break=bool(piv and s*(b.c-piv[-1][2])>E)
   hierarchy=md==s or (md==0 and (m or stairs)) or (md==-s and (major_break or reclaim))
   ok=r['body_ok'] and r['signed_extension']<=210+E and not r['opposing_ladder'];ispending=r['decision']=='PENDING_PROBE';base=r['price_range_decision']=='STRUCTURE_PASS'
   opening=ok and not ispending and r['structure']=='OPENING_REVERSAL' and r['local_bos'] and r['local_progress'] and not r['overlapping_swings'] and r['range_state']=='OFF' and r['price_range_state']=='OFF'
   direct=ok and l and clear and hierarchy and not ispending;strict=direct and (m or md==s or reclaim)
   pending_old=ispending and r['local_bos'] and r['local_progress'] and not r['opposing_ladder'] and r['direction_after'] in (0,s) and r['range_state']=='OFF' and r['price_range_state']=='OFF' and r['signed_extension']<=210+E
   pending=pending_old and l and hierarchy
   local_box=env is not None and env[0]+E<b.c<env[1]-E
   # Veto only actual independently observed compression, with no local sequence or real sweep.
   box_veto=local_box and not l and not reclaim and not r['local_bos']
   box_strict=box_veto and not r['local_progress']
   box_room=s*((env[1] if s==1 else env[0])-b.c) if local_box else None
   risk=s*(b.c-stop(bars,i,s))
   room_veto=box_strict and box_room<risk-E
   room2_veto=box_strict and box_room<2*risk-E
   fresh_direct=direct and fresh_range; fresh_strict=strict and fresh_range
   veto=base and md==-s and ld==-s and not r['local_bos'] and not r['local_progress'] and not l and not clear
   out.append(dict(r,base=base,opening=opening,local_sequence=l,staircase=stairs,major_sequence=m,major_dir=md,local_dir=ld,major_break=major_break,fail_evidence=fail,parent_evidence=parent,direct=direct,strict=strict,pending_old=pending_old,pending=pending,veto=veto,local_box=local_box,box_veto=box_veto,box_strict=box_strict,fresh_direct=fresh_direct,fresh_strict=fresh_strict,box_room=box_room,room_veto=room_veto,room2_veto=room2_veto,box_low=env[0] if local_box else None,box_high=env[1] if local_box else None))
 return out

def key(rows,mirror=False):
 return [(r['time'],('SELL' if r['side']=='BUY' else 'BUY') if mirror else r['side'],r['reference'],r['base'],r['opening'],r['direct'],r['strict'],r['pending'],r['veto'],r['fail_evidence'],r['parent_evidence'],r['box_veto'],r['box_strict'],r['fresh_direct'],r['fresh_strict'],r['room_veto'],r['room2_veto']) for r in rows]

def main():
 raw=pd.read_csv(sys.argv[1]);raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];raw=raw[raw.t.between('09:15','15:29')];f=pd.read_csv(sys.argv[2]);days=set(f.date)|set(raw[raw.date.str.startswith('2026-09')].date);rr=[];checks=[];expected=pd.date_range('2000-01-01 09:15','2000-01-01 15:29',freq='min').strftime('%H:%M').tolist()
 for day,g in raw[raw.date.isin(days)].groupby('date'):
  g=g.sort_values('t')
  if g.t.tolist()!=expected:continue
  bars=[Bar(x.t,x.open,x.high,x.low,x.close) for x in g.itertuples()];a=run_day(bars);rr.extend(dict(date=day,**calc(bars,r)) for r in a if r['time']<'15:10')
  mirror=key(a)==key(run_day([Bar(b.t,-b.o,-b.l,-b.h,-b.c) for b in bars]),True);pref=sum(key(run_day(bars[:n]))==key([r for r in a if r['time']<=bars[n-1].t]) for n in (90,180,300));checks.append(dict(date=day,mirror=mirror,prefix_pass=pref,prefix_total=3))
 d=pd.DataFrame(rr);d['month']=d.date.str[:7];ks=['date','time','side'];d['frozen']=d.set_index(ks).index.isin(f.set_index(ks).index)
 variants={'archive':d.base,'opening':d.base|d.opening,'sequence':d.base|d.opening|d.direct,'strict':d.base|d.opening|d.strict,'pending_old':d.base|d.opening|d.pending_old,'pending_refined':d.base|d.opening|d.pending,'combined':(d.base|d.opening|d.strict|d.pending)&~d.veto,'fresh_sequence':d.base|d.opening|d.fresh_direct,'fresh_combined':d.base|d.opening|d.fresh_direct|d.pending,'compression_only':d.base&~d.box_veto,'compression_strict':d.base&~d.box_strict,'fresh_with_compression':(d.base|d.opening|d.fresh_direct|d.pending)&~d.box_strict,'room_1r':d.base&~d.room_veto,'room_2r':d.base&~d.room2_veto,'fresh_room_1r':(d.base|d.opening|d.fresh_direct|d.pending)&~d.room_veto,'fresh_room_2r':(d.base|d.opening|d.fresh_direct|d.pending)&~d.room2_veto}
 metrics=[];daily=[];changes=[]
 for name,mask in variants.items():
  d['accept_'+name]=mask
  for month,g in d.groupby('month'):
   a=g[mask.loc[g.index]];metrics.append(dict(variant=name,month=month,sessions=g.date.nunique(),signals=len(a),weak=(a.mfe<20).sum(),mfe70=(a.mfe>=70).sum(),mfe100=(a.mfe>=100).sum(),late70=(a.one_minute_late_mfe>=70).sum(),days70=a[a.mfe>=70].date.nunique(),dayslate70=a[a.one_minute_late_mfe>=70].date.nunique(),frozen_matched=a.frozen.sum(),frozen70=(a.frozen&(a.mfe>=70)).sum()))
  for day,g in d.groupby('date'):
   a=g[mask.loc[g.index]];daily.append(dict(variant=name,date=day,signals=len(a),weak=(a.mfe<20).sum(),mfe70=(a.mfe>=70).sum(),mfe100=(a.mfe>=100).sum(),late70=(a.one_minute_late_mfe>=70).sum()))
  c=d[mask!=d.base].copy();c['variant']=name;c['change']=mask.loc[c.index].map({True:'ADD',False:'REMOVE'});changes.append(c)
 for name,x in [('audit',d),('monthly',pd.DataFrame(metrics)),('daily',pd.DataFrame(daily)),('changes',pd.concat(changes)),('checks',pd.DataFrame(checks))]:x.to_csv(ROOT/(name+'.csv'),index=False)
 print(pd.DataFrame(metrics).groupby('variant').sum(numeric_only=True).to_string());print(pd.DataFrame(metrics).query('month=="2026-09"').to_string(index=False));print(pd.DataFrame(checks).sum(numeric_only=True));print(d[(d.accept_combined!=d.base)][ks+['risk','mfe','mae','one_minute_late_mfe','parent_evidence','fail_evidence','direct','strict','pending','veto','frozen']].to_string(index=False))
if __name__=='__main__':main()
