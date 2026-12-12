"""OHLC-only protected-swing experiment on saved nested-range candidate audit."""
from pathlib import Path
import pandas as pd
from dataclasses import dataclass
ROOT=Path(__file__).resolve().parent; HOME=ROOT.parent; E=1e-7
@dataclass(frozen=True)
class Bar:
 t:str; o:float; h:float; l:float; c:float

def ledger(bars,k):
 p=[]; states=[]; direction=0; protected=None; broken=None; bt=None; used=set(); ix={b.t:i for i,b in enumerate(bars)}
 for i,b in enumerate(bars):
  j=i-k
  if j>=k:
   x=bars[j]; others=bars[j-k:j]+bars[j+1:i+1]
   hi=all(x.h>z.h+E for z in others);lo=all(x.l<z.l-E for z in others)
   if hi!=lo:
    s=1 if hi else -1; q=(s,x.t,x.h if hi else x.l,b.t)
    if p and p[-1][0]==s:
     if s*(q[2]-p[-1][2])>E:p[-1]=q
    else:p.append(q)
  if direction and direction*(b.c-protected[2])< -E:direction=0;protected=None;broken=None;bt=None
  events={}
  for s in (1,-1):
   hs=[x for x in p if x[0]==s and x[1]<b.t]
   if not hs:continue
   h=hs[-1];os=[x for x in p if x[0]==-s and x[1]<h[1]];ns=[x for x in p if x[0]==-s and h[1]<x[1]<b.t]
   if not os or not ns:continue
   origin=os[-1];pull=ns[-1];seg=bars[ix[h[1]]+1:i+1]
   if not seg:continue
   extreme=min(s*(z.l if s==1 else z.h) for z in seg)
   if s*(pull[2]-origin[2])<=E or extreme<=s*origin[2]+E or s*(b.c-h[2])<=E:continue
   token=(s,h[1],pull[1]);fresh=token not in used
   if fresh:
    used.add(token);events[s]=(origin,h,pull)
    if direction==0 or (direction==s and s*(pull[2]-protected[2])>E):direction=s;protected=pull;broken=h;bt=b.t
  states.append((direction,protected,events,broken,bt,tuple(p)))
 return states

def range_ok(r,bars,i,s,pull,imp):
 b=bars[i]
 for stem,ev in [('range_','fail_evidence'),('price_range_','parent_evidence')]:
  state=r[stem+'state'];evidence=r[ev]
  if state=='OFF' or evidence in ('EXTERNAL','FIRST_RECLAIM','RETEST_RECLAIM'):continue
  if state=='BUILD' or pd.isna(r[stem+'low']) or pd.isna(r[stem+'high']):return False
  edge=r[stem+('high' if s==1 else 'low')]
  if s*(b.c-edge)<=E:return False
  start=max(str(r.get(stem+'low_time','')),str(r.get(stem+'high_time','')))
  br=max((z.t for z in bars[:i] if z.t>=start and s*(z.c-edge)<=E),default='')
  seg=[z for z in bars[:i+1] if imp[1]<z.t<=pull[1]]
  if not (br and imp[1]>br and pull[1]>imp[1] and seg and all(s*((z.l if s==1 else z.h)-edge)>E for z in seg)):return False
 return True

def evaluate(bars,rows):
 ix={b.t:i for i,b in enumerate(bars)};ls={k:ledger(bars,k) for k in (1,2,3)};out=[]
 for r in rows:
  i=ix[r['time']];b=bars[i];s=1 if r['side']=='BUY' else -1;v={}
  ok=bool(r['body_ok'] and r['signed_extension']<=210+E and not r['opposing_ladder'] and r['decision']!='PENDING_PROBE' and 0<r['risk']<=25+E)
  for k,st in ls.items():
   d,prot,events,_,_,_=st[i];prev=st[i-1];pdir=prev[0];seq=events.get(s);v[f'dir{k}']=d;v[f'protected{k}']=prot[2] if prot else None;v[f'protected_time{k}']=prot[1] if prot else ''
   same=bool(seq and seq[1][1]<r['structure_reference'] and seq[1][1]<r['pullback_extreme_time'] and s*(r['pullback_extreme']-seq[0][2])>E)
   hierarchy=pdir in (0,s) or (prev[1] is not None and s*(b.c-prev[1][2])>E)
   clear=bool(same and range_ok(r,bars,i,s,seq[2],seq[1]))
   v[f'fresh{k}']=bool(ok and same and hierarchy and clear)
   v[f'continuation{k}']=bool(v[f'fresh{k}'] and pdir==s and prev[1] and s*(seq[2][2]-prev[1][2])>E)
   v[f'origin{k}']=seq[0][1] if seq else '';v[f'impulse{k}']=seq[1][1] if seq else '';v[f'pull{k}']=seq[2][1] if seq else ''
   # Post-breakout pullback: independent confirmed BOS occurred before reference.
   olddir,oldprot,_,oldbroken,oldbt,oldp=prev
   post=False;room=None
   if ok and olddir==s and oldbroken and oldbt<r['structure_reference'] and oldbt<r['pullback_extreme_time'] and s*(r['pullback_extreme']-oldbroken[2])>E:
    seg=bars[ix[oldbt]+1:i+1];edge=oldbroken[2]
    # close back through the breakout level cancels this episode.
    intact=all(s*(x.c-edge)>E for x in seg)
    hs=[x for x in oldp if x[0]==s and oldbt<=x[1]<r['structure_reference']];ps=[x for x in oldp if x[0]==-s and oldbt<x[1]<b.t]
    if intact and hs and ps and hs[-1][1]<ps[-1][1] and s*(ps[-1][2]-edge)>E and s*(r['pullback_extreme']-oldprot[2])>E:
     room=s*(hs[-1][2]-b.c)
     post=range_ok(r,bars,i,s,ps[-1],hs[-1]) and (s*(b.c-hs[-1][2])>E or room>=r['risk']-E)
   v[f'post{k}']=bool(post);v[f'post2r{k}']=bool(post and (room<0 or room>=2*r['risk']-E))
   v[f'opposed{k}']=bool(d==-s and not r['local_bos'] and not r['local_progress'] and not r['local_sequence'] and r['fail_evidence']=='INTERNAL' and r['parent_evidence']=='INTERNAL')
  out.append(dict(date=r['date'],time=r['time'],side=r['side'],**v))
 return out

def main():
 raw=pd.read_csv(HOME/'sequence_research/raw.csv');raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];a=pd.read_csv(HOME/'range_ownership/audit.csv');res=[];checks=[]
 for day,g in raw[raw.date.isin(a.date)].groupby('date'):
  g=g[g.t.between('09:15','15:29')].sort_values('t');bars=[Bar(x.t,x.open,x.high,x.low,x.close) for x in g.itertuples()];assert len(bars)==375
  rows=a[a.date==day].to_dict('records');full=evaluate(bars,rows);res.extend(full)
  keys=['fresh1','fresh2','fresh3','continuation1','continuation2','continuation3','opposed1','opposed2','opposed3','post1','post2','post3','post2r1','post2r2','post2r3'];sig=lambda rr:[(x['time'],x['side'],*(x[k] for k in keys)) for x in rr]
  ncheck=0
  for n in (90,180,300):
   small=[x for x in rows if x['time']<=bars[n-1].t];ncheck+=sig(evaluate(bars[:n],small))==sig([x for x in full if x['time']<=bars[n-1].t])
  mirrored=[]
  for r in rows:
   z=dict(r);z['side']='BUY' if r['side']=='SELL' else 'SELL';z['pullback_extreme']=-r['pullback_extreme']
   for stem in ('range_','price_range_'):
    z[stem+'low']=-r[stem+'high'];z[stem+'high']=-r[stem+'low'];z[stem+'low_time']=r[stem+'high_time'];z[stem+'high_time']=r[stem+'low_time']
   mirrored.append(z)
  m=evaluate([Bar(b.t,-b.o,-b.l,-b.h,-b.c) for b in bars],mirrored)
  for x in m:x['side']='BUY' if x['side']=='SELL' else 'SELL'
  checks.append(dict(date=day,prefix=ncheck,mirror=sig(m)==sig(full)))
 d=a.merge(pd.DataFrame(res),on=['date','time','side'],validate='one_to_one');base=d.accept_nested
 variants={'nested_baseline':base,'fresh_1':base|d.fresh1,'fresh_2':base|d.fresh2,'fresh_3':base|d.fresh3,'agree_2_of_3':base|(d[['fresh1','fresh2','fresh3']].sum(axis=1)>=2),'all_3':base|(d.fresh1&d.fresh2&d.fresh3),'continuation_any':base|d.continuation1|d.continuation2|d.continuation3,'veto_all_opposed':base&~(d.opposed1&d.opposed2&d.opposed3),'post_1':base|d.post1,'post_2':base|d.post2,'post_3':base|d.post3,'post_agree':base|(d[['post1','post2','post3']].sum(axis=1)>=2),'post_2r_any':base|d.post2r1|d.post2r2|d.post2r3}
 side=d.side.map({'BUY':1,'SELL':-1});hier=(d.fresh1&(d.dir2!=-side)&(d.dir3!=-side))|(d.fresh2&(d.dir3!=-side))|d.fresh3
 posthier=(d.post1&(d.dir2!=-side)&(d.dir3!=-side))|(d.post2&(d.dir3!=-side))|d.post3
 variants.update(hierarchy=base|hier,hierarchy_with_post=base|hier|posthier)
 overall=[];monthly=[];daily=[];changes=[]
 def met(g):return dict(signals=len(g),weak=int((g.mfe<20).sum()),mfe50=int((g.mfe>=50).sum()),mfe70=int((g.mfe>=70).sum()),mfe100=int((g.mfe>=100).sum()),late70=int((g.one_minute_late_mfe>=70).sum()),days70=g[g.mfe>=70].date.nunique(),dayslate70=g[g.one_minute_late_mfe>=70].date.nunique(),frozen_matches=int(g.frozen.sum()),frozen70=int((g.frozen&(g.mfe>=70)).sum()))
 for name,mask in variants.items():
  d['trial_'+name]=mask;overall.append(dict(variant=name,**met(d[mask])))
  for month,g in d.groupby('month'):monthly.append(dict(variant=name,month=month,sessions=g.date.nunique(),**met(g[mask.loc[g.index]])))
  for day,g in d.groupby('date'):daily.append(dict(variant=name,date=day,**met(g[mask.loc[g.index]])))
  x=d[mask!=base].copy();x['variant']=name;x['change']=mask.loc[x.index].map({True:'ADD',False:'REMOVE'});changes.append(x)
 for name,x in [('audit',d),('overall',pd.DataFrame(overall)),('monthly',pd.DataFrame(monthly)),('daily',pd.DataFrame(daily)),('changes',pd.concat(changes,ignore_index=True)),('checks',pd.DataFrame(checks))]:x.to_csv(ROOT/(name+'.csv'),index=False)
 d[variants['hierarchy']].to_csv(ROOT/'hierarchy_entries.csv',index=False);d[variants['hierarchy']&~base].to_csv(ROOT/'hierarchy_additions.csv',index=False);print(pd.DataFrame(overall).to_string(index=False));print(pd.DataFrame(monthly).query('month=="2026-09"').to_string(index=False));print(pd.DataFrame(checks).sum(numeric_only=True));print(d[(d.fresh1|d.fresh2|d.fresh3)&~base][['date','time','side','risk','mfe','mae','one_minute_late_mfe','fresh1','fresh2','fresh3','continuation1','continuation2','continuation3','price_range_decision']].to_string(index=False))
if __name__=='__main__':main()
