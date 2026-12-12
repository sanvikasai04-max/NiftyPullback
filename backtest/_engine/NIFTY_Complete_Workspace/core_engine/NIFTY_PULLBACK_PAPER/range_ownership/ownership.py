"""Causal range ownership experiment; uses archived scanner, not exact 270 engine."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'sequence_research'))
import sequence as seqmod
from sequence import *
ROOT=Path(__file__).resolve().parent

def lifecycle(bars,lo,hi,start,scale):
    sw=LocalSwings(bars[0]) if scale=='local' else SwingTracker(bars[0]); side=0; br=''
    for j,b in enumerate(bars):
        if j:sw.step(b)
        if b.t<start:continue
        d=1 if b.c>hi+E else -1 if b.c<lo-E else 0
        if d!=side:side=d;br=b.t if d else ''
        if not d:continue
        edge=hi if d==1 else lo
        piv=sw.pivots if scale=='local' else [(s,x.t,x.h if s==1 else x.l,ct) for s,x,ct in sw.pivots]
        p=[x for x in piv if x[1]>=br and x[3]<=b.t]
        pulls=[x for x in p if x[0]==-d]
        if not pulls:continue
        pull=pulls[-1];imps=[x for x in p if x[0]==d and x[1]<pull[1]]
        if not imps:continue
        imp=imps[-1];retr=[x for x in bars[:j+1] if imp[1]<x.t<=pull[1]]
        if not retr or any(d*((x.l if d==1 else x.h)-edge)<=E for x in retr):continue
        if d*(b.c-imp[2])>E:return b.t
    return ''

def range_retirement(r,b,bars,events,stem,scale,active=False):
    if r.get(stem+'state','OFF') in ('OFF','BUILD'):return ''
    lo=r.get(stem+'low');hi=r.get(stem+'high')
    if lo is None or hi is None:return ''
    start=next((ev['time'] for ev in events if ev['time']<=b.t and ev['state']!='BUILD' and abs(ev.get('low',ev.get('range_low'))-lo)<E and abs(ev.get('high',ev.get('range_high'))-hi)<E),None)
    if start is None:return ''
    if active:
        if lo-E<=b.c<=hi+E:return ''
        # Last return inside, or last close on opposite side, invalidates the old external episode.
        d=1 if b.c>hi+E else -1;edge=hi if d==1 else lo
        start=max([x.t for x in bars if x.t>=start and d*(x.c-edge)<=E],default=start)
    return lifecycle(bars,lo,hi,start,scale)

def owns_nested(r,s,fail,parent,md,ld,major_seq):
    fresh={'FIRST_RECLAIM','RETEST_RECLAIM','EXTERNAL'}
    if md!=s or ld!=s or not major_seq:return False
    if fail in fresh and parent=='STALE_RECLAIM': inner='range_';outer='price_range_'
    elif parent in fresh and fail=='STALE_RECLAIM':inner='price_range_';outer='range_'
    else:return False
    il,ih=r.get(inner+'low'),r.get(inner+'high');ol,oh=r.get(outer+'low'),r.get(outer+'high')
    if any(x is None for x in [il,ih,ol,oh]):return False
    return ol<=il+E and ih<=oh+E and (il>ol+E or ih<oh-E)

src=Path(seqmod.__file__).read_text(); body=src[src.index('def run_day(bars):'):src.index('\ndef key(')]
needle='   out.append(dict(r,base=base,'
new='''   nested=direct and not fresh_range and owns_nested(r,s,fail,parent,md,ld,m)
   fl=range_retirement(r,b,bars[:i+1],fe,'range_','local');pl=range_retirement(r,b,bars[:i+1],pe,'price_range_','local')
   fm=range_retirement(r,b,bars[:i+1],fe,'range_','major');pm=range_retirement(r,b,bars[:i+1],pe,'price_range_','major')
   fresh_reclaim=any(x in ('FIRST_RECLAIM','RETEST_RECLAIM') for x in (fail,parent))
   h2=md==s or (md==0 and (m or stairs)) or (md==-s and (major_break or fresh_reclaim))
   def qualifies(f,p):
    return ok and l and h2 and not ispending and (fc and fail!='STALE_RECLAIM' or bool(f)) and (pc and parent!='STALE_RECLAIM' or bool(p))
   owned_local=qualifies(fl,pl);owned_major=qualifies(fm,pm)
   al=range_retirement(r,b,bars[:i+1],fe,'range_','local',True);bl=range_retirement(r,b,bars[:i+1],pe,'price_range_','local',True)
   am=range_retirement(r,b,bars[:i+1],fe,'range_','major',True);bm=range_retirement(r,b,bars[:i+1],pe,'price_range_','major',True)
   def role(ret,stem,allow_reversal):
    if not ret:return False
    lo=r.get(stem+'low');hi=r.get(stem+'high');edge=hi if s==1 else lo;opposite=lo if s==1 else hi
    # Continuing outside the range is valid. Trading back toward it must have an independent major sequence and room.
    return s*(b.c-edge)>E or (allow_reversal and m and ld==s and md in (0,s) and s*(opposite-b.c)>=risk-E)
   def activequal(f,p,allow_reversal):
    return ok and l and h2 and not ispending and (fc and fail!='STALE_RECLAIM' or role(f,'range_',allow_reversal)) and (pc and parent!='STALE_RECLAIM' or role(p,'price_range_',allow_reversal))
   active_local=activequal(al,bl,False);active_major=activequal(am,bm,False)
   active_local_reversal=activequal(al,bl,True);active_major_reversal=activequal(am,bm,True)
   out.append(dict(r,active_local=active_local,active_major=active_major,active_local_reversal=active_local_reversal,active_major_reversal=active_major_reversal,active_fail_local=al,active_parent_local=bl,active_fail_major=am,active_parent_major=bm,nested=nested,owned_local=owned_local,owned_major=owned_major,fail_retire_local=fl,parent_retire_local=pl,fail_retire_major=fm,parent_retire_major=pm,base=base,'''
assert needle in body
exec(body.replace(needle,new),globals())

def signature(rows,mirror=False):
 return [(x['time'],('SELL' if x['side']=='BUY' else 'BUY') if mirror else x['side'],x['reference'],*[x[k] for k in ('base','opening','fresh_direct','pending','nested','owned_local','owned_major','fail_retire_local','parent_retire_local','fail_retire_major','parent_retire_major','active_local','active_major','active_local_reversal','active_major_reversal','active_fail_local','active_parent_local','active_fail_major','active_parent_major')]) for x in rows]

def main():
 raw=pd.read_csv(ROOT.parent/'sequence_research/raw.csv');raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];raw=raw[raw.t.between('09:15','15:29')]
 frozen_path=ROOT.parent/'oct_nov_completion/final_entries.csv'
 if not frozen_path.exists():frozen_path=ROOT.parent/'sequence_research/frozen_270_entries.csv'
 frozen=pd.read_csv(frozen_path); days=set(frozen.date)|set(raw[raw.date.str.startswith('2026-09')].date)
 out=[];checks=[];expected=pd.date_range('2000-01-01 09:15','2000-01-01 15:29',freq='min').strftime('%H:%M').tolist()
 for day,g in raw[raw.date.isin(days)].groupby('date'):
  g=g.sort_values('t');assert g.t.tolist()==expected,day
  bars=[Bar(x.t,x.open,x.high,x.low,x.close) for x in g.itertuples()];a=run_day(bars)
  out.extend(dict(date=day,**calc(bars,r)) for r in a if r['time']<'15:10')
  mir=signature(a)==signature(run_day([Bar(b.t,-b.o,-b.l,-b.h,-b.c) for b in bars]),True)
  pref=sum(signature(run_day(bars[:n]))==signature([r for r in a if r['time']<=bars[n-1].t]) for n in (90,180,300))
  checks.append(dict(date=day,mirror=mir,prefix_pass=pref,prefix_total=3));print(day,len(a),mir,pref,flush=True)
 d=pd.DataFrame(out);d['month']=d.date.str[:7];ks=['date','time','side'];d['frozen']=d.set_index(ks).index.isin(frozen.set_index(ks).index)
 base=d.base|d.opening|d.fresh_direct|d.pending
 variants={'archive':d.base,'previous_fresh_combined':base,'nested':base|d.nested,'local_retirement':base|d.owned_local,'major_retirement':base|d.owned_major,'nested_local':base|d.nested|d.owned_local,'nested_major':base|d.nested|d.owned_major,'active_local':base|d.nested|d.active_local,'active_major':base|d.nested|d.active_major,'active_local_reversal':base|d.nested|d.active_local_reversal,'active_major_reversal':base|d.nested|d.active_major_reversal}
 daily=[];monthly=[];changes=[];total=[]
 def metrics(g):return dict(signals=len(g),weak=int((g.mfe<20).sum()),mfe50=int((g.mfe>=50).sum()),mfe70=int((g.mfe>=70).sum()),mfe100=int((g.mfe>=100).sum()),late70=int((g.one_minute_late_mfe>=70).sum()),days70=g[g.mfe>=70].date.nunique(),dayslate70=g[g.one_minute_late_mfe>=70].date.nunique(),frozen_matches=int(g.frozen.sum()),frozen70=int((g.frozen&(g.mfe>=70)).sum()))
 for name,mask in variants.items():
  d['accept_'+name]=mask;total.append(dict(variant=name,**metrics(d[mask])))
  for month,g in d.groupby('month'):monthly.append(dict(variant=name,month=month,sessions=g.date.nunique(),**metrics(g[mask.loc[g.index]])))
  for day,g in d.groupby('date'):daily.append(dict(variant=name,date=day,**metrics(g[mask.loc[g.index]])))
  z=d[mask&~base].copy();z['variant']=name;changes.append(z)
 for name,x in [('audit',d),('checks',pd.DataFrame(checks)),('overall',pd.DataFrame(total)),('monthly',pd.DataFrame(monthly)),('daily',pd.DataFrame(daily)),('changes',pd.concat(changes,ignore_index=True)),('nested_major_entries',d[variants['nested_major']])]:x.to_csv(ROOT/(name+'.csv'),index=False)
 print(pd.DataFrame(total).to_string(index=False));print(pd.DataFrame(monthly).to_string(index=False));print('CHECKS',pd.DataFrame(checks).sum(numeric_only=True).to_dict());print('ADDITIONS\n',d[(variants['nested_local']|variants['nested_major'])&~base][['date','time','side','risk','mfe','mae','one_minute_late_mfe','nested','owned_local','owned_major','fail_evidence','parent_evidence','fail_retire_local','parent_retire_local','fail_retire_major','parent_retire_major']].to_string(index=False))
if __name__=='__main__':main()
