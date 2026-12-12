"""OHLC-only continuation/range-event research, no outcome-based qualification.
Replays archived range events from raw bars. Uses saved candidate population for comparisons.
"""
from pathlib import Path
import sys, numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent; HOME=ROOT.parent
sys.path.insert(0,str(HOME/'ancestry_research'))
from research import ledger,metrics,KEY,E,SCALES
sys.path.insert(0,str(HOME/'sequence_research'))
import sequence as seq

def range_episode(r,stem,events,i,ix,hh,ll,cc,s,ref,pi,anc):
    state=r[stem+'state']; off=state=='OFF'; v=dict(freeze='',episode='',type='OFF' if off else 'UNVERIFIED',clear=off,strict=off,room=np.nan)
    if off or state=='BUILD':
        if not off:v['type']='BUILD'
        return v
    near=s*r[stem+('low' if s==1 else 'high')];far=s*r[stem+('high' if s==1 else 'low')]
    if not np.isfinite(near+far) or far<=near:return v
    v['room']=far-cc[i]
    ev=[x for x in events if ix[x['time']]<=i]
    match=lambda x: abs(s*x.get('low' if s==1 else 'high', x.get('range_low' if s==1 else 'range_high'))-near)<=E and abs(s*x.get('high' if s==1 else 'low', x.get('range_high' if s==1 else 'range_low'))-far)<=E
    # Parent ranges freeze on RANGE_CONFIRMED. Failed ranges freeze on RANGE_FROZEN,
    # or the first closing breakout during BUILD; the event stream exposes the exact instant.
    if stem=='price_range_':
        freezes=[x for x in ev if x['event']=='RANGE_CONFIRMED' and match(x)]
    else:
        freezes=[x for k,x in enumerate(ev) if match(x) and (x['event']=='RANGE_FROZEN' or (x['event'].startswith('RANGE_BREAK_') and k and ev[k-1]['state']=='BUILD'))]
    if not freezes:return v
    f=ix[freezes[-1]['time']];v['freeze']=freezes[-1]['time'];v['type']='INTERNAL'
    if not (0<=ref<i and 0<=pi<i and 0<=anc<ref):return v
    if cc[i]>far+E:
        inside=np.flatnonzero(cc[f:i+1]<=far+E); start=f+inside[-1]+1 if len(inside) else f
        v['episode']=next(t for t,j in ix.items() if j==start)
        good=bool(start<anc<ref and start<pi and ll[anc:i+1].min()>far+E)
        v['type']='EXTERNAL_FRESH' if good else 'EXTERNAL_WAIT';v['clear']=v['strict']=good;return v
    if cc[i]<=near+E:return v
    # Last contiguous closing sweep strictly AFTER freeze; no retrospective pre-freeze wick.
    below=np.flatnonzero(cc[f+1:i]<near-E)
    if not len(below):return v
    last=f+1+below[-1];first=last
    while first>f+1 and cc[first-1]<near-E:first-=1
    reclaimed=last+1;v['episode']=next(t for t,j in ix.items() if j==reclaimed)
    depth=near-ll[first:last+1].min();room=far-cc[i]
    # First actual reclaim or later fresh pullback that touches reclaimed near boundary
    # and remains above the original sweep extreme; no reuse of distant stale evidence.
    first_reclaim=i==reclaimed and ref>=first and pi>=first
    retest=reclaimed<ref and reclaimed<=pi<i and ll[pi]<=near+E and ll[pi]>ll[first:last+1].min()+E and np.min(cc[reclaimed:i])>=near-E
    good=bool((first_reclaim or retest) and depth>=r['risk']-E and room>=r['risk']-E)
    v['type']='FIRST_RECLAIM' if first_reclaim else 'FRESH_RETEST' if retest else 'STALE_RECLAIM'
    v['clear']=good;v['strict']=good and (first_reclaim or anc>=reclaimed)
    return v

def evaluate(g,rows):
    h,l,c=[g[x].to_numpy() for x in ('high','low','close')]; times=g.t.tolist();ix={t:i for i,t in enumerate(times)}
    bars=[seq.Bar(x.t,x.open,x.high,x.low,x.close) for x in g.itertuples()]; aud,fe,pe=seq.raw_audit(bars)
    keyed={(r['time'],r['side']):r for r in aud}; led={(s,k):ledger(h if s==1 else -l,l if s==1 else -h,s*c,k) for s in (1,-1) for k in SCALES}; out=[]; consumed={}
    for r in sorted(rows,key=lambda z:(z['time'],z['side'])):
        i=ix[r['time']];s=1 if r['side']=='BUY' else -1;hh=h if s==1 else -l;ll=l if s==1 else -h;cc=c*s; ref=ix.get(r['structure_reference'],-1);pi=ix.get(r['pullback_extreme_time'],-1);anc=ix.get(r['anchor'],-1)
        src=keyed.get((r['time'],r['side'])); same=bool(src and all(src[z]==r[z] for z in ('range_state','price_range_state','price_range_decision')))
        v={'source_state_match':same};eligible=bool(r['body_ok'] and abs(r['body'])<=25+E and 0<r['risk']<=25+E and r['signed_extension']<=210+E and r['decision']!='PENDING_PROBE' and 0<=anc<ref<i and anc<pi<i and cc[i]>s*r['breakout']+E)
        ranges=[range_episode(r,st,ev,i,ix,hh,ll,cc,s,ref,pi,anc) for st,ev in [('range_',fe),('price_range_',pe)]]
        for st,z in zip(('failed','parent'),ranges):v.update({st+'_'+k:x for k,x in z.items()})
        clear=all(z['clear'] for z in ranges) and same;strict=all(z['strict'] for z in ranges) and same
        v['exact_clear']=clear;v['exact_strict']=strict
        for k in SCALES:
            active,new=led[s,k][i];prior=led[s,k][i-1][0] if i else ();opp=led[-s,k][i][0];e=prior[-1] if prior else None
            owned=first=advanced=shallow=deep=opp_ok=fresh=counter=progressive_pull=progressive_impulse=anchor_close=False;bos='';stage='NO_PRIOR'
            if eligible and e:
                j=e['i'];bos=times[j];stage='OLD_REFERENCE';opp_ok=not opp or opp[-1]['i']<j
                if j<=anc<ref and j<pi:
                    # Scanner's fresh pullback, not the minimum of every intervening continuation.
                    actual=ll[ref:i].min();owned=bool(abs(actual-s*r['pullback_extreme'])<=E and actual>e['protect']+E and ll[i]>e['protect']+E and np.min(cc[j:i+1])>e['protect']+E)
                    if owned:
                        stage='OWNED'; advanced=hh[j:ref].max()>hh[j]+E;shallow=actual>e['level']+E;deep=actual<=e['level']+E and cc[i]>e['level']+E
                        # Count first structurally owned completed scanner pullback after BOS, including rejected ones.
                        token=(s,k,j);first=token not in consumed
                        prev=consumed.get(token);impulse=float(hh[j:ref].max());prior_pull=e['protect'] if first else prev[0];prior_impulse=hh[j] if first else prev[1]
                        progressive_pull=actual>prior_pull+E;progressive_impulse=impulse>prior_impulse+E
                        anchor_close=cc[i]>hh[anc:ref].max()+E
                        consumed[token]=(actual,impulse)
            if eligible and new and new['progress'] and new['j']<ref and new['j']<pi and abs(new['protect']-s*r['pullback_extreme'])<=E:
                fresh=True;opp_ok_new=not opp or opp[-1]['i']<new['i'];counter=bool(opp and not opp_ok_new and any(z['type'] in ('FIRST_RECLAIM','FRESH_RETEST') and z['clear'] for z in ranges))
            else:opp_ok_new=False
            v.update({f'owned{k}':owned,f'first{k}':first,f'advanced{k}':advanced,f'shallow{k}':shallow,f'deep{k}':deep,f'opp_ok{k}':opp_ok,f'fresh{k}':fresh,f'fresh_opp{k}':opp_ok_new,f'counter{k}':counter,f'progressive_pull{k}':progressive_pull,f'progressive_impulse{k}':progressive_impulse,f'anchor_close{k}':anchor_close,f'bos{k}':bos,f'stage{k}':stage})
        out.append({**{k:r[k] for k in KEY},**v})
    return pd.DataFrame(out).sort_values(KEY).reset_index(drop=True)

def main():
    a=pd.read_csv(HOME/'causal_pullback/features.csv',low_memory=False);anc=pd.read_csv(HOME/'ancestry_research/audit.csv',low_memory=False);a=a.merge(anc[KEY+['trial_two_scale_no_opposing_leg']],on=KEY,validate='one_to_one');target=pd.read_csv(HOME/'ancestry_research/target_137.csv');tarset=set(map(tuple,target[KEY].values));raw=pd.read_csv(HOME/'sequence_research/raw.csv');raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];raw=raw[raw.date.isin(a.date)&raw.t.between('09:15','15:29')];out=[];checks=[]
    for day,g in raw.groupby('date'):
        g=g.sort_values('t').reset_index(drop=True);rows=a[a.date==day].to_dict('records');f=evaluate(g,rows);out.append(f);p=0
        for n in (90,180,300):p+=int(evaluate(g.iloc[:n],[r for r in rows if r['time']<=g.t.iloc[n-1]]).equals(f[f.time<=g.t.iloc[n-1]].reset_index(drop=True)))
        gm=g.copy();gm[['open','high','low','close']]=-g[['open','low','high','close']].to_numpy();mr=[]
        for r in rows:
            z=dict(r);z['side']='BUY' if r['side']=='SELL' else 'SELL';z['pullback_extreme']=-r['pullback_extreme'];z['breakout']=-r['breakout']
            for st in ('range_','price_range_'):z[st+'low']=-r[st+'high'];z[st+'high']=-r[st+'low']
            mr.append(z)
        m=evaluate(gm,mr);m.side=m.side.map({'BUY':'SELL','SELL':'BUY'});m=m.sort_values(KEY).reset_index(drop=True);checks.append(dict(date=day,prefix=p,mirror=m.equals(f),source_match=int(f.source_state_match.sum()),candidates=len(f)))
        if len(checks)%10==0:print('checked',len(checks),flush=True)
    b=pd.concat(out);d=a.drop(columns=[x for x in b if x in a and x not in KEY]).merge(b,on=KEY,validate='one_to_one');base=d.trial_two_scale_no_opposing_leg;tar=pd.Series([tuple(x) in tarset for x in d[KEY].values],index=d.index);assert base.sum()==509 and tar.sum()==137
    any_=lambda xs:pd.concat(xs,axis=1).any(axis=1);count=lambda xs:pd.concat(xs,axis=1).sum(axis=1)
    own=[d[f'owned{k}']&d[f'opp_ok{k}'] for k in SCALES];adv=[v&d[f'advanced{k}'] for k,v in zip(SCALES,own)];first=[v&d[f'first{k}'] for k,v in zip(SCALES,adv)];post=[v&(d[f'shallow{k}']|d[f'deep{k}']) for k,v in zip(SCALES,adv)];fresh=[d[f'fresh{k}']&d[f'fresh_opp{k}'] for k in SCALES];counter=[d[f'counter{k}'] for k in SCALES]
    models={'baseline_506':d.trial_hierarchy,'ancestry_509':base,'owned_raw':base|any_(own),'owned_exact_range':base|(any_(own)&d.exact_clear),'advanced_exact_range':base|(any_(adv)&d.exact_clear),'first_advanced_exact_range':base|(any_(first)&d.exact_clear),'advanced_two_scales':base|((count(adv)>=2)&d.exact_strict),'post_two_scales':base|((count(post)>=2)&d.exact_strict),'fresh_exact_range':base|(any_(fresh)&d.exact_clear),'fresh_counter_two_scales':base|((count(counter)>=2)&d.exact_strict),'fresh_or_post_exact':base|((count([x|y for x,y in zip(fresh,post)])>=2)&d.exact_strict)}
    p=[v&d[f'progressive_pull{k}']&d[f'progressive_impulse{k}'] for k,v in zip(SCALES,adv)]
    # A repeated continuation requires both its actual impulse and pullback to advance, regardless of whether earlier signals traded.
    # Check entire enclosing structure as separate hypotheses, rather than choosing profitable timestamps.
    models.update({'progressive_cycles':base|(any_(p)&d.exact_strict),'progressive_two_scales':base|((count(p)>=2)&d.exact_strict),'progressive_anchor_close':base|(any_([v&d[f'anchor_close{k}'] for k,v in zip(SCALES,p)])&d.exact_strict),'progressive_local_evidence':base|(any_(p)&d.exact_strict&d.local_bos&d.local_progress),'progressive_no_major_opposition':base|(any_(p)&d.exact_strict&(d.major_dir!=-d.side.map({'BUY':1,'SELL':-1})))})
    overall=[];changes=[];monthly=[];daily=[]
    for name,m in models.items():
        add=d[m&~base];hit=d[m&tar];overall.append(dict(model=name,**metrics(d[m]),added=len(add),weak_added=int((add.mfe<20).sum()),target=len(hit),target_unestablished=int((hit.decision=='STRUCTURE_UNESTABLISHED').sum()),target_opposite=int((hit.decision=='OPPOSITE_STRUCTURE_ACTIVE').sum()),frozen=int((m&d.frozen).sum())));z=add[KEY+['entry','sl','risk','mfe','mae','one_minute_late_mfe','decision','price_range_decision','frozen','parent_type','failed_type','parent_freeze','failed_freeze']].copy();z['model']=name;z['target']=tar.loc[z.index];changes.append(z);d['model_'+name]=m
        for mo,g in d.groupby('month'):monthly.append(dict(model=name,month=mo,**metrics(g[m.loc[g.index]])))
        for day,g in d.groupby('date'):daily.append(dict(model=name,date=day,**metrics(g[m.loc[g.index]])))
    cols=KEY+['entry','sl','risk','mfe','mae','one_minute_late_mfe','decision','price_range_decision','range_state','price_range_state','frozen']+[x for x in b if x not in KEY]+[x for x in d if x.startswith('model_')]
    for name,obj in [('overall',pd.DataFrame(overall)),('changes',pd.concat(changes)),('checks',pd.DataFrame(checks)),('target137',d.loc[tar,cols]),('audit',d[cols]),('monthly',pd.DataFrame(monthly)),('daily',pd.DataFrame(daily))]:obj.to_csv(ROOT/(name+'.csv'),index=False)
    print(pd.DataFrame(overall).to_string(index=False));print(pd.DataFrame(checks).sum(numeric_only=True).to_dict());print('target range',d.loc[tar,['failed_type','parent_type']].value_counts().to_string())
if __name__=='__main__':main()
