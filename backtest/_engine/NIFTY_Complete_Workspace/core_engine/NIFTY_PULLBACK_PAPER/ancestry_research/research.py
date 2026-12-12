"""Research-only candidate ancestry audit. All feature computations use raw OHLC prefixes; outcome columns only used in reporting."""
from pathlib import Path
import pandas as pd, numpy as np
ROOT=Path(__file__).resolve().parent; HOME=ROOT.parent
E=1e-7; KEY=['date','time','side']; SCALES=(1,2,3)
def ledger(h,l,c,k):
    # Signed BUY coordinates. Each confirmed pivot high has one closing break.
    # Select the highest simultaneously broken level, not the most profitable level.
    pending=[]; lows=[]; events=[]; active=[]; outputs=[]
    for i in range(len(c)):
        j=i-k
        if j>=k:
            ix=np.r_[j-k:j,j+1:i+1]
            if np.all(h[j]>h[ix]+E) and not np.all(l[j]<l[ix]-E):
                # A pivot already surpassed before recognition is not an actionable level.
                if np.max(c[j+1:i+1])<=h[j]+E: pending.append(j)
            if np.all(l[j]<l[ix]-E) and not np.all(h[j]>h[ix]+E): lows.append(j)
        active=[e for e in active if c[i]>=e['protect']-E]
        broken=[j for j in pending if c[i]>h[j]+E]; pending=[j for j in pending if j not in broken]
        if broken:
            j=max(broken,key=lambda j:(h[j],j)); prev=[p for p in lows if p<j]
            if prev and j+1<i:
                p=prev[-1]; q=j+1+int(np.argmin(l[j+1:i])); protect=float(l[q]); origin=float(l[p]);
                # Reject a marginal level inside a later higher wick; record whether it actually clears the entire excursion.
                outer=float(max(h[j:i])); progress=protect>origin+E and l[i]>origin+E
                predecessors=[e for e in active if e['i']<q and protect>e['protect']+E and c[i]>e['level']+E]
                parent=predecessors[-1] if predecessors else None
                e=dict(i=i,j=j,p=p,q=q,protect=protect,origin=origin,level=float(h[j]),outer=outer,progress=bool(progress),outerbreak=bool(c[i]>outer+E),parent=parent['i'] if parent else -1,chain=bool(parent and parent['progress'] and progress),sweep=bool(protect<origin-E))
                events.append(e)
                if progress:active.append(e)
        outputs.append((tuple(active),events[-1] if events and events[-1]['i']==i else None))
    return outputs

def evaluate(g,rows):
    h=g.high.to_numpy();l=g.low.to_numpy();c=g.close.to_numpy();times=g.t.tolist();ix={t:i for i,t in enumerate(times)}
    led={(s,k):ledger(h if s==1 else -l,l if s==1 else -h,s*c,k) for s in (1,-1) for k in SCALES};out=[]
    for r in rows:
        i=ix[r['time']];s=1 if r['side']=='BUY' else -1;hh=h if s==1 else -l;ll=l if s==1 else -h;cc=c*s;ref=ix.get(r['structure_reference'],-1);pi=ix.get(r['pullback_extreme_time'],-1);v={}
        eligible=bool(r['body_ok'] and abs(r['body'])<=25+E and 0<r['risk']<=25+E and r['signed_extension']<=210+E and r['decision']!='PENDING_PROBE' and 0<=pi<i and 0<=ref<i)
        for k in SCALES:
            active,event=led[s,k][i];opp=led[-s,k][i][0];older=led[s,k][i-1][0] if i else ();e=event;fresh=post=chain=outerbreak=range_clear=range_own=opp_clear=False;parent_room=np.inf;origin=imp=pull=bos='';protect=np.nan;reason='NO_ANCESTRY'
            if eligible:
                # Fresh break owns actual scanner pullback if the extreme matches, not just a later tiny reference.
                if e and e['progress'] and e['j']<ref and e['j']<pi and abs(e['protect']-s*r['pullback_extreme'])<=E:
                    fresh=True;reason='FRESH_BREAK'
                else:
                    # Latest intact progressive BOS preceding the pullback. No search for a more favorable old event.
                    e=older[-1] if older else None
                    if e and e['i']<pi and e['i']<ref and ll[e['i']+1:i+1].min()>e['level']+E and abs(ll[e['i']+1:i].min()-s*r['pullback_extreme'])<=E:
                        post=True;reason='EXTERNAL_PULLBACK'
                if fresh or post:
                    chain=e['chain'];outerbreak=e['outerbreak'];origin=times[e['p']];imp=times[e['j']];pull=times[e['q']];bos=times[e['i']];protect=e['protect']
                    # An active more recent opposite event is an obstacle, not a reason to pick an older ancestor.
                    opp_clear=not opp or opp[-1]['i']<e['i']
                    range_clear=True;range_own=True
                    for stem,ev in [('range_','fail_evidence'),('price_range_','parent_evidence')]:
                        if r[stem+'state']=='OFF':continue
                        near=s*r[stem+('low' if s==1 else 'high')];far=s*r[stem+('high' if s==1 else 'low')]
                        if not np.isfinite(far):range_clear=range_own=False;continue
                        parent_room=min(parent_room,far-cc[i])
                        outside=e['level']>far+E and e['protect']>far+E and cc[i]>far+E
                        verified_reclaim=r[ev] in ('FIRST_RECLAIM','RETEST_RECLAIM')
                        # Actual origin crosses near edge; all closes since the BOS remain on reclaimed side.
                        reclaim=bool(np.isfinite(near) and e['origin']<near-E and e['protect']>near+E and cc[i]>near+E and np.min(cc[e['i']:i+1])>near+E and far-cc[i]>=r['risk']-E)
                        range_clear &= outside or verified_reclaim
                        range_own &= outside or verified_reclaim or reclaim
            v.update({f'a_no_opp{k}':not bool(opp), f'a_no_major_opp{k}':not bool(led[-s,3][i][0]), f'a_fresh{k}':fresh,f'a_post{k}':post,f'a_chain{k}':bool(chain),f'a_outer{k}':bool(outerbreak),f'a_range{k}':bool(range_clear),f'a_own{k}':bool(range_own),f'a_opp{k}':bool(opp_clear),f'a_origin{k}':origin,f'a_imp{k}':imp,f'a_pull{k}':pull,f'a_bos{k}':bos,f'a_protect{k}':protect,f'a_room{k}':parent_room,f'a_reason{k}':reason})
        out.append(dict(date=r['date'],time=r['time'],side=r['side'],**v))
    return pd.DataFrame(out)

def metrics(g):
    return dict(signals=len(g),weak=int((g.mfe<20).sum()),mfe50=int((g.mfe>=50).sum()),mfe70=int((g.mfe>=70).sum()),mfe100=int((g.mfe>=100).sum()),late70=int((g.one_minute_late_mfe>=70).sum()),days70=g[g.mfe>=70].date.nunique(),dayslate70=g[g.one_minute_late_mfe>=70].date.nunique())

def main():
    a=pd.read_csv(HOME/'causal_pullback/features.csv',low_memory=False);raw=pd.read_csv(HOME/'sequence_research/raw.csv');raw['date']=raw.datetime.str[:10];raw['t']=raw.datetime.str[11:16];raw=raw[raw.t.between('09:15','15:29')&raw.date.isin(a.date)];assert a.trial_hierarchy.sum()==506
    out=[];checks=[]
    for day,g in raw.groupby('date'):
        g=g.sort_values('t').reset_index(drop=True);rows=a[a.date==day].to_dict('records');full=evaluate(g,rows);out.append(full);pref=0
        for n in (90,180,300):
            p=evaluate(g.iloc[:n],[r for r in rows if r['time']<=g.t.iloc[n-1]]);f=full[full.time<=g.t.iloc[n-1]].reset_index(drop=True);pref+=int(p.equals(f))
        gm=g.copy();gm[['open','high','low','close']]=-g[['open','low','high','close']].to_numpy();mr=[]
        for r in rows:
            z=dict(r);z['side']='BUY' if r['side']=='SELL' else 'SELL';z['pullback_extreme']=-r['pullback_extreme'];
            for st in ('range_','price_range_'):z[st+'low']=-r[st+'high'];z[st+'high']=-r[st+'low']
            mr.append(z)
        m=evaluate(gm,mr);m.side=m.side.map({'BUY':'SELL','SELL':'BUY'});checks.append(dict(date=day,prefix=pref,mirror=m.equals(full)))
        if len(checks)%21==0:print('checked',len(checks),flush=True)
    d=a.merge(pd.concat(out),on=KEY,validate='one_to_one');base=d.trial_hierarchy;miss=pd.read_csv(HOME/'causal_pullback/missed_42_sessions.csv');target=miss[miss.decision.isin(['STRUCTURE_UNESTABLISHED','OPPOSITE_STRUCTURE_ACTIVE'])|(miss.seq_local_or_major&miss.range_restricted)];assert len(target)==137,len(target);tar=set(map(tuple,target[KEY].to_numpy()));is_tar=pd.Series([tuple(x) in tar for x in d[KEY].to_numpy()],index=d.index)
    F=[d[f'a_fresh{k}'] for k in SCALES];P=[d[f'a_post{k}'] for k in SCALES];any_=lambda q:pd.concat(q,axis=1).any(axis=1);R=[d[f'a_range{k}'] for k in SCALES];O=[d[f'a_own{k}'] for k in SCALES];C=[d[f'a_opp{k}'] for k in SCALES];X=[d[f'a_outer{k}'] for k in SCALES];H=[d[f'a_chain{k}'] for k in SCALES]
    variants={'baseline':base,'fresh_raw':base|any_(F),'fresh_clear':base|any_([f&r&c for f,r,c in zip(F,R,C)]),'fresh_ancestry_reclaim':base|any_([f&o&c for f,o,c in zip(F,O,C)]),'fresh_outer':base|any_([f&o&c&x for f,o,c,x in zip(F,O,C,X)]),'fresh_two_cycles':base|any_([f&o&c&hh for f,o,c,hh in zip(F,O,C,H)]),'fresh_post_clear':base|any_([(f|p)&r&c for f,p,r,c in zip(F,P,R,C)]),'fresh_post_ancestry':base|any_([(f|p)&o&c for f,p,o,c in zip(F,P,O,C)]),'two_scale_agreement':base|(pd.concat([f&o&c for f,o,c in zip(F,O,C)],axis=1).sum(axis=1)>=2)}
    N=[d[f'a_no_opp{k}'] for k in SCALES];M=[d[f'a_no_major_opp{k}'] for k in SCALES]
    variants.update({'fresh_no_opposing_leg':base|any_([f&o&n for f,o,n in zip(F,O,N)]),'fresh_no_major_opposing_leg':base|any_([f&o&n&m for f,o,n,m in zip(F,O,N,M)]),'post_requires_local_progress':base|any_([(f|(p&d.local_bos&d.local_progress))&o&n for f,p,o,n in zip(F,P,O,N)]),'two_scale_no_opposing_leg':base|(pd.concat([f&o&n for f,o,n in zip(F,O,N)],axis=1).sum(axis=1)>=2)})
    overall=[];monthly=[];daily=[];changes=[]
    for name,m in variants.items():
        add=d[m&~base];rem=d[base&~m];hit=d[m&is_tar];overall.append(dict(variant=name,**metrics(d[m]),added=len(add),addedweak=int((add.mfe<20).sum()),added70=int((add.mfe>=70).sum()),removed=len(rem),target=len(hit),target_unestablished=int((hit.decision=='STRUCTURE_UNESTABLISHED').sum()),target_opposite=int((hit.decision=='OPPOSITE_STRUCTURE_ACTIVE').sum()),target_days=hit.date.nunique(),frozen_matches=int((m&d.frozen).sum())))
        for mo,g in d.groupby('month'):monthly.append(dict(variant=name,month=mo,**metrics(g[m.loc[g.index]])))
        for day,g in d.groupby('date'):daily.append(dict(variant=name,date=day,**metrics(g[m.loc[g.index]])))
        z=d[m&~base][KEY+['entry','sl','risk','mfe','mae','one_minute_late_mfe','decision','price_range_decision','frozen']].copy();z['variant']=name;z['target']=is_tar.loc[z.index];changes.append(z)
        d['trial_'+name]=m
    cols=KEY+['entry','sl','risk','mfe','mae','one_minute_late_mfe','decision','price_range_decision','fail_evidence','parent_evidence','range_state','price_range_state','frozen']+[x for x in d if x.startswith('a_') or x.startswith('trial_')]
    for name,v in [('overall',pd.DataFrame(overall)),('monthly',pd.DataFrame(monthly)),('daily',pd.DataFrame(daily)),('changes',pd.concat(changes)),('checks',pd.DataFrame(checks)),('target_137',d.loc[is_tar,cols]),('audit',d[cols])]:v.to_csv(ROOT/(name+'.csv'),index=False)
    print(pd.DataFrame(overall).to_string(index=False));print(pd.DataFrame(checks).sum(numeric_only=True).to_dict())
if __name__=='__main__':main()
