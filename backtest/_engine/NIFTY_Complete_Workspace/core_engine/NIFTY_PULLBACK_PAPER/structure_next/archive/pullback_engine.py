"""Research-only OHLC pullback scanner. No timestamps in detector, no outcomes.
The structural hierarchy is an explicit experimental interpretation, not approved parity.
"""
import argparse, zipfile
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
E=1e-7

@dataclass(frozen=True)
class Bar:
    t:str; o:float; h:float; l:float; c:float
    def transform(self,s):
        return (s*self.o, self.h if s==1 else -self.l, self.l if s==1 else -self.h,s*self.c)

class Lane:
    def __init__(self,s,b):
        self.s=s; self.anchor=b; self.ref=None; self.limit=None; self.limit_t=None; self.extreme=b; self.pull_ext=None; self.pull_ext_t=None; self.structure_ref=None
    def step(self,b):
        s=self.s; o,h,l,c=b.transform(s); ao,ah,al,ac=self.anchor.transform(s)
        _,eh,_,_=self.extreme.transform(s)
        ev=[]; candidate=None
        if self.ref is not None:
            ro,rh,rl,rc=self.ref.transform(s)
            # Entry evaluated before consuming this bar's wick.
            if c>self.limit+E and c>o+E:
                body=c-o; span=h-l; clean=span>E and body/span>=.60-E and (h-c)/span<=.25+E
                if clean:
                    candidate=dict(time=b.t,side='BUY' if s==1 else 'SELL',reference=self.ref.t,ref_high=self.ref.h,ref_low=self.ref.l,breakout=s*self.limit,breakout_source=self.limit_t,close=b.c,body=round(body,2),body_pct=round(100*body/span,2),anchor=self.anchor.t,structure_reference=self.structure_ref or self.ref.t,pullback_extreme=s*self.pull_ext,pullback_extreme_time=self.pull_ext_t,body_ok=body<=30+E)
                ev.append(('BREAK' if clean else 'UNCLEAN_BREAK',self.ref.t))
                # An unclean break does not qualify, but advances the directional leg.
                self.ref=None; self.anchor=b; self.extreme=b; self.limit=None
                return candidate,ev
            # A counter-direction candle making a new impulse extreme and
            # closing beyond the prior reference body starts a new reference.
            # Keep the separate whole-pullback structural extreme.
            if h>eh+E and h>self.limit+E and c<o-E and c<min(ro,rc)-E:
                self.structure_ref=self.structure_ref or self.ref.t
                self.ref=b; self.limit=h; self.limit_t=b.t
                if l<self.pull_ext-E: self.pull_ext=l; self.pull_ext_t=b.t
                self.extreme=b
                ev.append(('RESET_EXTREME_REARM',b.t)); return None,ev
            # Reference replaced only if full counter-side wick extreme and body boundary are broken.
            if l<rl-E and c<min(ro,rc)-E:
                self.ref=b; self.limit=h; self.limit_t=b.t; self.pull_ext=l; self.pull_ext_t=b.t; self.structure_ref=None
                ev.append(('UPDATE',b.t))
            else:
                if l<self.pull_ext-E: self.pull_ext=l; self.pull_ext_t=b.t
                if h>self.limit+E: self.limit=h; self.limit_t=b.t; ev.append(('EXPAND',self.ref.t))
            # A new directional extreme without a clean breakout consumes an obsolete pullback
            # only if the close is on the trend side of the entire reference.
            if h>eh+E and c>rh+E and self.ref is not None:
                self.ref=None; self.anchor=b; self.extreme=b; self.limit=None; ev.append(('RESET_NEW_EXTREME',b.t))
            return candidate,ev
        # No live reference: retain the latest directional anchor that extends the impulse,
        # or a directional candle after the previous candidate has been consumed.
        if l<min(ao,ac)-E and (c<o-E or h<=ah+E or l<al-E):
            # Same-colour wick retracement can qualify, but a clean directional extension
            # creating a fresh extreme is still impulse, not pullback.
            if c>o+E and h>eh+E:
                self.anchor=b; self.extreme=b; return None,ev
            self.ref=b; self.limit=h; self.limit_t=b.t; self.pull_ext=l; self.pull_ext_t=b.t; self.structure_ref=None
            ev.append(('ARM',b.t)); return None,ev
        if c>o+E: self.anchor=b
        if h>eh+E: self.extreme=b
        return None,ev

class SwingTracker:
    """A swing becomes observable on a close through the opposite extreme of
    the candle that made the current leg's extreme. No future-bar pivot labels."""
    def __init__(self,b):
        self.direction=0; self.extreme=b; self.initial_high=b; self.initial_low=b; self.pivots=[]
    def step(self,b):
        if not self.direction:
            if b.c>self.initial_high.h+E:
                self.direction=1; self.pivots.append((-1,self.initial_low,b.t)); self.extreme=b
            elif b.c<self.initial_low.l-E:
                self.direction=-1; self.pivots.append((1,self.initial_high,b.t)); self.extreme=b
            else:
                if b.h>self.initial_high.h:self.initial_high=b
                if b.l<self.initial_low.l:self.initial_low=b
            return
        s=self.direction; _,h,l,c=b.transform(s); _,eh,el,_=self.extreme.transform(s)
        if c<el-E:
            self.pivots.append((s,self.extreme,b.t));self.direction=-s;self.extreme=b
        elif h>eh+E:self.extreme=b
    def levels(self,s):
        return [(b.t,b.h if s==1 else b.l,confirmed) for k,b,confirmed in self.pivots if k==s]

class LocalSwings:
    """One-neighbour pivots; confirmed only when right-hand bar closes.
    Outside bars are ambiguous in OHLC and not assigned a pivot order.
    Used for local structural evidence, not as an independent entry signal.
    """
    def __init__(self,b): self.bars=[b]; self.pivots=[]
    def step(self,b):
        self.bars.append(b)
        if len(self.bars)<3:return
        a,x,z=self.bars[-3:]
        hi=x.h>a.h+E and x.h>z.h+E; lo=x.l<a.l-E and x.l<z.l-E
        if hi==lo:return
        k=1 if hi else -1; v=x.h if hi else x.l
        if self.pivots and self.pivots[-1][0]==k:
            if k*v>k*self.pivots[-1][2]:self.pivots[-1]=(k,x.t,v,b.t)
        else:self.pivots.append((k,x.t,v,b.t))
    def evidence(self,a,b):
        s=1 if a['side']=='BUY' else -1
        # Only pivots available at reference close; current confirmation not used to label previous swings.
        p=[x for x in self.pivots if x[1]<a['structure_reference']]
        trend=[x for x in p if x[0]==s]; pull=[x for x in p if x[0]==-s]
        ref=next(x for x in reversed(self.bars) if x.t==a['structure_reference'])
        local_bos=bool(trend and s*(b.c-trend[-1][2])>E)
        local_touch=bool(trend and s*(b.c-trend[-1][2])>=-E)
        local_progress=bool(pull and s*(a['pullback_extreme']-pull[-1][2])>E)
        # Three successive opposing protected swings (origin + two progressive pullbacks),
        # followed by reference close through the full preceding three-swing envelope.
        # Block continuation until that local structure is itself broken.
        ladder=(len(trend)>=3 and len(pull)>=3 and all(s*(y[2]-x[2])< -E for x,y in zip(trend[-3:],trend[-2:]))
                and all(-s*(ref.c-x[2])>E for x in pull[-3:]) and not local_bos)
        # Prior swing ranges overlap when their high-low intervals intersect.
        overlap=False
        if len(trend)>=2 and len(pull)>=2:
            l1,h1=sorted((trend[-2][2],pull[-2][2]));l2,h2=sorted((trend[-1][2],pull[-1][2]));overlap=min(h1,h2)>max(l1,l2)+E
        return dict(local_bos=local_bos,local_touch=local_touch,local_progress=local_progress,opposing_ladder=ladder,overlapping_swings=overlap,local_impulse_time=trend[-1][1] if trend else '',local_impulse_level=trend[-1][2] if trend else None,local_pull_time=pull[-1][1] if pull else '',local_pull_level=pull[-1][2] if pull else None)

class Structure:
    """Experimental hierarchy: close-confirmed leg swings plus a protected
    primary swing. Internal opposite swings cannot displace primary trend until
    its protected level is broken. Promotion is tied to actual directional progress.
    First continuation after opening break requires a lower high / higher low
    and close outside the opening range (proposed, not a confirmed user rule).
    """
    def __init__(self,b):
        self.open=b;self.local=LocalSwings(b);self.tracker=SwingTracker(b);self.direction=0;self.protected=None;self.protected_t='';self.first=True;self.init_dir=0;self.peak=None;self.pending=None;self.last_break='';self.last_bar=b
    def step(self,b,cands):
        self.local.step(b);sw=self.tracker;sw.step(b);old=self.direction;broken=False;opening=False
        hs=sw.levels(1);ls=sw.levels(-1)
        if not self.init_dir and (b.c>self.open.h+E or b.c<self.open.l-E):
            self.init_dir=self.direction=1 if b.c>self.open.h else -1
            initial=ls if self.direction==1 else hs
            self.protected_t,self.protected,_=initial[-1] if initial else (self.open.t,self.open.l if self.direction==1 else self.open.h,b.t)
            self.peak=b.h if self.direction==1 else b.l;opening=True
        if self.direction and self.protected is not None and self.direction*(b.c-self.protected)<-E:
            self.direction=0;self.pending=None;self.last_break=b.t;broken=True;self.peak=None
        # Opening anchor is provisional. A complete post-opening opposite
        # swing ladder plus a close through its latest trend swing supersedes it.
        opening_shift=False
        if self.direction and self.protected_t==self.open.t and not opening:
            s=-self.direction
            trend=[x for x in (hs if s==1 else ls) if x[0]>self.open.t]
            pull=[x for x in (ls if s==1 else hs) if x[0]>self.open.t]
            if (len(trend)>=2 and len(pull)>=2 and s*(trend[-1][1]-trend[-2][1])>E
                    and s*(pull[-1][1]-pull[-2][1])>E and pull[-1][0]>trend[-1][0]
                    and s*(b.c-trend[-1][1])>E):
                self.direction=s; self.protected_t,self.protected,_=pull[-1]
                self.peak=b.h if s==1 else b.l; self.first=False
                self.last_break=b.t; opening_shift=True
        out=[]
        for a in cands:
            s=1 if a['side']=='BUY' else -1
            trend=hs if s==1 else ls; pull=ls if s==1 else hs
            p=a['pullback_extreme']; v=b.h if s==1 else b.l
            # The current pullback extreme must be above/below the last confirmed
            # opposing pivot. If that pivot is part of THIS pullback, compare with
            # its predecessor instead. This avoids comparing a swing with itself.
            prior=[x for x in pull if x[0]<a['structure_reference']]
            anchor=prior[-1] if prior else None
            progressive=anchor is not None and s*(p-anchor[1])>E
            # A new directional structure requires break of the last completed
            # impulse swing, not just the entry-reference candle.
            bos=bool(trend and s*(b.c-trend[-1][1])>E)
            swing_pair=bool(len(pull)>=2 and s*(pull[-1][1]-pull[-2][1])>E and len(trend)>=2 and s*(trend[-1][1]-trend[-2][1])>E)
            ev=self.local.evidence(a,b)
            a.update(ev)
            reason='STRUCTURE_UNESTABLISHED'
            early_local=False
            if opening:reason='OPENING_REVERSAL'
            elif opening_shift:reason='OPENING_STRUCTURE_SHIFT'
            elif self.direction==s:
                if self.first and self.init_dir==s:
                    if not (self.protected is not None and s*(p-self.protected)>E):reason='INITIAL_IMPULSE_NO_CONFIRMED_PULLBACK'
                    elif s*(b.c-(self.open.h if s==1 else self.open.l))<=E:reason='FIRST_PULLBACK_INSIDE_OPENING'
                    elif trend:reason='STRUCTURE_PASS'
                    elif ev['local_bos'] and not ev['opposing_ladder'] and not ev['overlapping_swings'] and ev['local_impulse_time'] < a['structure_reference'] and ev['local_impulse_time'] > self.open.t:
                        # The local impulse is confirmed before the reference. A close
                        # beyond it qualifies the first continuation, without promoting
                        # a smaller swing into the opening primary structure.
                        # Require full adverse-side extreme penetration of the directional anchor.
                        ref=next(x for x in self.local.bars if x.t==a['structure_reference'])
                        anchor_bar=next(x for x in self.local.bars if x.t==a['anchor'])
                        if ref.transform(s)[2]<anchor_bar.transform(s)[2]-E:
                            early_local=True;reason='STRUCTURE_PASS'
                        else:reason='EARLY_PULLBACK_INSIDE_ANCHOR' 
                    else:reason='INITIAL_IMPULSE_NO_CONFIRMED_PULLBACK'
                else:reason='OPPOSING_LOCAL_LADDER' if ev['opposing_ladder'] else 'STRUCTURE_PASS'
            elif self.direction==-s:reason='OPPOSITE_STRUCTURE_ACTIVE'
            elif broken:reason='STRUCTURE_BREAK_THIS_BAR'
            elif progressive and (bos or swing_pair or (ev['local_bos'] and ev['local_progress'])):
                if ev['overlapping_swings'] and not ev['local_bos'] and not (swing_pair and ev['local_touch']):
                    reason='OVERLAPPING_STRUCTURE_NO_PROGRESS'
                else:
                    self.direction=s;self.protected=p;self.protected_t=a['pullback_extreme_time'];self.peak=v;reason='STRUCTURE_PASS'
            if reason=='STRUCTURE_PASS' and self.direction==s and not early_local:
                # Do not trail to an internal pivot on a mere reference break.
                # Promote only once the new impulse exceeds the stored major extreme.
                if self.first or self.peak is None or s*(v-self.peak)>E:
                    if self.protected is None or s*(p-self.protected)>E:
                        self.protected=p;self.protected_t=a['pullback_extreme_time']
                    self.peak=v
                self.first=False
            a.update(qualification='EARLY_LOCAL_CONTINUATION' if early_local else reason,local_protected=p if early_local else None,local_protected_time=a['pullback_extreme_time'] if early_local else '',structure=reason,direction_before=old,direction_after=self.direction,protected=self.protected,protected_time=self.protected_t,prior_swing_time=anchor[0] if anchor else '',prior_swing_level=anchor[1] if anchor else None,progressive=progressive,break_prior_impulse=bos,local_swing_pair=swing_pair,day_open=self.open.o,signed_extension=round(s*(b.c-self.open.o),2))
            a['decision']=reason if a['body_ok'] else 'BODY_CAP_FAIL'
            out.append(a)
        if self.direction:
            s=self.direction; v=b.h if s==1 else b.l
            # When a completed impulse is exceeded, a previously confirmed pullback
            # swing can become protected. Never loosen the prior protection.
            trend=hs if s==1 else ls; pull=ls if s==1 else hs
            if trend and pull and pull[-1][0]>trend[-1][0] and s*(v-trend[-1][1])>E and not self.first:
                t,p,_=pull[-1]
                if self.protected is None or s*(p-self.protected)>E:
                    self.protected=p;self.protected_t=t
            if self.peak is None or s*(v-self.peak)>E:self.peak=v
        self.last_bar=b
        return out

def scan(bars):
    lanes=[Lane(1,bars[0]),Lane(-1,bars[0])]; st=Structure(bars[0]); result=[]; events=[]
    for b in bars[1:]:
        cs=[]
        for lane in lanes:
            c,es=lane.step(b)
            if c: cs.append(c)
            for event,ref in es: events.append(dict(time=b.t,side='BUY' if lane.s==1 else 'SELL',event=event,reference=ref))
        result.extend(st.step(b,cs))
    return result,events

def apply_location(rows, max_extension=None):
    """Entry eligibility only. Signed extension is positive away from open
    in trade direction; opposite-direction signals are not distance blocked.
    None leaves location unfiltered. Never feeds back into structural state.
    """
    if max_extension is not None and max_extension<0: raise ValueError('Negative cap')
    return [dict(a, entry_decision=('LOCATION_EXTENDED' if a['decision']=='STRUCTURE_PASS' and max_extension is not None and a['signed_extension']>max_extension+E else a['decision'])) for a in rows]

def load(path,day):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z: d=pd.read_csv(z.open('NIFTY_1m_RAW.csv'))
    else: d=pd.read_csv(path)
    d=d[d.datetime.astype(str).str.startswith(day)].sort_values('datetime')
    if d.empty: raise ValueError('No data')
    return [Bar(str(r.datetime)[11:16],r.open,r.high,r.low,r.close) for r in d.itertuples()]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--day',default='2026-12-03');p.add_argument('--out',default='pullback_audit.csv');p.add_argument('--max-extension',type=float,default=None);args=p.parse_args()
    bars=load(args.source,args.day); rs,es=scan(bars); df=pd.DataFrame(apply_location(rs,args.max_extension)); df.to_csv(args.out,index=False);pd.DataFrame(es).to_csv(Path(args.out).with_name(Path(args.out).stem+'_events.csv'),index=False)
    # Exhaustive prefix parity: no outputs change when future candles removed.
    for k in range(2,len(bars)+1):
        x,_=scan(bars[:k]); assert x==[r for r in rs if r['time']<=bars[k-1].t],k
    print('Bars:',len(bars),'Candidates:',len(rs),'Prefix checks:',len(bars)-1);print(df.entry_decision.value_counts());print(df[['time','side','reference','breakout','close','body','decision','protected_time','protected']].to_string(index=False))
