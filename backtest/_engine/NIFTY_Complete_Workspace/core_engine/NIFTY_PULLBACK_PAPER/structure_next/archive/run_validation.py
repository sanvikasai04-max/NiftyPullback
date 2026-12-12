"""Reproduce the frozen three-day research checkpoint (no live orders)."""
import argparse, json
from pathlib import Path
import pandas as pd
from pullback_engine import Bar,load,scan,apply_location
from price_range_gate import range_gate
from post_failure_gate import gate,Failure
ROOT=Path(__file__).resolve().parent
DAYS=['2026-12-01','2026-12-02','2026-12-03']
EXPECTED={DAYS[0]:[('10:00','SELL','09:57'),('10:05','SELL','10:03'),('10:28','SELL','10:27')],DAYS[1]:[('09:26','SELL','09:24'),('09:39','SELL','09:37'),('09:42','SELL','09:41'),('09:47','SELL','09:45'),('09:50','SELL','09:48'),('10:00','SELL','09:59'),('10:07','SELL','10:04'),('10:11','SELL','10:10'),('13:17','BUY','13:16')],DAYS[2]:[('09:24','SELL','09:23'),('09:45','SELL','09:44'),('09:47','SELL','09:46'),('10:00','SELL','09:58'),('11:31','SELL','11:30'),('11:34','SELL','11:33'),('13:01','BUY','13:00')]}
def breach(b,sl,s): return b.c>sl if s=='SELL' else b.c<sl

def run(bars,cap):
    rows,le=scan(bars); base=apply_location(rows,cap)
    a0,_=range_gate(bars,base,structural_release=True,lane_events=le)
    first=next((x for x in a0 if x['price_range_decision']=='STRUCTURE_PASS'),None); failure=None
    if first:
        e=next(b for b in bars if b.t==first['time']); s=first['side'];sl=e.h if s=='SELL' else e.l
        hit=next((b for b in bars if b.t>e.t and breach(b,sl,s)),None)
        if hit: failure=Failure(e.t,hit.t,s)
    z,fe=gate(bars,base,failure) if failure else ([dict(a,reentry_decision=a['entry_decision'],range_state='OFF',range_low=None,range_high=None,range_low_time='',range_high_time='',range_break_time='') for a in base],[])
    a,ee=range_gate(bars,z,structural_release=True,lane_events=le)
    return a,fe,ee,le,failure

def excursions(seq,price,side):
    fav=[(price-b.l if side=='SELL' else b.h-price,b.t) for b in seq]
    adv=[(b.h-price if side=='SELL' else price-b.l,b.t) for b in seq]
    def best(x):
        v,t=max(x,key=lambda p:p[0],default=(0,''));return (round(v,2),t) if v>0 else (0.,'')
    return (*best(fav),*best(adv))

def report(bars,rows):
    by={b.t:b for b in bars};out=[]
    for a in rows:
        if a['price_range_decision']!='STRUCTURE_PASS': continue
        b=by[a['time']]; s=a['side'];sl=b.h if s=='SELL' else b.l
        seq=[x for x in bars if x.t>b.t];cl=next((x for x in seq if breach(x,sl,s)),None)
        w=next((x for x in seq if x.h>=sl),None) if s=='SELL' else next((x for x in seq if x.l<=sl),None)
        r=dict(time=b.t,side=s,reference=a['reference'],entry=b.c,ref_high=a['ref_high'],ref_low=a['ref_low'],sl=sl,risk=round(abs(sl-b.c),2),wick_hit=w.t if w else '',close_breach=cl.t if cl else '',close_stop_price=cl.c if cl else None)
        for n in [30,60,90,120]:
            f,_,m,_=excursions(seq[:n],b.c,s);r.update({f'MFE{n}':f,f'MAE{n}':m})
        for label,ss in [('session',seq),('until_SL_or_EOD',[x for x in seq if not cl or x.t<=cl.t]),('strict_before_SL',[x for x in seq if not cl or x.t<cl.t])]:
            f,ft,m,mt=excursions(ss,b.c,s);r.update({label+'_MFE':f,label+'_MFE_time':ft,label+'_MAE':m,label+'_MAE_time':mt})
        out.append(r)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',default=str(ROOT/'data/NIFTY_1m_RAW.csv'));p.add_argument('--day',action='append');p.add_argument('--out',default=str(ROOT/'reports'));p.add_argument('--max-extension',type=float,default=210);p.add_argument('--skip-tests',action='store_true');args=p.parse_args();summ=[]
    for day in args.day or DAYS:
        bs=[b for b in load(args.source,day) if '09:15'<=b.t<'15:30'];assert bs and len({b.t for b in bs})==len(bs),'Empty or duplicate data'
        a,fe,ee,le,f=run(bs,args.max_extension); rr=report(bs,a); key=[(x['time'],x['side'],x['reference']) for x in rr]; dest=Path(args.out)/day;dest.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(a).to_csv(dest/'candidate_audit.csv',index=False);pd.DataFrame(rr).to_csv(dest/'entries.csv',index=False);pd.DataFrame(fe+ee).sort_values('time',kind='stable').to_csv(dest/'range_events.csv',index=False) if fe or ee else pd.DataFrame().to_csv(dest/'range_events.csv',index=False);pd.DataFrame(le).to_csv(dest/'reference_events.csv',index=False)
        n=0;mirror=None
        if not args.skip_tests:
            for k in range(1,len(bs)):
                x,y,z,l,_=run(bs[:k],args.max_extension); end=bs[k-1].t
                for actual,full in [(x,a),(y,fe),(z,ee),(l,le)]: assert actual==[r for r in full if r['time']<=end],(day,k,'prefix')
                n+=1
            mb=[Bar(b.t,-b.o,-b.l,-b.h,-b.c) for b in bs]; ma,*_=run(mb,args.max_extension)
            assert [(x['time'],x['side'],x['reference'],x['price_range_decision']) for x in a]==[(x['time'],'SELL' if x['side']=='BUY' else 'BUY',x['reference'],x['price_range_decision']) for x in ma],(day,'mirror');mirror=True
            if args.max_extension==210 and day in EXPECTED: assert key==EXPECTED[day],(day,key)
        result=dict(day=day,bars=len(bs),candidates=len(a),structural=sum(x['decision']=='STRUCTURE_PASS' for x in a),location_pass=sum(x['entry_decision']=='STRUCTURE_PASS' for x in a),automatic_entries=len(rr),buy=sum(x['side']=='BUY' for x in rr),sell=sum(x['side']=='SELL' for x in rr),first_failure=f.__dict__ if f else None,prefix_checks=n,mirror=mirror,signals=key)
        summ.append(result);print(json.dumps(result),flush=True)
    Path(args.out).mkdir(parents=True,exist_ok=True);(Path(args.out)/'summary.json').write_text(json.dumps(summ,indent=2))
if __name__=='__main__':main()
