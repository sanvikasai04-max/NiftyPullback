"""Fresh, in-memory SMC56/57 trade regression; writes no result files."""
import sys
sys.dont_write_bytecode = True
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import math
import backtest as e

def december_task(task):
    day,g,previous=task
    results={p:e.run_session(day,g,previous,p) for p in ('SMC56','SMC57','SMC58','SMC59')}
    key=lambda r:tuple(r[k] for k in ('date','signal_time','entry_time','side','setup'))
    baseline={key(r):r for r in results['SMC56'][0]}
    for profile,(trades,audit) in results.items():
        retained={key(r):r for r in trades}
        assert retained.keys()<=baseline.keys(),(day,profile,'replacement')
        assert all(r['net']<0 for k,r in baseline.items() if k not in retained),(day,profile,'winner removed')
        for k,r in retained.items():
            for field in e.RESULT_COLUMNS:
                a,b=baseline[k][field],r[field]
                assert math.isclose(a,b,rel_tol=0,abs_tol=1e-6) if isinstance(a,(int,float)) else a==b,(day,profile,k,field)
    # Every SMC58 retained trade must also be an unchanged SMC57 trade.
    assert {key(r) for r in results['SMC58'][0]} <= {key(r) for r in results['SMC57'][0]}
    assert results['SMC59'][0]==results['SMC58'][0],(day,'SMC59 retained trade mismatch')
    from strategy_filters import smc59_structure, smc59_features
    d,rows=e.prepare_candidates(day,g,previous,'SMC59')
    hist=smc59_structure(d[1],d[2],d[3])
    for r in rows:
        if not r['qualified']:continue
        i=d[-1][r['signal_time']]
        prefix_hist=smc59_structure(d[1][:i+1],d[2][:i+1],d[3][:i+1])
        assert hist[i]==prefix_hist[i],(day,r['signal_time'],'channel lookahead')
        prefix=tuple(v[:i+1] for v in d[:5])+(d[-1],)
        assert smc59_features(r,d,hist)==smc59_features(r,prefix,prefix_hist),(day,r['signal_time'],'feature lookahead')
    return results

def december():
    import importlib.util
    tasks,_=e.sessions(sorted((e.ROOT/'data').glob('NIFTY_*_1min.csv')),year=2026,month=12,use_packaged_coverage=True)
    totals={p:[] for p in ('SMC56','SMC57','SMC58','SMC59')}
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for task,result in zip(tasks,pool.map(december_task,tasks)):
            for p,(rows,audit) in result.items():totals[p].extend(rows)
            print(task[0],{p:round(sum(r['net'] for r in result[p][0]),2) for p in totals},flush=True)
    targets={'SMC56':(22,12,10,695.40),'SMC57':(20,12,8,730.45),'SMC58':(19,12,7,747.05),'SMC59':(19,12,7,747.05)}
    for p,rows in totals.items():
        actual=(len(rows),sum(r['net']>0 for r in rows),sum(r['net']<0 for r in rows),round(sum(r['net'] for r in rows),2))
        assert actual==targets[p],(p,actual)
        print(p,actual,flush=True)
    key=lambda r:tuple(r[k] for k in ('date','signal_time','setup','side'))
    final={key(r) for r in totals['SMC58']}
    removed={key(r):round(r['net'],2) for r in totals['SMC56'] if key(r) not in final}
    assert removed=={('2026-12-01','13:51','SMC_NEW_DOUBLE','PE'):-15.30,('2026-12-02','11:55','SMC_NEW_RANGE','PE'):-16.60,('2026-12-04','12:36','SWEEP_MSS_FVG','CE'):-19.75},removed
    spec=importlib.util.spec_from_file_location('live_adapter',e.ROOT/'live/live.py')
    live=importlib.util.module_from_spec(spec);spec.loader.exec_module(live)
    # Separate adapter invocations reconstruct session state from completed history.
    for day,stamp in [('2026-12-01','13:52'),('2026-12-02','11:56')]:
        _,g,previous=next(t for t in tasks if t[0]==day)
        ts=e.pd.Timestamp(day+' '+stamp);closed=g[g.datetime<ts]
        opening={'datetime':ts,'open':float(g.loc[g.datetime==ts,'open'].iloc[0])}
        for profile in totals:
            first=live.decision(closed,opening,previous,profile)
            restarted=live.decision(closed,opening,previous,profile)
            assert first==restarted,(day,profile,'restart mismatch')
            prefix=e.pd.concat([closed,e.pd.DataFrame([dict(datetime=ts,**{k:opening['open'] for k in e.OHLC})])],ignore_index=True)
            trades,audit,pos=e.run_session(day,prefix,previous,profile,prefix=True)
            expected=[dict(action='EXIT',**live.clean(r)) for r in trades if r['exit_time']==stamp]
            expected += [dict(action='BUY_OPTION',**live.clean(r)) for r in audit if r['entry_time']==stamp and r['decision'] in ('ENTER','SWITCH')]
            assert first['actions']==expected,(day,profile,'replay parity')
            if profile in ('SMC58','SMC59'):assert first['actions']==[] and first['position'] is None
    print('DECEMBER PASS: exact removed losses; zero new entries or changed retained trades; live/restart parity passed.',flush=True)

def compare(task):
    day, g, previous = task
    old, _ = e.run_session(day, g, previous, 'SMC56')
    new, audit = e.run_session(day, g, previous, 'SMC57')
    key = lambda r: tuple(r[k] for k in ('date','signal_time','entry_time','side','setup'))
    baseline = {key(r): r for r in old}
    retained = {key(r): r for r in new}
    assert len(baseline)==len(old) and len(retained)==len(new), day
    assert retained.keys() <= baseline.keys(), ('new entry', day)
    for k, r in retained.items():
        for field in e.RESULT_COLUMNS:
            a,b=baseline[k][field],r[field]
            assert math.isclose(a,b,rel_tol=0,abs_tol=1e-6) if isinstance(a,(float,int)) else a==b, (day,k,field,a,b)
    removed=[r for k,r in baseline.items() if k not in retained]
    assert all(r['net']<0 for r in removed), ('winner removed',day)
    if day=='2026-12-01':
        assert any(r['setup']=='SMC_NEW_DOUBLE' and r['side']=='PE' and r['signal_time']=='13:51' and r['decision']=='FILTER_BLOCK' for r in audit)
        assert any(r['setup']=='CORE' and abs(r['net']-81.75)<1e-6 for r in new)
    return old,new,len(removed)

def main():
    tasks,_=e.sessions(sorted((e.ROOT/'data').glob('NIFTY_*_1min.csv')),use_packaged_coverage=True)
    old=[];new=[];removed=0
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for i,(a,b,n) in enumerate(pool.map(compare,tasks,chunksize=2),1):
            old.extend(a);new.extend(b);removed+=n
            if i%25==0 or i==len(tasks):print(f'Compared {i}/{len(tasks)} sessions',flush=True)
    def check(rows,expected):
        actual=(len(rows),sum(r['net']>0 for r in rows),sum(r['net']<0 for r in rows),round(sum(r['net'] for r in rows),2))
        print(actual,flush=True)
        assert actual==expected,(actual,expected)
    check(old,(1645,486,1159,15591.33))
    check(new,(1633,486,1147,15771.63))
    check([r for r in new if r['date'].startswith('2026-12')],(20,12,8,730.45))
    assert removed==12
    print('PASS: 12 original losses removed; zero new entries, winner changes or changed retained trades.',flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--december',action='store_true',help='Only December 2026; compare SMC56/57/58 and live restart parity')
    args=parser.parse_args()
    december() if args.december else main()
