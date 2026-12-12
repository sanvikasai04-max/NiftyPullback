"""Fresh, in-memory SMC56/57 trade regression; writes no result files."""
import sys
sys.dont_write_bytecode = True
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import math
import backtest as e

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

if __name__=='__main__':main()
