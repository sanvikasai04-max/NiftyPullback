# Experimental NIFTY Pullback + ICT V38 replay, 2023–2026.
# Requires the existing NIFTY_Terminal_Workspace/backtest/_engine/ and data/ CSVs.
# Historical original: 30301.18 points, before ICT retry + R1. Not a live-trading claim.
# No cached trades or date-based winning entries are used. A fitted local model is cached.
# The model is retrained on 2023–2025; 2023–2025 metrics are in-sample.
# Exact reference environment: numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0.
"""One-lot NIFTY research replay. Install as backtest/backtest.py alongside
_engine/ and sync_monthly_data.py in the existing NIFTY terminal workspace.

Run from the project root with python -B backtest/backtest.py.
This single-lot build always uses SMC56 with selective PB2 and bearish
5-minute OB Type B. At a +100 excursion the stop protects 50 gross points
from the next bar, retaining any tighter stop. Existing exits still apply.
Fresh signals can enter after an exit until the daily net reaches +100
or the entry time exceeds 14:30 IST. Both limits apply to switches too.
F1-F7, S1-S6 and widened F3/F4 are enabled for SMC56. A skipped order occupies a virtual position
until the ordinary exit or switch. Virtual trades never contribute to actual
PnL or daily profit locks. No additional command-line settings are required.
E1-E8 selective profit protection is enabled by default; E4-E8 protect a real
exit without releasing the original scheduling slot prematurely.
S7-S10 and refined Type 1/Type 2 continuation entries are enabled. S9-blocked
first pullbacks are tracked virtually for Type 1, without counting virtual PnL.
Re-entry + new selective protection: allow at most one additional ML-qualified ICT
entry, on the original side after the first ICT has closed at a loss.
R1: reject that retry only when within 3 minutes of exit, original MFE >=20,
reclaim <50%, and directional BOS is absent. No C26/C11 or new CLI flags.
ICT_SECOND_ENTRY_AFTER_WIN: one additional ML-qualified ICT entry in either
direction after the first ICT trade closes profitably. Total maximum two ICT
entries per day, never simultaneous; daily cap and baseline priority unchanged.
All amounts are index points. The engine deducts 2 points per closed trade.

Shared NIFTY signal and position engine. SMC56 reconstructed from archived source and feature snapshots. Historical research, not approved for live orders.
"""
from pathlib import Path
import sys, os
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, inspect, copy, math
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).resolve().parent/'_engine'))
import latest_engine as le
# Existing archived structural range gate (already bundled in _engine).
from pullback_engine import Bar, LocalSwings
from post_failure_gate import Failure, gate as failed_range_gate
from contextlib import contextmanager
import sequence as _pb_seq
import pending_test as _pb_pending
import pullback_engine as _pb_engine
import ownership as _pb_ownership
_PB_E = _pb_engine.E
E=1e-6

# Post-SMC56 experimental rules. Enabled by default for SMC56.
from dataclasses import dataclass, replace

@dataclass(frozen=True)
class StrategyOptions:
    enable_early_ifvg: bool = False
    enable_mss_delay: bool = False
    enable_episode_lock: bool = False
    enable_hybrid_sl: bool = False
    # Internal research options; the normal SMC56 profile enables both below.
    structural_sl: str = "off"  # off | all | support
    enable_ssl6: bool = False
    enable_core_failure_protection: bool = False
    max_core_pullbacks: int = 0  # 0 = no additional cap
    enable_open_price_pullback_1: bool = False
    enable_open_price_pullback_2: bool = False
    enable_reversal_near_sl: bool = False
    enable_f1: bool = False
    enable_f2: bool = False
    enable_f3_f7: bool = False  # Final order filters; off only for comparison replay
    disable_r18: bool = False  # Research only: selectively bypass original R18 second-pullback veto
    selective_pb2: bool = False
    htf_pe_direct: bool = False
    exit_rule: str = 'original'
    fixed_entries: bool = False
    daily_lock_100: bool = False
    cutoff_1430: bool = False
    enable_structure_filters: bool = False
    enable_profit_e1_e3: bool = False
    enable_profit_e4_e6: bool = False
    enable_profit_e7: bool = False
    enable_second_pullback_bos: bool = False  # Optional post-BOS PB2 candidate
    enable_s7: bool = False
    enable_s8: bool = False
    enable_e8: bool = False
    enable_s9: bool = False
    enable_s10: bool = False
    enable_failed_pullback_continuation: bool = False
    enable_internal_bos_continuation: bool = False
    continuation_major_wing: int = 8
    continuation_internal_wing: int = 1
    continuation_body: float = .6
    continuation_bos_body: float = .6
    continuation_bos_atr: float = .1
    continuation_fvg_retest: bool = False
    continuation_htf_displacement: float = 0.
    continuation_break_atr: float = .1
    continuation_window: int = 20
    continuation_room_r: float = 1.

# Preserve the four original enabled options; add support-only Structural SL + SSL6.
DEFAULT_OPTIONS = StrategyOptions(True, True, True, True,
                                  structural_sl="support", enable_ssl6=True,
                                  enable_core_failure_protection=False, max_core_pullbacks=3,
                                  enable_open_price_pullback_1=True, enable_open_price_pullback_2=True,
                                  enable_reversal_near_sl=True,
                                  enable_f1=True, enable_f2=True, enable_f3_f7=True,
                                  # Single-lot strategy: selective entries and profit protection.
                                  selective_pb2=True, htf_pe_direct=True,
                                  exit_rule='lock50', fixed_entries=False,
                                  daily_lock_100=True, cutoff_1430=True,
                                  enable_structure_filters=True, enable_profit_e1_e3=True,
                                  enable_profit_e4_e6=True, enable_profit_e7=True,
                                  enable_s7=True, enable_s8=True, enable_e8=True,
                                  enable_s9=True, enable_s10=True,
                                  enable_failed_pullback_continuation=True,
                                  enable_internal_bos_continuation=True)
CORE_OPTIONS = StrategyOptions()
EARLY_IFVG_SETUP = 'SMC_NEW_EARLY_IFVG'
OPEN_PRICE_PULLBACK_1 = 'open_price_pullback_1'
OPEN_PRICE_PULLBACK_2 = 'open_price_pullback_2'
OPEN_PRICE_SETUPS = {1: OPEN_PRICE_PULLBACK_1, 2: OPEN_PRICE_PULLBACK_2}
REVERSAL_NEAR_SL_MAX_ORIGINAL_RISK = 12.0
REVERSAL_NEAR_SL_MAX_EXTRA = 3.0


def setup_family(row):
    # Separate public setup names; retain the tested CORE exit-policy family.
    return row.get('setup_family', row['setup'])

def qualifying_directional_fvg_edge(data, i, side):
    o,h,l,c,t,ix=data
    sign=1 if side=='CE' else -1
    H=h if sign==1 else -l; L=l if sign==1 else -h; C=sign*c
    for j in range(i,max(2,i-9)-1,-1):
        edge=H[j-2]
        if L[j]>edge+E and not np.any(C[j+1:i+1]<edge-E):
            return float(sign*edge)
    return None

def hybrid_row(r, data, enabled=True):
    """Extend only to a qualifying nearby structural boundary (max +5)."""
    if not enabled:
        return r
    o, h, l, c, t, ix = data
    if r['side'] not in ('CE', 'PE'):
        return r
    s = 1 if r['side'] == 'CE' else -1
    old_sl = float(r['sl'])
    risk = s * (r['entry'] - old_sl)
    if risk < 20 - E:
        return r
    i = ix.get(r['signal_time'])
    j = ix.get(r['reference'])
    if i is None or j is None or j > i:
        return r
    H = h if s == 1 else -l
    L = l if s == 1 else -h
    C = s * c
    z = s * old_sl
    ref = L[j]
    # All valid directional FVGs in the last ten completed candles.
    zones = [
        H[q - 2]
        for q in range(max(2, i - 9), i + 1)
        if L[q] > H[q - 2] + E
        and min(C[q:i + 1]) >= H[q - 2] - E
    ]
    if not zones or ref >= z - E:
        return r
    # A distant zone qualifies FVG presence but cannot widen the stop.
    relevant = [x for x in zones if z - 4.95 <= x < z]
    target = min([ref] + relevant) - 0.05
    extra = z - target
    if not 0 < extra <= 5 + E:
        return r
    return dict(r, sl=s * target, original_sl=old_sl,
                original_risk=risk, extra_sl=extra,
                hybrid_risk=risk + extra, hybrid_sl_applied=True)


def _original_early_ifvg_candidates(day,d):
    """Reconstructed causal detector; exact archived experimental parity unverified."""
    o,h,l,c,t,ix=d; N=len(t); out=[]
    A=np.array([max(E,np.mean((h-l)[max(0,i-10):i])) if i else max(E,h[0]-l[0]) for i in range(N)])
    first=next((i for i in range(1,N-1) if c[i]>h[0]+E or c[i]<l[0]-E),None)
    if first is None:return out
    s=-1 if c[first]>h[0] else 1
    H=h if s==1 else -l; L=l if s==1 else -h; C=s*c; O=s*o
    opening=L[0]
    failure=next((i for i in range(first+1,N-1) if C[i]>opening+E),None)
    if failure is None or t[failure]>'09:45':return out
    # Opposing FVG must belong to the opening displacement. Freeze its bounds.
    zones=[(H[j],L[j-2],j) for j in range(max(2,first),failure+1)
           if H[j]<L[j-2]-E and O[j-1]>C[j-1] and H[j]<=opening+A[j] and L[j-2]>=opening-A[j]]
    for lo,hi,j in zones:
        inv=next((k for k in range(max(j+1,failure),min(N-1,failure+6))
                  if C[k]>hi+.1*A[k] and C[k]-O[k]>=.8*A[k]),None)
        if inv is None:continue
        touched=False; swept=False; ref=None
        for i in range(inv+1,N-1):
            if t[i]>'11:45':break
            if C[i]<lo-.1*A[i]-E:break
            if L[i]<=hi+E and H[i]>=lo-E:touched=True
            # Prior major adverse pivot, confirmed before sweep candle.
            piv=[p for p in range(5,i-5) if L[p]<min(L[p-5:p]) and L[p]<=min(L[p+1:p+6])]
            if touched and piv and L[i]<L[piv[-1]]-E and C[i]>L[piv[-1]]+E:swept=True
            if touched and C[i]<O[i]-E and C[i-1]>O[i-1]+E and L[i]<L[i-1]-E:ref=i
            if not (touched and swept and ref is not None and i>ref and C[i]>O[i]+E and C[i]>H[ref]+E):continue
            risk_signal=C[i]-L[i]; risk=s*o[i+1]-L[i]; body=C[i]-O[i]
            room=max(H[inv:i])-C[i]
            if risk_signal<=E or room<4*risk_signal or hi-lo<.75*A[i] or not 0<risk<=25 or risk/A[i]>2.5:continue
            side='CE' if s==1 else 'PE'
            out.append(dict(date=day,signal_time=t[i],entry_time=t[i+1],side=side,pullback=1,entry=o[i+1],sl=s*L[i],reference=t[ref],setup=EARLY_IFVG_SETUP,rules='',F_matches='',J_matches='',qualified=True,A=A[i],body_A=body/A[i],bodypct=body/max(E,H[i]-L[i]),daypos=(C[i]-min(L[:i+1]))/max(A[i],max(H[:i+1])-min(L[:i+1])),clpos20=(C[i]-min(L[max(0,i-20):i+1]))/max(A[i],max(H[max(0,i-20):i+1])-min(L[max(0,i-20):i+1])),risk_A=risk/A[i],compressed_entry=False,consolidation_veto=False,range_rejection_matches='',ifvg_age=i-inv))
            ref=None
    return list({(r['signal_time'],r['side']):r for r in out}.values())

def _multi_candle_early_ifvg_candidates(day,d):
    """Reconstructed causal detector; exact archived experimental parity unverified."""
    o,h,l,c,t,ix=d; N=len(t); out=[]
    A=np.array([max(E,np.mean((h-l)[max(0,i-10):i])) if i else max(E,h[0]-l[0]) for i in range(N)])
    first=next((i for i in range(1,N-1) if c[i]>h[0]+E or c[i]<l[0]-E),None)
    if first is None:return out
    s=-1 if c[first]>h[0] else 1
    H=h if s==1 else -l; L=l if s==1 else -h; C=s*c; O=s*o
    opening=L[0]
    failure=next((i for i in range(first+1,N-1) if C[i]>opening+E),None)
    if failure is None or t[failure]>'09:45':return out
    # Opposing FVG must belong to the opening displacement. Freeze its bounds.
    zones=[(H[j],L[j-2],j) for j in range(max(2,first),failure+1)
           if H[j]<L[j-2]-E and O[j-1]>C[j-1] and H[j]<=opening+A[j] and L[j-2]>=opening-A[j]]
    for lo,hi,j in zones:
        inv=next((k for k in range(max(j+1,failure),min(N-1,failure+6))
                  if C[k]>hi+.1*A[k] and C[k]-O[k]>=.8*A[k]),None)
        if inv is None:continue
        touched=False; swept=False; ref=None; sweep_i=None; retest_ref=None
        for i in range(inv+1,N-1):
            if t[i]>'11:45':break
            if C[i]<lo-.1*A[i]-E:break
            if L[i]<=hi+E and H[i]>=lo-E:touched=True
            # Prior major adverse pivot, confirmed before sweep candle.
            piv=[p for p in range(5,i-5) if L[p]<min(L[p-5:p]) and L[p]<=min(L[p+1:p+6])]
            if touched and piv and L[i]<L[piv[-1]]-E and C[i]>L[piv[-1]]+E:
                swept=True; sweep_i=i
            if touched and C[i]<O[i]-E and C[i-1]>O[i-1]+E and L[i]<L[i-1]-E:ref=i
            # After a major sweep, a separate mitigation candle can establish
            # the end of a multi-candle opposing pullback.
            if sweep_i is not None and i>=sweep_i and C[i]<O[i]-E and L[i]<=hi+E and H[i]>=lo-E:
                retest_ref=i
            refs=[q for q in (ref,retest_ref) if q is not None and q<i and C[i]>H[q]+E]
            if not (touched and swept and refs and C[i]>O[i]+E):continue
            selected_ref=ref if ref in refs else retest_ref
            risk_signal=C[i]-L[i]; risk=s*o[i+1]-L[i]; body=C[i]-O[i]
            room=max(H[inv:i])-C[i]
            if risk_signal<=E or room<4*risk_signal or hi-lo<.75*A[i] or not 0<risk<=25 or risk/A[i]>2.5:continue
            side='CE' if s==1 else 'PE'
            out.append(dict(date=day,signal_time=t[i],entry_time=t[i+1],side=side,pullback=1,entry=o[i+1],sl=s*L[i],reference=t[selected_ref],setup=EARLY_IFVG_SETUP,rules='',F_matches='',J_matches='',qualified=True,A=A[i],body_A=body/A[i],bodypct=body/max(E,H[i]-L[i]),daypos=(C[i]-min(L[:i+1]))/max(A[i],max(H[:i+1])-min(L[:i+1])),clpos20=(C[i]-min(L[max(0,i-20):i+1]))/max(A[i],max(H[max(0,i-20):i+1])-min(L[max(0,i-20):i+1])),risk_A=risk/A[i],compressed_entry=False,consolidation_veto=False,range_rejection_matches='',ifvg_age=i-inv))
            ref=None; retest_ref=None
    return list({(r['signal_time'],r['side']):r for r in out}.values())

def early_ifvg_candidates(day,d):
    """Preserve original candidates, supplement with multi-candle mitigation."""
    rows = _multi_candle_early_ifvg_candidates(day,d)
    by = {(r['signal_time'],r['side']):r for r in rows}
    for r in _original_early_ifvg_candidates(day,d):
        by[r['signal_time'],r['side']] = r
    o,h,l,c,t,ix=d
    accepted=[]
    for r in by.values():
        i=ix[r['signal_time']]; s=1 if r['side']=='CE' else -1
        L=l if s==1 else -h; C=s*c
        # A major liquidity sweep must belong to the confirmation sequence,
        # not a stale event earlier in the morning. Confirmed 5/5 pivots only.
        fresh=False
        for k in range(i,max(5,i-2)-1,-1):
            piv=[p for p in range(5,k-5) if L[p]<min(L[p-5:p]) and L[p]<=min(L[p+1:p+6])]
            if piv and L[k]<L[piv[-1]]-E and C[k]>L[piv[-1]]+E:
                fresh=True;r['early_sweep_age']=i-k;break
        if fresh:accepted.append(r)
    return sorted(accepted,key=lambda r:(r['signal_time'],r['side']))

def build_failed_episode(data, pivots, position, failure_index, last_completed_index):
    """Freeze the confirmed outer parent range after a failed reversal.

    Use only width-8 pivots confirmed by ``last_completed_index``. Prefer the
    outermost high/low formed in the 90 bars leading up to the failure. If
    that recent window does not contain both sides, fall back to the latest
    confirmed high/low pair from the full available history.
    """
    known = [
        p for p in pivots
        if p[0] + 8 <= last_completed_index
    ]
    recent = [
        p for p in known
        if p[0] >= failure_index - 90
    ]
    highs = [p for p in recent if p[1] == 1]
    lows = [p for p in recent if p[1] == -1]

    if highs and lows:
        parent_high = max(float(p[2]) for p in highs)
        parent_low = min(float(p[2]) for p in lows)
    else:
        highs = [p for p in known if p[1] == 1]
        lows = [p for p in known if p[1] == -1]
        if not highs or not lows:
            return None
        parent_high = float(highs[-1][2])
        parent_low = float(lows[-1][2])

    if parent_high <= parent_low:
        return None

    return dict(
        side=position.r['side'],
        parent_high=parent_high,
        parent_low=parent_low,
        buffer=0.1 * position.r['A'],
        failure_index=failure_index,
        last_processed_index=last_completed_index,
        direction=0,
        count=0,
        impulse=None,
        ref=None,
    )

def update_structural_episode(data,i,ep):
    if i<=ep['last_processed_index']:return ep,False
    ep['last_processed_index']=i
    o,h,l,c,t,ix=data
    sign=1 if c[i]>ep['parent_high']+ep['buffer'] else -1 if c[i]<ep['parent_low']-ep['buffer'] else 0
    if not sign:
        ep.update(direction=0,count=0,impulse=None,ref=None);return ep,False
    if sign!=ep['direction']:
        ep.update(direction=sign,count=1,impulse=None,ref=None);return ep,False
    ep['count']+=1
    H=h if sign==1 else -l; L=l if sign==1 else -h; C=sign*c; O=sign*o
    if ep['count']==2:ep['impulse']=max(H[i-1:i+1]);return ep,False
    if ep['ref'] is None:
        if C[i]<O[i]-E and C[i-1]>O[i-1]+E and L[i]<L[i-1]-E:
            ep['ref']=float(H[i])
        else:ep['impulse']=max(ep['impulse'],H[i])
    elif C[i]>O[i]+E and C[i]>max(ep['ref'],ep['impulse'])+E:
        return None,True
    return ep,False


C = {'entry_rules': [['REVERSAL', 'opposing_sweep_confirmed', [['oppsweepage5', '<=', 20], ['oppbos5', '>=', 1], ['oppreclaim5', '<=', 0], ['oppdist5', '>=', 1]]], ['SWEEP', 'external_rejection', [['ext_sweep15', '>=', 1], ['pos15', '>=', 0.8], ['room15', '>=', 0]]], ['SWEEP', 'failed_zone', [['failed_zone30', '>=', 1], ['support', '<=', 0]]]], 'exit': ['SWEEP', 'range15', 15, 10, 1.0, 'exit'], 'htf_rules': [['REVERSAL', 'opposing_zone', [['FVG30_room', '<=', 0.5], ['FVG30_room', '>=', -2], ['FVG30_support', '<=', 0]]], ['CORE', 'opposing_zone', [['OB5_room', '<=', 1], ['OB5_room', '>=', -2], ['adverse_body5', '>=', 0.65]]]], 'entries': 1615, 'wins': 422, 'losses': 1193, 'net': 9552.799384999998, 'delta': 454.1499999999978, 'winner_changed': 0, 'winner_harmed': 0, 'new': 0, 'new_losses': 0, 'worse': 0, 'dec_exact': True, 'same': 1614, 'target_delta': 334.8000000000004, 'target_loss_reduced': 20}


WINNER_SAFE = [{'setup': 'SMC_NEW_RANGE', 'conditions': [['daypos', '>=', 0.9], ['failed_attempts10', '>=', 3]], 'improvement': 368.902}, {'setup': 'SMC_NEW_RANGE', 'conditions': [['break_A', '<=', 0.5], ['range_width', '>=', 3]], 'improvement': 174.15}, {'setup': 'SMC_NEW_RANGE', 'conditions': [['failed_attempts10', '>=', 3], ['overextension10', '>=', 4]], 'improvement': 49.39999999999999}, {'setup': 'SMC_NEW_RANGE', 'conditions': [['failed_attempts20', '>=', 3], ['ref_range_A', '>=', 1.5]], 'improvement': 78.45}, {'setup': 'SMC_NEW_RANGE', 'conditions': [['age', '>=', 12], ['failed_attempts10', '>=', 3]], 'improvement': 20.15}]

NEXT_SMC = [{'setup': 'SMC_NEW_DOUBLE', 'conditions': [['prior_touch_count', '>=', 4], ['overextension10', '>=', 4]], 'improvement': 125.7}, {'setup': 'SMC_NEW_DOUBLE', 'conditions': [['level_extension', '>=', 1], ['range_rejects20', '>=', 2]], 'improvement': 101.05000000000001}, {'setup': 'SMC_NEW_DOUBLE', 'conditions': [['pullback_age', '>=', 4], ['efficiency10', '<=', 0.3]], 'improvement': 45.05}, {'setup': 'SMC_NEW_DOUBLE', 'conditions': [['level_extension', '>=', 3], ['failed_attempts10', '>=', 4]], 'improvement': 41.10000000000001}, {'setup': 'SMC_NEW_FVG', 'conditions': [['break_A', '<=', 0.5], ['origin_eff', '<=', 0.15]], 'improvement': 74.39999999999998}, {'setup': 'SMC_NEW_FVG', 'conditions': [['break_A', '<=', 0.5], ['level_extension', '>=', 1]], 'improvement': 25.800000000000004}, {'setup': 'SMC_NEW_FVG', 'conditions': [['ref_level_dist', '<=', -0.5], ['adverse_body5m3', '>=', 0.5]], 'improvement': 52.0}, {'setup': 'SMC_NEW_FVG', 'conditions': [['opp_since_origin', '>=', 0.7], ['age', '>=', 5]], 'improvement': 39.5988}, {'setup': 'SMC_NEW_RANGE', 'conditions': [['ref_level_dist', '<=', 0], ['failed_attempts10', '>=', 2]], 'improvement': 99.15}, {'setup': 'SMC_NEW_RANGE', 'conditions': [['pullback_age', '>=', 5], ['daypos', '>=', 0.85]], 'improvement': 85.85}, {'setup': 'SMC_NEW_RANGE', 'conditions': [['ref_level_dist', '<=', 0], ['failed_attempts20', '>=', 5]], 'improvement': 27.55}, {'setup': 'SMC_NEW_RANGE', 'conditions': [['prior_close_beyond', '>=', 2], ['daypos', '>=', 0.85]], 'improvement': 59.6}]

EXTENDED = [['CB-A', 'SWEEP_MSS_OB'], ['CB-D', 'SWEEP_MSS_FVG'], ['CB-E', 'CORE'], ['CB-E', 'SMC_NEW_DOUBLE'], ['CB1', 'SWEEP_MSS_OB'], ['CB3', 'SMC_NEW_DOUBLE'], ['DB2', 'CORE'], ['DB4', 'CORE'], ['FV1', 'SWEEP_MSS_FVG'], ['FV3', 'SWEEP_MSS_FVG'], ['SMC20', 'CORE'], ['SMC22', 'SWEEP_MSS_FVG']]

ROUND_RULES = {2: [['SMC32', 'REVERSAL_PULLBACK_RELEASE', [['progress', '<=', 0], ['refwick', '<=', 0.1]]], ['SMC35', 'SWEEP_MSS_FVG', [['daypos', '>=', 0.85], ['shift', '<=', 0.8]]], ['SMC35', 'SWEEP_MSS_FVG', [['daypos', '>=', 0.85], ['eff', '<=', 0.25]]], ['SMC32', 'REVERSAL_PULLBACK_RELEASE', [['opposition', '>=', 0.65], ['close_break', '<=', 0.5]]]], 4: [['SMC31', 'CORE', [['fail', '>=', 3], ['shift', '<=', 0.8], ['overlap', '>=', 0.65]]], ['SMC37', 'CORE', [['prior_break', '<=', 0], ['fail', '>=', 3], ['shift', '<=', 0.5]]], ['SMC34', 'ALL', [['opp_gap_room', '<=', 0.5], ['shift', '<=', 0.8], ['fail', '>=', 3]]], ['SMC31', 'ALL', [['fail', '>=', 3], ['shift', '<=', 0.8], ['prior_room', '>=', 1]]]], 5: [['SMC38', 'ALL', [['ob_dist', '<=', 0.5], ['ob_strength', '>=', 1.5], ['shift', '<=', 0.8]]], ['SMC40', 'SMC_NEW_DOUBLE', [['internal_trap', '>=', 1], ['protected_room', '>=', 0.5], ['eff', '<=', 0.3]]]], 6: [['SMC39', 'ALL', [['protected_failed', '>=', 1], ['opp_bos', '>=', 1], ['shift', '<=', 0.8]]]], 7: [['SMC46-B', 'CORE', [['failed_pullbacks', '>=', 1], ['delay', '>=', 3], ['progress', '<=', 0]]], ['SMC43-B', 'ALL', [['failed_fvg', '>=', 1], ['protected_failed', '>=', 1], ['shift', '<=', 0.8], ['eff', '<=', 0.3]]], ['SMC46-B', 'ALL', [['failed_pullbacks', '>=', 1], ['delay', '>=', 3], ['opposition', '>=', 0.65]]]], 8: [['SMC50', 'REVERSAL_PULLBACK_RELEASE', [['htf_failed_fvg', '>=', 1], ['htf_opp_fvg', '<=', 0.25], ['eff', '<=', 0.2]]], ['SMC49', 'CORE', [['htf_opp_sweep', '>=', 1], ['htf_range_overlap', '>=', 0.75], ['overlap', '>=', 0.65]]], ['SMC49', 'CORE', [['htf_opp_sweep', '>=', 1], ['fail', '>=', 2], ['overlap', '>=', 0.65]]]], 9: [['SMC55', 'ALL', [['double_sweep', '>=', 1], ['fail', '>=', 2], ['refwick', '<=', 0.2]]]], 10: [['SMC56', 'ALL', [['pd_trap', '>=', 1], ['pd_dist', '<=', 0.5], ['refwick', '<=', 0.2]]]]}

Q7=[(s,'failedbreak',[(f'failedbreak{n}_room','<=',r),(f'failedbreak{n}_age','<=',a),('support','<=',0)]) for s,n,r,a in [('ALL',60,1,5),('ALL',30,1,5),('REVERSAL',15,.5,10)]]
Q9=[('CORE',[('protected8','>=',1),('age8','<=',30),('retrace8','>=',.79),('room8','>=',.5),('support','<=',0)]),('ALL',[('pd_failed_retest','>=',1),('pd_age','<=',60),('pd_room','>=',0),('pd_room','<=',.5)]),('CORE',[('protected5','>=',1),('age5','<=',15),('compression5','<=',.1),('room5','>=',1),('support','<=',0)])]


# Source: smc_rules.py :: Base
class Base(le.ProtectedPosition):
 def __init__(self,r,k,mode):
  super().__init__(r,k,mode);self.lock=le.LOCK_CONFIG if le.scopeok(dict(r,setup=setup_family(r)),le.LOCK_SCOPE) else None
  self.original_stop=r['sl'];self.pre_original_sl_mfe=0.;self.original_sl_hit=False
 def close_bar(self,o,h,l,c,i):
  if i>self.k and not self.original_sl_hit:
   s=self.s;adv=l[i] if s==1 else h[i]
   self.pre_original_sl_mfe=max(self.pre_original_sl_mfe,self.peak,max(0.,s*((h[i] if s==1 else l[i])-self.entry)))
   if s*(adv-self.original_stop)<=E:self.original_sl_hit=True
  super().close_bar(o,h,l,c,i)
  if self.pending or self.lock is None:return
  a,b,kind,v=self.lock;s=self.s
  if self.peak<a-E or s*(c[i]-self.entry)<b-E or s*(self.stop-self.entry)>=b-E:return
  if le.condition(kind,v,o,h,l,c,i,self.k,s,self.peak,self.entry,self.r['A']):self.stop=self.entry+s*b;self.sr='STRUCTURAL_MIN_PROFIT_LOCK'


# Source: external_smc_rules.py :: dayfeatures
def dayfeatures(d,pdhl,s,needed):
 o,h,l,c,t,ix=d; O=s*o;C=s*c;H=h if s==1 else -l;L=l if s==1 else -h
 # Events available only after candle completion. A confirmed pivot has two/five right bars.
 A=np.array([np.mean((h-l)[max(0,i-10):i]) if i else h[0]-l[0] for i in range(len(t))]);A=np.maximum(A,E)
 piv={k:([j for j in range(k,len(t)-k) if H[j]>max(H[j-k:j]) and H[j]>=max(H[j+1:j+k+1])],[j for j in range(k,len(t)-k) if L[j]<min(L[j-k:j]) and L[j]<=min(L[j+1:j+k+1])]) for k in [2,5,8]}
 # Same/opposite FVGs, invalidation and subsequent retest. No zone from future candles.
 zones=[];failed=[];opposite_sweep={};sweep={};out={}
 for i in range(len(t)):
  f={};a=A[i];
  if i>=2:
   if L[i]>H[i-2]+.1*a and C[i-1]-O[i-1]>=.8*A[i-1] and (C[i-1]-O[i-1])/max(E,H[i-1]-L[i-1])>=.6:zones.append([1,H[i-2],L[i],i])
   if H[i]<L[i-2]-.1*a and O[i-1]-C[i-1]>=.8*A[i-1] and (O[i-1]-C[i-1])/max(E,H[i-1]-L[i-1])>=.6:zones.append([-1,H[i],L[i-2],i])
  live=[]
  for direction,lo,hi,j in zones:
   if i-j>60:continue
   if direction==1 and C[i]<lo-E:failed.append([1,lo,hi,i,0])
   elif direction==-1 and C[i]>hi+E:failed.append([-1,lo,hi,i,0])
   else:live.append([direction,lo,hi,j])
  zones=live
  failed=[z for z in failed if i-z[3]<=30 and z[4]!=-1]
  for z in failed:
   direction,lo,hi,j,ret=z
   if i<=j or i-j>30 or ret==-1:continue
   if direction==1:
    if C[i]>hi+E:z[4]=-1
    elif H[i]>=lo and C[i]<lo and C[i]<O[i]:z[4]=i
   else:
    if C[i]<lo-E:z[4]=-1
    elif L[i]<=hi and C[i]>hi and C[i]>O[i]:z[4]=i
  for k,(hh,ll) in piv.items():
   ph=[j for j in hh if j+k<i];pl=[j for j in ll if j+k<i]
   # freeze prior pivot and counter-pivot at sweep; no lookahead
   if ph and pl:
    p=pl[-1];q=ph[-1]
    if L[i]<L[p]-E and C[i]>L[p]+E and q>p:sweep[k]=(i,H[q],L[i],L[p])
    if H[i]>H[q]+E and C[i]<H[q]-E and p>q:opposite_sweep[k]=(i,L[p],H[i],H[q])
   if i in needed and k in sweep:
    j,bos,ext,lev=sweep[k];f[f'sweepage{k}']=i-j;f[f'nobos{k}']=float(max(C[j:i+1])<=bos+E);f[f'sweepbroken{k}']=float(min(L[j:i+1])<ext-E);f[f'bosroom{k}']=(bos-C[i])/a
   if i in needed and k in opposite_sweep:
    j,bos,ext,lev=opposite_sweep[k];f[f'oppsweepage{k}']=i-j;f[f'oppbos{k}']=float(min(C[j:i+1])<bos-E);f[f'oppreclaim{k}']=float(max(C[j:i+1])>ext+E);f[f'oppdist{k}']=(ext-C[i])/a
  if pdhl:
   ph,pl=pdhl;upper=ph if s==1 else -pl
   if H[i]>upper+E and C[i]<upper-E:opposite_sweep['pd']=(i,upper,H[i],upper)
  if i not in needed:continue
  same=[z for z in zones if z[0]==1 and z[3]<i];opp=[z for z in zones if z[0]==-1 and z[3]<i and z[2]>=C[i]]
  f['opproom']=min([(z[1]-C[i])/a for z in opp],default=99.)
  f['support']=float(any(L[i]<=z[2] and C[i]>z[2] for z in same))
  for age in [5,10,20,30]:
   f[f'ifvg_adverse{age}']=float(any(z[0]==1 and z[4]>0 and 0<=i-z[4]<=age and i-z[3]<=30 and C[i]<z[1] for z in failed))
   f[f'ifvg_favour{age}']=float(any(z[0]==-1 and z[4]>0 and 0<=i-z[4]<=age and i-z[3]<=30 and C[i]>z[2] for z in failed))
   f[f'failed_zone{age}']=float(any(z[0]==1 and 0<=i-z[3]<=age and z[4]!=-1 and C[i]<z[1] for z in failed))
  if pdhl:
   ph,pl=pdhl;upper=ph if s==1 else -pl;lower=pl if s==1 else -ph
   if H[i]>upper+E and C[i]<upper-E:opposite_sweep['pd']=(i,upper,H[i],upper)
   if 'pd' in opposite_sweep:
    j,_,ext,lev=opposite_sweep['pd'];f['pdsweepage']=i-j;f['pdunreclaimed']=float(max(C[j:i+1])<lev+E);f['pdroom']=(lev-C[i])/a
   f['pd_dist']=(upper-C[i])/a
  for n in [15,30,60]:
   if i<n:continue
   hi=max(H[i-n:i]);lo=min(L[i-n:i]);f[f'pos{n}']=(C[i]-lo)/max(E,hi-lo);f[f'room{n}']=(hi-C[i])/a
   f[f'eff{n}']=abs(C[i]-C[i-n])/max(E,np.abs(np.diff(C[i-n:i+1])).sum())
   f[f'ext_sweep{n}']=float(any(H[j]>max(H[j-n:j])+E and C[j]<max(H[j-n:j])-E and max(C[j:i+1])<max(H[j-n:j])+E for j in range(max(n,i-10),i+1)))
  out[i]=f
 return out


# Source: external_smc_rules.py :: matches
def matches(r,q):
 sc,name,conds=q;f=r['external'];setup=r['setup']
 if not (sc=='ALL' or sc==setup or sc=='REVERSAL' and setup in ['REVERSAL_PULLBACK_RELEASE','STRUCTURE_REVERSAL','CISD_RECLAIM'] or sc=='SWEEP' and setup.startswith('SWEEP_')):return False
 return le.matches(f,conds)


# Source: htf_zones.py :: htf
def htf(d,rows):
 o,h,l,c,t,ix=d
 for step in [5,15,30]:
  O=o[::step];H=h.reshape(-1,step).max(1) if len(h)%step==0 else h[:len(h)//step*step].reshape(-1,step).max(1);L=l[:len(H)*step].reshape(-1,step).min(1);C=c[step-1:len(H)*step:step];O=O[:len(H)];A=np.maximum(E,np.array([np.mean((H-L)[max(0,j-5):j]) if j else H[0]-L[0] for j in range(len(H))]));zones=[]
  # Zone creation requires displacement. OB uses the last opposing candle before the displacement, with a break of preceding 3 bars.
  for j in range(2,len(H)):
   for s in [1,-1]:
    hh=H if s==1 else -L;ll=L if s==1 else -H;cc=s*C;oo=s*O
    if ll[j]>hh[j-2]+.1*A[j] and cc[j-1]-oo[j-1]>=.8*A[j-1] and (cc[j-1]-oo[j-1])/max(E,hh[j-1]-ll[j-1])>=.6:zones.append(('FVG',s,hh[j-2],ll[j],j))
    if j>=3 and cc[j]>max(hh[j-3:j]) and cc[j]-oo[j]>=A[j] and (cc[j]-oo[j])/max(E,hh[j]-ll[j])>=.65:
     q=next((k for k in range(j-1,max(-1,j-5),-1) if cc[k]<oo[k]),None)
     if q is not None:zones.append(('OB',s,ll[q],hh[q],j))
  for r in rows:
   if not r['qualified']:continue
   i=ix[r['signal_time']];n=(i+1)//step;s=1 if r['side']=='CE' else -1;price=s*c[i];a=max(E,r['A']);f=r.setdefault('htf',{});tag=str(step)
   for kind in ['FVG','OB']:
    opp=[];same=[];invalid=[]
    for typ,sd,lo,hi,j in zones:
     if typ!=kind or j>=n or n-j>20:continue
     start=(j+1)*step;end=i+1;cc=sd*c[start:end];hh=(h if sd==1 else -l)[start:end];ll=(l if sd==1 else -h)[start:end]
     broken=any(cc<lo-E)
     if sd==s:
      if broken:invalid.append((lo,hi,j))
      elif price>=lo:same.append((lo,hi,j))
     elif not broken and -lo>=price:opp.append((-hi,-lo,j))
    name=kind+tag
    f[name+'_room']=min([(z[0]-price)/a for z in opp],default=99.)
    f[name+'_inside']=float(any(z[0]<=price<=z[1] for z in opp))
    f[name+'_support']=float(any((l[i] if s==1 else -h[i])<=z[1] and price>z[1] for z in same))
    f[name+'_near_support']=float(any(0<=price-z[1]<=2*a for z in same))
    f[name+'_failed']=float(any(0<=n-z[2]<=3 and price<z[0] for z in invalid))
   if n>=4:
    hh=H[:n] if s==1 else -L[:n];ll=L[:n] if s==1 else -H[:n];cc=s*C[:n];oo=s*O[:n];f['adverse'+tag]=float(np.all(np.diff(hh[-4:])<0) and np.all(np.diff(ll[-4:])<0));f['range_room'+tag]=(max(hh[-4:])-price)/a;f['adverse_body'+tag]=np.maximum(oo[-4:]-cc[-4:],0).sum()/max(E,np.abs(oo[-4:]-cc[-4:]).sum())
 return rows


# Source: htf_zones.py :: hit
def hit(r,q):
 sc,_,conds=q;z=r['setup'];return (sc=='ALL' or sc==z or sc=='REVERSAL' and z in ['REVERSAL_PULLBACK_RELEASE','STRUCTURE_REVERSAL','CISD_RECLAIM'] or sc=='SWEEP' and z.startswith('SWEEP_')) and le.matches(r.get('htf',{}),conds)


# Source: continuation_rules.py :: features
def features(d,rows,pdhl):
 o,h,l,c,t,ix=d;A=np.maximum(E,np.array([np.mean((h-l)[max(0,i-10):i]) if i else h[0]-l[0] for i in range(len(t))]));
 for s in [1,-1]:
  H=h if s==1 else -l;L=l if s==1 else -h;C=s*c;O=s*o
  rr={ix[r['signal_time']]:r for r in rows if r['qualified'] and (r['side']=='CE')==(s==1)}
  if not rr:continue
  pivH=[j for j in range(3,len(t)-3) if H[j]>max(H[j-3:j]) and H[j]>=max(H[j+1:j+4])];pivL=[j for j in range(3,len(t)-3) if L[j]<min(L[j-3:j]) and L[j]<=min(L[j+1:j+4])]
  ranges={n:[] for n in [15,30,60]};pd_events=[];zones=[]
  for i in range(max(rr)+1):
   a=A[i]
   if i>=2 and L[i]>H[i-2]+.1*a and C[i-1]-O[i-1]>=.8*A[i-1] and (C[i-1]-O[i-1])/max(E,H[i-1]-L[i-1])>=.6:zones.append((H[i-2],L[i],i))
   zones=[z for z in zones if i-z[2]<=60 and C[i]>=z[0]-E]
   for n,ev in ranges.items():
    if i>=n:
     low=min(L[i-n:i]);high=max(H[i-n:i]);
     # Freeze prior external range on displacement break; wait for a separate retest.
     if C[i]<low-E and C[i-1]>=low and O[i]-C[i]>=.8*a:ev.append([i,low,0,0])
     if C[i]>high+E and C[i-1]<=high and C[i]-O[i]>=.8*a:ev.append([i,high,1,0])
    for z in ev:
     j,lev,kind,status=z
     if i<=j or status<0:continue
     if kind==0:
      if C[i]>lev+.25*a:z[3]=-1
      elif H[i]>=lev-.25*a and C[i]<lev and C[i]<O[i]:z[3]=i
     else:
      # failed bullish breakout, then resistance retest after close back inside
      if status==0 and C[i]<lev-E:z[3]=1 # failed state marker
      elif status==1 and H[i]>=lev-.25*a and C[i]<lev and C[i]<O[i]:z[3]=i
      elif status>0 and C[i]>lev+.25*a:z[3]=-1
    ranges[n]=[z for z in ev if i-z[0]<=30 and z[3]>=0]
   if pdhl:
    upper=pdhl[0] if s==1 else -pdhl[1]
    if H[i]>upper+E and C[i]<upper-E:
     ps=[j for j in pivL if j+3<i]
     if ps:pd_events.append((i,H[i],L[ps[-1]],upper))
    pd_events=[z for z in pd_events if i-z[0]<=60 and H[i]<=z[1]+E]
   if i not in rr:continue
   f={};r=rr[i];r['continuation']=f
   for n,ev in ranges.items():
    for kind,name in [(0,'oppbreak'),(1,'failedbreak')]:
     opts=[z for z in ev if z[2]==kind and z[3]>1 and i-z[3]<=10 and C[i]<z[1]]
     if opts:
      z=min(opts,key=lambda z: z[1]-C[i]);f[name+str(n)+'_room']=(z[1]-C[i])/a;f[name+str(n)+'_age']=i-z[3]
   for j,ext,bos,lev in pd_events:
    if min(C[j:i+1])<bos-E and C[i]<bos:
     f['pd_bos']=1;f['pd_bos_room']=(bos-C[i])/a;f['pd_age']=i-j
   # Latest confirmed up impulse with prior pivot low, then a pullback. All pivots confirmed by signal.
   hp=[j for j in pivH if j+3<=i];lp=[j for j in pivL if j+3<=i]
   if hp:
    q=hp[-1];ps=[j for j in lp if j<q]
    if ps:
     p=ps[-1];lo=L[p];hi=H[q];span=hi-lo
     if span>=3*a and i-q<=30 and q-p<=60:
      ret=min(L[q+1:i+1],default=hi);depth=(hi-ret)/span
      f['fib_depth']=depth;f['fib_close']=(hi-C[i])/span;f['fib_size']=span/a
      f['fib_support']=float(any(z[2]>=p and z[2]<=q and ret<=z[1] and C[i]>z[1] for z in zones))
      f['fib_invalid']=float(ret<lo-E)
   f['support']=float(any(L[i]<=z[1] and C[i]>z[1] for z in zones if z[2]<i))
 return rows


# Source: continuation_rules.py :: match
def match(r,q):
 sc,_,conds=q;z=r['setup'];return (sc=='ALL' or sc==z or sc=='REVERSAL' and z in ['REVERSAL_PULLBACK_RELEASE','STRUCTURE_REVERSAL','CISD_RECLAIM'] or sc=='SWEEP' and z.startswith('SWEEP_')) and le.matches(r.get('continuation',{}),conds)


# Source: protected_smc_rules.py :: structural
def structural(r,d,p):
 o,h,l,c,t,ix=d;i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1;H=h if s==1 else -l;L=l if s==1 else -h;C=s*c;O=s*o;A=max(E,r['A']);f={};z=r.get('continuation',{});e=r.get('external',{})
 # external structure from confirmed pivots, with actual close-through (not simply declining highs).
 for k in [3,5,8]:
  hs=[j for j in range(k,i-k+1) if H[j]>max(H[j-k:j]) and H[j]>=max(H[j+1:j+k+1])];ls=[j for j in range(k,i-k+1) if L[j]<min(L[j-k:j]) and L[j]<=min(L[j+1:j+k+1])]
  if not hs or not ls:continue
  # most recent protected swing high that produced an adverse break of a confirmed swing low
  for j in reversed(hs):
   lows=[q for q in ls if q+k<=j]
   if not lows:continue
   q=lows[-1];breaks=[v for v in range(j+1,i+1) if C[v]<L[q]-E and O[v]-C[v]>=.5*A]
   if not breaks:continue
   b=breaks[0]
   if max(C[b:i+1])>H[j]+E:break
   f[f'protected{k}']=1;f[f'room{k}']=(H[j]-C[i])/A;f[f'age{k}']=i-b
   span=H[j]-min(L[b:i+1]);f[f'retrace{k}']=(C[i]-min(L[b:i+1]))/max(E,span)
   f[f'compression{k}']=abs(C[i]-C[b])/max(E,np.abs(np.diff(C[b:i+1])).sum());break
 # prior-day liquidity sweep then displacement below a confirmed pre-sweep low. Require subsequent failed reclaim.
 if p:
  lev=p[0] if s==1 else -p[1]
  for j in range(max(5,i-60),i):
   if H[j]<=lev+E or C[j]>=lev-E:continue
   lows=[q for q in range(3,j-2) if L[q]<min(L[q-3:q]) and L[q]<=min(L[q+1:q+4])]
   if not lows:continue
   bos=L[lows[-1]];bb=[v for v in range(j+1,i+1) if C[v]<bos-E and O[v]-C[v]>=.5*A]
   if not bb or max(C[j:i+1])>H[j]+E:continue
   b=bb[0];f['pd_failed_retest']=float(any(H[v]>=bos-.5*A and C[v]<bos and C[v]<O[v] for v in range(b+1,i+1)));f['pd_room']=(bos-C[i])/A;f['pd_age']=i-b
 # existing Fibonacci impulse anchors; use deep retracement together with opposing structure, not fib alone
 for key in ['fib_depth','fib_close','fib_support','fib_invalid','fib_size','support']:f[key]=z.get(key,np.nan)
 f['opp_ifvg']=e.get('ifvg_adverse20',0);f['opp_zone']=e.get('opproom',99)
 return f


# Source: opposite.py :: context
def context(r,d,pdhl):
 o,h,l,c,t,ix=d;i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1;H=h if s==1 else -l;L=l if s==1 else -h;C=s*c;O=s*o;A=r['A'];f={}
 # Retest of a previously broken external range: close beyond frozen level, then separate retest.
 for n in [15,30,60]:
  f['retest'+str(n)]=False
  for j in range(max(n,i-15),i):
   lev=max(H[j-n:j]);a=np.mean((h-l)[max(0,j-10):j]);
   if C[j]>lev+E and C[j-1]<=lev and C[j]-O[j]>=.8*a and min(C[j+1:i+1])>=lev-E and L[i]<=lev+.25*A and C[i]>lev and C[i]>O[i]:f['retest'+str(n)]=True
 # Sweep PD low in desired direction, followed by BOS of already-confirmed opposing swing.
 f['pd_mss']=False
 if pdhl:
  lower=pdhl[1] if s==1 else -pdhl[0]
  for j in range(max(7,i-45),i):
   if L[j]<lower-E and C[j]>lower+E:
    piv=[q for q in range(max(3,j-60),j-3) if H[q]>max(H[q-3:q]) and H[q]>=max(H[q+1:q+4])]
    if piv and min(L[j+1:i+1])>=L[j]-E and C[i]>H[piv[-1]]+E:f['pd_mss']=True
 # Check failed breakout on opposite side, and genuine OTE retest of active FVG.
 cp=dict(r,side='PE' if s==1 else 'CE');features(d,[cp],pdhl);f['opposite_failure']=any(cp.get('continuation',{}).get('failedbreak'+str(n)+'_room',99)<=2 for n in [15,30,60]);features(d,[r],pdhl);z=r['continuation'];f['ote']=.62<=z.get('fib_depth',-1)<=.79 and z.get('fib_support',0)==1
 return f


# Source: ifvg_entries.py :: candidate_rows
def candidate_rows(day,d):
 o,h,l,c,t,ix=d;out=[]
 # Independent new IFVG pattern: opposing gap forms, is broken by a displacement close,
 # a separate candle retests it and closes beyond its former far edge. Require prior known swing break.
 for s in [1,-1]:
  O=s*o;C=s*c;H=h if s==1 else -l;L=l if s==1 else -h;A=np.maximum(E,np.array([np.mean((h-l)[max(0,i-10):i]) if i else h[0]-l[0] for i in range(len(t))]));zones=[];inv=[]
  for i in range(3,len(t)-1):
   if t[i+1]>='15:00':break
   if H[i]<L[i-2]-.1*A[i] and O[i-1]-C[i-1]>=.8*A[i-1] and (O[i-1]-C[i-1])/max(E,H[i-1]-L[i-1])>=.6:zones.append((H[i],L[i-2],i))
   new=[]
   for lo,hi,j in zones:
    if i-j>30:continue
    if C[i]>hi+E:
     if C[i]-O[i]>=A[i] and (C[i]-O[i])/max(E,H[i]-L[i])>=.65 and i>=5 and C[i]>max(H[i-5:i])+E:inv.append((lo,hi,i,j))
    else:new.append((lo,hi,j))
   zones=new;keep=[]
   for lo,hi,j,orig in inv:
    if i-j>15 or C[i]<lo-E:continue
    if i<=j or i<10:keep.append((lo,hi,j,orig));continue
    if L[i]<=hi and C[i]>hi and C[i]>O[i] and C[i]>H[i-1]+E:
     body=C[i]-O[i];bp=body/max(E,H[i]-L[i]);sl= min(L[i],lo)-.05;risk=s*o[i+1]-sl
     if body>=.8*A[i] and bp>=.6 and 0<risk<=25 and risk/A[i]<=2.5:
      # Frozen confirmation structure and early day opening range requirement.
      if C[i]>H[0] and max(H[:i+1])>H[0]:
       daypos=(C[i]-min(L[:i+1]))/max(A[i],max(H[:i+1])-min(L[:i+1]));cp=(C[i]-min(L[max(0,i-20):i+1]))/max(A[i],max(H[max(0,i-20):i+1])-min(L[max(0,i-20):i+1]));out.append(dict(date=day,signal_time=t[i],entry_time=t[i+1],side='CE' if s==1 else 'PE',pullback=1,entry=o[i+1],sl=s*sl,reference=t[i],setup='IFVG_RETEST',rules='',F_matches='',J_matches='',qualified=True,A=A[i],body_A=body/A[i],bodypct=bp,daypos=daypos,clpos20=cp,risk_A=risk/A[i],compressed_entry=le.compressed_entry(dict(signal_time=t[i],side='CE' if s==1 else 'PE'),d),consolidation_veto=False,range_rejection_matches='',ifvg_age=i-j))
     # one attempt per inversion
     continue
    keep.append((lo,hi,j,orig))
   inv=keep
 # deduplicate possible overlapping inversion zones
 return list({(r['signal_time'],r['side']):r for r in out}.values())


# Source: exits.py :: make_cls
def make_cls(cfg,pdhl):
 scope,typ,mfe,keep,disp,action=cfg
 class Position(Base):
  def __init__(self,r,k,m):super().__init__(r,k,m);self.smc_targets=None;self.smc_rejected={}
  def close_bar(self,o,h,l,c,i):
   super().close_bar(o,h,l,c,i)
   if self.pending or (scope!='ALL' and scope!=setup_family(self.r) and not(scope=='REVERSAL' and self.r['setup'] in ('REVERSAL_PULLBACK_RELEASE','CISD_RECLAIM','STRUCTURE_REVERSAL')) and not(scope=='SWEEP' and self.r['setup'].startswith('SWEEP_'))):return
   s=self.s;O=s*o;C=s*c;H=h if s==1 else -l;L=l if s==1 else -h;k=self.k;e=s*self.entry;A=max(E,self.r['A']);gain=C[i]-e
   if self.smc_targets is None:
    level=None
    if typ.startswith('range'):
     n=int(typ[5:]);level=max(H[k-n:k]) if k>=n else None
    elif typ=='previous_day':level=(pdhl[0] if s==1 else -pdhl[1]) if pdhl else None
    else:
     p=[H[j] for j in range(max(5,k-90),k-5) if H[j]>max(H[j-5:j]) and H[j]>=max(H[j+1:j+6]) and H[j]>e];level=min(p) if p else None
    self.smc_targets=level if level is not None and level>e+E else False
   level=self.smc_targets
   if level is False or gain<2:return
   if H[i]>level+E and C[i]<level-E:self.smc_rejected[typ]=(i,level,H[i])
   if typ not in self.smc_rejected:return
   j,level,ext=self.smc_rejected[typ]
   if i-j>5 or max(C[j:i+1])>ext+E or not(i==j or C[i]<L[j]-E):return
   if self.peak<mfe-E or gain<keep+2-E or (O[i]-C[i])/A<disp:return
   if action=='lock' and s*(self.stop-self.entry)<keep+2-E:self.stop=self.entry+s*(keep+2);self.sr='SMC_LIQUIDITY_TARGET_LOCK'
   elif action=='exit':self.pending='SMC_LIQUIDITY_TARGET_EXIT'
 return Position


# Source: research_entries.py :: detect
def detect(day,d):
 o,h,l,c,t,ix=d;N=len(t);A=np.maximum(E,np.array([np.mean((h-l)[max(0,i-10):i]) if i else h[0]-l[0] for i in range(N)]));out=[]
 for s in [1,-1]:
  O=s*o;H=h if s==1 else -l;L=l if s==1 else -h;Z=s*c
  ph=[j for j in range(3,N-3) if H[j]>max(H[j-3:j]) and H[j]>=max(H[j+1:j+4])];pl=[j for j in range(3,N-3) if L[j]<min(L[j-3:j]) and L[j]<=min(L[j+1:j+4])]
  zones=[];db=[];ranges=[];seen_db=set();seen_range=set()
  def add(i,setup,j,meta):
   body=Z[i]-O[i];bp=body/max(E,H[i]-L[i]);risk=s*o[i+1]-L[i]
   if not (({'SMC_NEW_FVG':.7,'SMC_NEW_DOUBLE':.65,'SMC_NEW_RANGE':1.0}[setup])*A[i]<=body and bp>=.45 and 0<risk<=30 and risk/A[i]<=2.5 and (setup=='SMC_NEW_FVG' or Z[i]>H[0])):return False
   daypos=(Z[i]-min(L[:i+1]))/max(A[i],max(H[:i+1])-min(L[:i+1]));cp=(Z[i]-min(L[max(0,i-20):i+1]))/max(A[i],max(H[max(0,i-20):i+1])-min(L[max(0,i-20):i+1]));out.append(dict(date=day,signal_time=t[i],entry_time=t[i+1],side='CE' if s==1 else 'PE',pullback=1,entry=o[i+1],sl=s*L[i],reference=t[j],setup=setup,rules='',F_matches='',J_matches='',qualified=True,A=A[i],body_A=body/A[i],bodypct=bp,daypos=daypos,clpos20=cp,risk_A=risk/A[i],compressed_entry=False,consolidation_veto=False,range_rejection_matches='',**meta));return True
  for i in range(15,N-1):
   if t[i+1]>='15:00':break
   a=A[i];body=Z[i]-O[i];bp=body/max(E,H[i]-L[i]);j=i-1
   # displacement FVG following a real break of a prior confirmed swing or 15-bar range
   if L[i]>H[i-2]+.1*a and Z[j]-O[j]>=1.0*A[j] and (Z[j]-O[j])/max(E,H[j]-L[j])>=.6:
    pivot=[q for q in ph if j-40<=q and q+3<j];level=H[pivot[-1]] if pivot else max(H[max(0,j-15):j]);broke=any(Z[k]>level+E for k in [j,i]) and Z[j-1]<=level+E
    if broke or Z[j]>max(H[max(0,j-15):j])+E:zones.append([i,H[i-2],L[i],-1])
   # double bottom/ top known only once second pivot confirmed. Freeze neckline.
   q=i-3
   if q in pl:
    for p in reversed([p for p in pl if 10<=q-p<=60]):
     neck=max(H[p+1:q]);depth=neck-max(L[p],L[q]);tol=abs(L[p]-L[q])/max(A[q],E)
     if tol<=1.0 and depth>=3*A[q] and min(L[p:q+1])>=min(L[p],L[q])-.25*A[q]:
      db.append([p,q,neck,-1,-1,tol,depth/A[q]]);break
   # range frozen before displacement. repeated touches, inefficient sideways travel
   for n in [20,30]:
    if i<n:continue
    hi=max(H[i-n:i]);lo=min(L[i-n:i]);eff=abs(Z[i-1]-Z[i-n])/max(E,np.abs(np.diff(Z[i-n:i])).sum());width=(hi-lo)/a
    touches=H[i-n:i]>=hi-.6*a;tests=int(touches[0])+int(np.sum(touches[1:]&~touches[:-1]))
    if Z[i]>hi+.1*a and body>=1.0*a and bp>=.6 and eff<=.30 and width<=6 and tests>=2:
     if not any(i-x[0]<=4 and abs(hi-x[1])<=a for x in ranges):ranges.append([i,hi,lo,-1,eff,width,tests])
   # pullback reference: opposing candle breaks previous directional candle low (wick/body)
   if Z[i]<O[i]:
    pp=[k for k in range(max(0,i-4),i) if Z[k]>O[k]]
    pb=bool(pp and L[i]<L[pp[-1]]-E)
   else:pb=False
   # FVG touch plus directional reclaim; reference may be retest candle itself or prior pullback candle.
   live=[]
   for zi,lo,hi,ref in zones:
    if i-zi>20 or Z[i]<lo-E:continue
    if i>zi and L[i]<=hi+E and L[i]>=lo-.5*a:ref=i
    if ref>=0 and i>=ref and i-ref<=4 and Z[i]>hi and Z[i]>O[i] and Z[i]>H[max(ref-1,0)]+E and (i==ref or Z[i]>H[ref]+E):
     if add(i,'SMC_NEW_FVG',min(ref,i-1),dict(age=i-zi,quality=(hi-lo)/a,level=s*hi,origin=t[zi])):continue
    live.append([zi,lo,hi,ref])
   zones=live
   keep=[]
   for p,q,neck,b,ref,tol,depth in db:
    if i-q>60 or L[i]<min(L[p],L[q])-.5*a:continue
    if b<0 and Z[i]>neck+E:b=i
    if b>=0:
     if i-b>20 or Z[i]<neck-.5*a:continue
     if i>b and pb:ref=i
     if ref>=0 and i>ref and i-ref<=5 and Z[i]>H[ref]+E and Z[i]>neck+E:
      if add(i,'SMC_NEW_DOUBLE',ref,dict(age=i-b,quality=depth,level=s*neck,origin=t[q],bottom_tol=tol)):continue
    keep.append([p,q,neck,b,ref,tol,depth])
   db=keep
   keep=[]
   for b,level,lo,ref,eff,width,tests in ranges:
    if i-b>15 or Z[i]<level-.5*a:continue
    if i>b and pb:ref=i
    if ref>=0 and i>ref and i-ref<=5 and Z[i]>H[ref]+E and Z[i]>level+E:
     if add(i,'SMC_NEW_RANGE',ref,dict(age=i-b,quality=tests,level=s*level,origin=t[b],range_eff=eff,range_width=width)):continue
    keep.append([b,level,lo,ref,eff,width,tests])
   ranges=keep
 return list({(r['setup'],r['signal_time'],r['side']):r for r in out}.values())


# Source: research_entries.py :: guard
def guard(d,rs,p):
 # existing global filters; map new setups to corresponding existing scope for SMC checks,
 # while keeping independent trigger qualification. Also check CORE R/F/J entry guards explicitly.
 o,h,l,c,t,ix=d;accepted=[];aud=[]
 from types import SimpleNamespace
 eng=le.eng;eng.groups.clear();eng.groups[rs[0]['date']]=d;bars={rs[0]['date']:((o,h,l,c),ix)}
 for r in rs:
  r['compressed_entry']=le.compressed_entry(r,d);r['lock_features']=le.feat(r,d);i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1;j=ix[r['reference']];rr=SimpleNamespace(**r);risk=abs(r['entry']-r['sl']);reasons=[]
  rules=[x for x in eng.fs.fw.restored_filters(o,h,l,c,i,s,1,risk,j) if int(x[1:])<=4];f=eng.fs.features(rr)
  for name,spec in eng.R.items():
   if all({'<=':f[key]<=(f[v] if isinstance(v,str) else v)+eng.E,'>=':f[key]>=(f[v] if isinstance(v,str) else v)-eng.E,'>':f[key]>(f[v] if isinstance(v,str) else v)+eng.E,'==':f[key]==(f[v] if isinstance(v,str) else v)}[op] for key,op,v in spec):rules.append('R'+name)
  F=eng.fg.block_entry(rr,bars);J=eng.jg.matched_rules(eng.jg.features(rr,bars),eng.JR)
  reasons+=rules+F+J
  mapped=dict(r,setup='CORE' if r['setup']=='SMC_NEW_RANGE' else 'REVERSAL_PULLBACK_RELEASE')
  if le.consolidation_veto(mapped,d):reasons+=['consolidation']
  reasons+=le.matched_rules(mapped,d)
  if any(le.blocked(mapped,d,q) for q in le.RULES):reasons+=['L3/L4']
  reasons += ['L'+str(k+5) for k,(sc,sp) in enumerate(le.SPECS) if (sc=='ALL' or sc==mapped['setup']) and le.matches(r['lock_features'],sp)]
  f=le.next_features(r,d)
  if any((sc=='ALL' or sc==mapped['setup']) and le.matches(f,sp) for sc,sp in le.NEXT_SPECS):reasons+=['L9/L10']
  if r['setup']==EARLY_IFVG_SETUP: reasons=[x for x in reasons if x not in {'F2','F6','R3','R12','F5'}]
  if set(reasons)-({'R16','L5','L6'} if r['setup']=='SMC_NEW_FVG' else {'R9','R10'} if r['setup']=='SMC_NEW_DOUBLE' else set()):
   r['guard_reasons']=';'.join(reasons);aud.append(r);continue
  r['external']=dayfeatures(d,p,s,{i})[i];mapped['external']=r['external'];htf(d,[mapped]);r['htf']=mapped['htf']
  reasons += ['SMC'+str(k+1) for k,q in enumerate(C['entry_rules']) if matches(mapped,q)]
  # An independent early iFVG confirmation with a newer major sweep may
  # supersede the stale opposing sweep used by reversal-only SMC1.
  if r['setup']==EARLY_IFVG_SETUP and r.get('early_sweep_age',99)<r['external'].get('oppsweepage5',-1):
   reasons=[why for why in reasons if why!='SMC1']
  reasons += ['SMC'+str(k+4) for k,q in enumerate(C['htf_rules']) if hit(mapped,q)]
  features(d,[mapped],p);r['continuation']=mapped['continuation']
  if any(match(mapped,q) for q in Q7):reasons+=['SMC7']
  f=structural(mapped,d,p)
  reasons += ['SMC'+str(k+9) for k,(sc,q) in enumerate(Q9) if (sc=='ALL' or sc==mapped['setup']) and le.matches(f,q)]
  r['guard_reasons']=';'.join(reasons);aud.append(r)
  if not reasons:accepted.append(r)
 return accepted,aud

def new_setup_features(r,d):
 f=dict(r['lock_features']); f.update({k:r.get(k,np.nan) for k in ['daypos','age','quality','bottom_tol','range_eff','range_width','clpos20']});f={k:(np.nan if v=='' else v) for k,v in f.items()};o,h,l,c,t,ix=d;i=ix[r['signal_time']];j=ix[r['origin']];ref=ix[r['reference']];s=1 if r['side']=='CE' else -1;H=h if s==1 else -l;L=l if s==1 else -h;Z=s*c;O=s*o;A=r['A'];level=s*r['level'];f.update(level_extension=(Z[i]-level)/A,ref_level_dist=(L[ref]-level)/A,ref_opp_body=(O[ref]-Z[ref])/A,origin_progress=(Z[i]-Z[j])/A,opp_since_origin=float(np.sum(np.maximum(0,O[j:i]-Z[j:i]))/max(.001,np.sum(abs(O[j:i]-Z[j:i])))),origin_eff=abs(Z[i]-Z[j])/max(.001,np.abs(np.diff(Z[j:i+1])).sum()),pullback_age=i-ref,prior_touch_count=int(np.sum((L[j+1:i]<=level+.2*A)&(Z[j+1:i]>=level))),prior_close_beyond=int(np.sum(Z[j+1:i]<level)),displacement_before_origin=(Z[j]-Z[max(0,j-2)])/A);return f

def finite_match(f,qs):return all(np.isfinite(f.get(k,np.nan)) and (f[k]>=v if op=='>=' else f[k]<=v) for k,op,v in qs)

def basefeat(r,d):
 o,h,l,c,t,ix=d;i=ix[r['signal_time']];ref=min(i,ix.get(r['reference'],max(0,i-1)));s=1 if r['side']=='CE' else -1;H=h if s==1 else -l;L=l if s==1 else -h;Z=s*c;O=s*o;v=max(0,i-10);u=max(0,i-5);w=max(0,i-15);A=max(.001,np.mean((h-l)[v:i]) if i else h[0]-l[0]);return dict(shift=(Z[i]-O[i])/A,wick=(H[i]-max(Z[i],O[i]))/max(.001,H[i]-L[i]),close_break=(Z[i]-H[ref])/A,delay=i-ref,opposition=sum(np.maximum(0,O[u:i]-Z[u:i]))/max(.001,sum(abs(O[u:i]-Z[u:i]))),progress=(Z[i]-Z[v])/A,room=(max(H[w:i+1])-Z[i])/A,daypos=(Z[i]-min(L[:i+1]))/max(.001,max(H[:i+1])-min(L[:i+1])),eff=abs(Z[i]-Z[v])/max(.001,sum(abs(np.diff(Z[v:i+1])))),refwick=(min(Z[ref],O[ref])-L[ref])/max(.001,H[ref]-L[ref]),opposite_impulse=max(np.maximum(0,O[u:i]-Z[u:i]),default=0)/A,fail=sum(H[j]>max(H[max(0,j-5):j]) and Z[j]<=max(H[max(0,j-5):j]) for j in range(max(1,v),i)),inside=sum(H[j]<=H[j-1] and L[j]>=L[j-1] for j in range(max(1,v),i)),overlap=sum(max(0,min(H[j],H[j-1])-max(L[j],L[j-1]))/max(.001,H[j]-L[j]) for j in range(max(1,v),i))/max(1,i-max(1,v)),retest_fail=sum(Z[j]<H[ref] for j in range(ref+1,i)))

def round4_feat(r,d):
 f=basefeat(r,d);o,h,l,c,t,ix=d;i=ix[r['signal_time']];ref=min(i,ix.get(r['reference'],max(0,i-1)));s=1 if r['side']=='CE' else -1;H=h if s==1 else -l;L=l if s==1 else -h;Z=s*c;v=max(0,i-10);u=max(0,i-5);w=max(0,i-20);A=max(.001,np.mean((h-l)[v:i]) if i else h[0]-l[0]);f.update(compression=(max(H[v:i])-min(L[v:i]))/A if i else 0,prior_room=(max(H[w:i])-Z[i])/A if i else 0,close_loc=(Z[i]-L[i])/max(.001,H[i]-L[i]),prior_break=(Z[i]-max(H[v:i]))/A if i else 0,adverse_close=sum(Z[j]<Z[j-1] for j in range(max(1,u),i)),ref_outside=(max(H[v:ref])-H[ref])/A if ref>v else 0,pb_overlap=sum(max(0,min(H[j],H[ref])-max(L[j],L[ref]))/max(.001,H[j]-L[j]) for j in range(ref+1,i))/max(1,i-ref-1));gaps=[]
 for j in range(max(2,w),i):
  if H[j]<L[j-2] and max(H[j+1:i+1])<L[j-2] and L[j-2]>=Z[i]:gaps.append(max(0,H[j]-Z[i])/A)
 f['opp_gap_room']=min(gaps,default=np.inf);return f

def round5_feat(r,d):
 o,h,l,c,t,ix=d;i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1;H=h if s==1 else -l;L=l if s==1 else -h;Z=s*c;O=s*o;v=max(0,i-10);A=max(.001,np.mean((h-l)[v:i]) if i else h[0]-l[0]);f=round4_feat(r,d);ref=min(i,ix.get(r['reference'],max(0,i-1)));f.update(ob_dist=np.inf,ob_strength=0,ob_reject=0,opp5_gap=np.inf,opp5_body=0,opp5_bos=0,protected_room=-np.inf,internal_trap=0,sweep_fail=0,sweep_depth=0)
 for j in range(max(6,i-35),i):
  k=j-1
  if Z[k]<=O[k] or O[j]-Z[j]<1.2*A or Z[j]>=min(L[j-5:j]) or max(Z[j+1:i+1],default=-np.inf)>H[k]:continue
  dist=max(0,L[k]-Z[i])/A
  if dist<f['ob_dist']:
   f['ob_dist']=dist;f['ob_strength']=(O[j]-Z[j])/A;f['ob_reject']=int(H[i]>=L[k] and Z[i]<L[k])
 piv=[j for j in range(max(2,i-40),i-1) if H[j]>max(H[j-2:j]) and H[j]>=max(H[j+1:j+3])]
 for j in reversed(piv):
  if j>=ref or max(Z[j+1:i+1],default=-np.inf)>H[j]:continue
  if H[j]>=Z[i]:
   f['protected_room']=(H[j]-Z[i])/A;f['internal_trap']=int(H[ref]<H[j] and H[i]<=H[j]);break
 for j in piv:
  for k in range(max(j+3,i-7),i+1):
   if H[k]>H[j] and Z[k]<H[j] and max(Z[k:i+1])<H[j]:f['sweep_fail']=1;f['sweep_depth']=max(f['sweep_depth'],(H[k]-H[j])/A)
 b=[]
 for j in range(max(4,i-65),i+1):
  if int(t[j][-2:])%5!=4:continue
  if int(t[j][:2])*60+int(t[j][-2:])-(int(t[j-4][:2])*60+int(t[j-4][-2:]))!=4:continue
  b.append((O[j-4],max(H[j-4:j+1]),min(L[j-4:j+1]),Z[j]))
 if b:
  oo,hh,ll,zz=b[-1];f['opp5_body']=max(0,oo-zz)/A
  if len(b)>=4:f['opp5_bos']=int(zz<min(x[2] for x in b[-4:-1]))
 for j in range(2,len(b)):
  a,bh,bl,z=b[j];far=b[j-2][2]
  if bh<far and max([x[1] for x in b[j+1:]]+[H[i]])<far and Z[i]<far:f['opp5_gap']=min(f['opp5_gap'],max(0,bh-Z[i])/A)
 return f

def round6_feat(r,d):
    """Recovered protected swing and failed FVG features (1686/1686 archived rows).
    Confirmed two-left/two-right pivots; only data available at signal close.
    Pair a pivot low with its immediately preceding confirmed pivot high, then
    use the latest close below that low within 15 bars without high reclaim.
    Direction is mirrored for PE. No historical trade IDs or saved features.
    """
    o,h,l,c,t,ix=d;i=ix[r['signal_time']];sd=1 if r['side']=='CE' else -1
    H=h if sd==1 else -l;L=l if sd==1 else -h;O=sd*o;Z=sd*c;f=basefeat(r,d)
    A=max(.001,np.mean((h-l)[max(0,i-10):i]) if i else h[0]-l[0])
    f.update(protected_failed=0,protected_distance=np.inf,opp_bos=0,failed_fvg=0)
    ph=[j for j in range(max(2,i-40),i-1) if H[j]>max(H[j-2:j]) and H[j]>=max(H[j+1:j+3])]
    pl=[j for j in range(max(2,i-40),i-1) if L[j]<min(L[j-2:j]) and L[j]<=min(L[j+1:j+3])]
    for q in reversed(pl):
        hs=[j for j in ph if j<q]
        if not hs:continue
        j=hs[-1]
        if Z[i]>=H[j]:continue
        br=[k for k in range(q+3,i) if Z[k]<L[q]]
        if not br:continue
        k=br[-1]
        if i-k>15 or max(Z[k:i+1])>=H[j]:continue
        f.update(protected_failed=1,protected_distance=(H[j]-Z[i])/A,opp_bos=int(O[k]-Z[k]>=A))
        break
    for j in range(max(2,i-30),i):
        if L[j]>H[j-2] and Z[j-1]-O[j-1]>=A and Z[i]<L[j]:
            if any(Z[k]<H[j-2] and max(Z[k:i+1])<L[j] for k in range(j+1,i)):
                f['failed_fvg']=1;break
    return f

def round7_pullback_feat(r,d):
    """Recovered failed earlier pullback count; 1686/1686 reference feature rows match."""
    o,h,l,c,t,ix=d;i=ix[r['signal_time']];sd=1 if r['side']=='CE' else -1
    H=h if sd==1 else -l;L=l if sd==1 else -h;O=sd*o;Z=sd*c;f=basefeat(r,d)
    count=0
    for j in range(max(1,i-25),i):
        if not (Z[j]<O[j] and Z[j-1]>O[j-1] and L[j]<L[j-1]):continue
        k=next((q for q in range(j+1,min(i,j+6)) if Z[q]>H[j]),None)
        if k is not None and min(Z[k+1:i],default=np.inf)<L[j]:count+=1
    f['failed_pullbacks']=count
    return f

def round7_feat(r,d):
    return {**round6_feat(r,d),**round7_pullback_feat(r,d)}

def round8_feat(r,d):
    """Recovered completed 5-minute features; 1667/1667 snapshot matches for all selected inputs."""
    o,h,l,c,t,ix=d;i=ix[r['signal_time']];sd=1 if r['side']=='CE' else -1
    H=h if sd==1 else -l;L=l if sd==1 else -h;O=sd*o;Z=sd*c;f=basefeat(r,d)
    f.update(htf_opp_fvg=np.inf,htf_failed_fvg=0,htf_range_overlap=0.,htf_opp_sweep=0)
    b=[]
    for j in range(max(4,i-120),i+1):
        if int(t[j][-2:])%5!=4:continue
        if int(t[j][:2])*60+int(t[j][-2:])-int(t[j-4][:2])*60-int(t[j-4][-2:])!=4:continue
        b.append((O[j-4],max(H[j-4:j+1]),min(L[j-4:j+1]),Z[j]))
    if len(b)<6:return f
    bo,bh,bl,bc=np.array(b).T;n=len(b);A=max(.001,np.mean((bh-bl)[-7:-1]))
    hh=bh[-6:-1];ll=bl[-6:-1]
    f['htf_range_overlap']=float(np.mean(np.maximum(0,np.minimum(hh[1:],hh[:-1])-np.maximum(ll[1:],ll[:-1]))/np.maximum(.001,hh[1:]-ll[1:])))
    for q in range(2,n):
        if bh[q]<bl[q-2] and bo[q-1]-bc[q-1]>=.8*A and max(bc[q+1:],default=-np.inf)<bl[q-2] and Z[i]<bl[q-2]:
            f['htf_opp_fvg']=min(f['htf_opp_fvg'],max(0,bh[q]-Z[i])/A)
        if bl[q]>bh[q-2] and bc[q-1]-bo[q-1]>=.8*A and min(bc[q+1:],default=np.inf)<bh[q-2] and Z[i]<bl[q]:
            f['htf_failed_fvg']=1
    for k in range(1,n-2):
        if bh[k]<=bh[k-1] or bh[k]<bh[k+1]:continue
        lev=bh[k]
        for j in range(max(k+2,n-5),n):
            if bh[j]>lev and bc[j]<lev and Z[i]<lev:f['htf_opp_sweep']=1
    return f

def round9_feat(r,d):
 o,h,l,c,t,ix=d;i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1;H=h if s==1 else -l;L=l if s==1 else -h;Z=s*c;O=s*o;A=max(.001,np.mean((h-l)[max(0,i-10):i]) if i else h[0]-l[0]);f=basefeat(r,d)
 f.update(or5_trap=0,or15_trap=0,or5_retest=0,or15_retest=0,or5_dist=np.inf,or15_dist=np.inf,failed_swing_retest=0,failed_swing_dist=np.inf,failed_swing_displacement=0,opposing_engulf_retest=0,engulf_room=np.inf,engulf_body=0,double_sweep=0)
 for n in (5,15):
  if i<n+3 or t[0]!='09:15':continue
  hi=max(H[:n]);f[f'or{n}_dist']=max(0,hi-Z[i])/A
  for j in range(max(n,i-35),i-1):
   if Z[j]<=hi:continue
   inv=[k for k in range(j+1,i) if Z[k]<hi]
   if inv and Z[i]<hi and max(Z[inv[-1]:i+1])<hi:
    f[f'or{n}_trap']=1
    if any(H[k]>=hi and Z[k]<hi for k in range(inv[-1]+1,i+1)):f[f'or{n}_retest']=1
  if any(H[j]>hi and Z[j]<hi and max(Z[j:i+1])<hi for j in range(max(n,i-15),i)):f[f'or{n}_trap']=1
 for j in range(max(2,i-50),i-3):
  if not (L[j]<min(L[j-2:j]) and L[j]<=min(L[j+1:j+3])):continue
  lev=L[j];br=[k for k in range(j+3,i) if Z[k]<lev and O[k]>=lev and O[k]-Z[k]>=A]
  if not br:continue
  k=br[-1]
  if i-k>15 or max(Z[k:i+1])>=lev:continue
  if any(H[m]>=lev and Z[m]<lev for m in range(k+1,i+1)):
   f['failed_swing_retest']=1;f['failed_swing_dist']=min(f['failed_swing_dist'],(lev-Z[i])/A);f['failed_swing_displacement']=max(f['failed_swing_displacement'],(O[k]-Z[k])/A)
 for j in range(max(1,i-15),i):
  if not (Z[j-1]>O[j-1] and O[j]>=Z[j-1] and Z[j]<L[j-1] and O[j]-Z[j]>=A):continue
  mid=(O[j]+Z[j])/2
  if max(Z[j+1:i+1])<mid and any(H[k]>=mid for k in range(j+1,i+1)):
   f['opposing_engulf_retest']=1;f['engulf_room']=min(f['engulf_room'],(mid-Z[i])/A);f['engulf_body']=max(f['engulf_body'],(O[j]-Z[j])/A)
 for j in range(max(2,i-40),i-3):
  if H[j]<=max(H[j-2:j]) or H[j]<max(H[j+1:j+3]):continue
  lev=H[j];hits=[k for k in range(j+3,i+1) if H[k]>lev and Z[k]<lev]
  if len(hits)>=2 and hits[-1]-hits[0]>=2 and max(Z[hits[0]:i+1])<lev:f['double_sweep']=1
 return f

def round10_feat(r,d,previous):
 o,h,l,c,t,ix=d;i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1;H=h if s==1 else -l;L=l if s==1 else -h;Z=s*c;O=s*o;A=max(.001,np.mean((h-l)[max(0,i-10):i]) if i else h[0]-l[0]);f=basefeat(r,d)
 f.update(pd_trap=0,pd_retest=0,pd_dist=np.inf,gap_fail=0,gap_retest=0,gap_size=0,htf_break=0,htf_retest=0,htf_dist=np.inf,compression_fail=0,compression_retest=0,compression_dist=np.inf)
 p=previous
 if p:
  ph,pl,pc=p;lev=ph if s==1 else -pl;pc*=s;f['pd_dist']=max(0,lev-Z[i])/A
  for k in range(max(0,i-45),i):
   if H[k]>lev and Z[k]<lev and max(Z[k:i+1])<lev:
    f['pd_trap']=1;f['pd_retest']=max(f['pd_retest'],int(any(H[m]>=lev and Z[m]<lev for m in range(k+1,i+1))))
  f['gap_size']=(O[0]-pc)/A
  if f['gap_size']>=1 and i>=5 and max(H[:i])>O[0]+A and Z[i]<O[0]:
   br=[j for j in range(1,i) if Z[j]<O[0] and Z[j-1]>=O[0]]
   if br and max(Z[br[-1]:i+1])<O[0]:f['gap_fail']=1;f['gap_retest']=int(any(H[j]>=O[0] and Z[j]<O[0] for j in range(br[-1]+1,i+1)))
 b=[]
 for j in range(14,i+1):
  if int(t[j][-2:])%15==14 and int(t[j][:2])*60+int(t[j][-2:])-int(t[j-14][:2])*60-int(t[j-14][-2:])==14:b.append((O[j-14],max(H[j-14:j+1]),min(L[j-14:j+1]),Z[j],j))
 if len(b)>=5:
  bo,bh,bl,bc,bi=np.array(b).T;n=len(b)
  for k in range(max(1,n-9),n-2):
   if not (bl[k]<bl[k-1] and bl[k]<=bl[k+1]):continue
   lev=bl[k];br=[j for j in range(k+2,n) if bc[j]<lev and bo[j]>=lev and bo[j]-bc[j]>=.8*np.mean(bh[max(0,j-4):j]-bl[max(0,j-4):j])]
   if br and max(Z[int(bi[br[-1]]):i+1])<lev:
    f['htf_break']=1;f['htf_dist']=min(f['htf_dist'],(lev-Z[i])/A);f['htf_retest']=max(f['htf_retest'],int(any(H[m]>=lev and Z[m]<lev for m in range(int(bi[br[-1]])+1,i+1))))
 for j in range(max(10,i-30),i-2):
  hi=max(H[j-10:j]);lo=min(L[j-10:j]);aa=max(.001,np.mean(H[j-10:j]-L[j-10:j]));width=(hi-lo)/aa
  if width>4 or Z[j]<=hi:continue
  br=[k for k in range(j+1,i) if Z[k]<hi]
  if br and max(Z[br[-1]:i+1])<hi and Z[i]>lo:
   f['compression_fail']=1;f['compression_dist']=min(f['compression_dist'],(hi-Z[i])/A);f['compression_retest']=max(f['compression_retest'],int(any(H[k]>=hi and Z[k]<hi for k in range(br[-1]+1,i+1))))
 return f


# ---- Structural SL / SSL6 (enabled in default SMC56, 14 Dec 2026) ----
def ssl_support_flags(data, r, target):
    """Exact causal FVG/OB/sweep predicates from the selective SL research.
    Direction-normalized; only completed bars through the signal are inspected.
    """
    o,h,l,c,t,ix=data
    i=ix[r['signal_time']]; s=1 if r['side']=='CE' else -1
    H=h if s==1 else -l; L=l if s==1 else -h; C=s*c; O=s*o
    z=s*float(r['sl']); p0=s*float(target)
    if z-p0<=E:return False,False,False
    piv=[j for j in range(max(2,i-30),i-1)
         if L[j]<=min(L[j-2:j])+E and L[j]<=min(L[j+1:j+3])+E]
    sweep=any(p0-2<=L[j]<=z+2 and any(
        L[k]<L[j]-E and C[k]>L[j]+E and abs(L[k]-p0)<=2
        and min(L[k:i+1])>=p0-E and C[i]>L[j]+E
        for k in range(max(j+3,i-10),i+1)) for j in piv)
    def retest(j,lo,hi):
        return lo<=z+2 and hi>=p0-2 and C[i]>hi+E and any(
            L[k]<=hi+E and H[k]>=lo-E and abs(L[k]-p0)<=2
            and min(C[k:i+1])>=lo-E
            for k in range(max(j+1,i-10),i+1))
    fvg=False; ob=False
    for j in range(max(2,i-30),i):
        if (L[j]>H[j-2]+E and C[j-1]>O[j-1]
            and C[j-1]-O[j-1]>=.6*max(E,H[j-1]-L[j-1])
            and retest(j,H[j-2],L[j])):fvg=True
        if (j>=5 and C[j]>O[j] and C[j]-O[j]>=.6*max(E,H[j]-L[j])
            and C[j]>max(H[j-5:j])+E):
            q=next((q for q in range(j-1,max(-1,j-4),-1) if C[q]<O[q]),None)
            if q is not None and retest(j,L[q],H[q]):ob=True
    return bool(fvg),bool(ob),bool(sweep)


def apply_structural_sl(day,g,data,rows,options):
    """Modify only already-qualified CORE P1-P3, after all entry filters.
    Recompute the original checkpoint pullback extreme; no saved trade IDs.
    All mode also permits a tighter structural stop, as in the original test.
    First detected pullback per side may use full structural SL (65 total, +40 extra).
    Other pullbacks retain the existing support and risk requirements.
    """
    mode=options.structural_sl
    if mode=='off':return rows
    if mode not in ('all','support'):raise ValueError('Unknown structural SL mode: '+str(mode))
    raw=le.eng.se.checkpoint.frame(le.eng.se.session(g),day)
    lookup={(x['time'],'CE' if x['side']=='BUY' else 'PE'):x
            for x in raw.to_dict('records')}
    out=[]
    for r in rows:
        x=lookup.get((r['signal_time'],r['side']))
        if not (r['qualified'] and r['setup']=='CORE' and x is not None
                and 1<=r.get('pullback',0)<=3):
            out.append(r);continue
        sign=1 if r['side']=='CE' else -1
        old_sl=float(r['sl']); target=float(x['pullback_extreme'])
        old=sign*(r['entry']-old_sl); risk=sign*(r['entry']-target); extra=risk-old
        first = x["time"] == raw.loc[raw.side.eq(x["side"]), "time"].min()
        if not (math.isfinite(target) and old>0 and 0<risk<=(65 if first else 30)+E and extra<=(40 if first else 10)+E
                and abs(extra)>=E):
            out.append(r);continue
        fvg,ob,sweep=ssl_support_flags(data,r,target)
        if mode=='support' and not (first or fvg or ob or sweep):
            out.append(r);continue
        out.append(dict(r,sl=target,risk_A=risk/r['A'],ssl_original_sl=old_sl,
                        ssl_original_risk=old,ssl_extra_risk=extra,
                        ssl_mode=mode,ssl_fvg=fvg,ssl_ob=ob,ssl_sweep=sweep))
    return out


def entry_stop_row(r,data,options):
    # An explicitly selected new structural stop takes precedence on that row.
    # Otherwise preserve the uploaded engine's existing optional hybrid rule.
    if 'ssl_original_sl' in r:return r
    return hybrid_row(r,data,options.enable_hybrid_sl)


def ssl6_can_switch(active,r,data,i,options):
    """Only a pre-qualified opposite SWEEP_MSS_OB after original SL touch.
    Scan completed candles from the active fill through i-1, never bar i.
    Called only after existing candidate, daily-lock and same-side gates.
    """
    if not options.enable_ssl6 or i<=active.k:return False
    if not r['qualified'] or r['setup']!='SWEEP_MSS_OB' or r['side']==active.r['side']:return False
    old=active.r.get('ssl_original_sl')
    if old is None or active.r.get('ssl_extra_risk',0)<=E:return False
    o,h,l,c,t,ix=data; s=active.s
    if s*(c[i-1]-active.entry)>=0:return False
    adv=l if s==1 else h
    return bool(np.any(s*(adv[active.k:i]-old)<=E))


# CORE failure protection: reuse the existing causal range state machine.
# Only actual losing CORE SL exits activate this additional gate. All qualified
# entry families must obey it if enabled. The extra lock is OFF by default.
def actual_local_bos(bars,side):
    sw=LocalSwings(bars[0]);s=1 if side=='CE' else -1
    for b in bars[1:]:sw.step(b)
    piv=[x for x in sw.pivots if x[0]==s and x[1]<bars[-1].t]
    return bool(piv and s*(bars[-1].c-piv[-1][2])>E)


# Chronological replay: original selected SMC modifications plus open-only prefix boundary.

def opening_core_reversal_guard(data, signal_i, side):
    """Opening CORE only; no interference with other setup families.
    A 09:15 boundary wick break creates the initial structural direction.
    An opposite CORE pullback needs a causal break of the intervening
    structural recovery high/low, not a small internal pullback.
    """
    o,h,l,c,t,ix=data
    first=None
    for j in range(1,signal_i+1):
        up=h[j]>h[0]+E; dn=l[j]<l[0]-E
        if up or dn:
            if up and dn:return True
            first=(j,1 if up else -1);break
    if first is None:return False
    start,bias=first;wanted=1 if side=='CE' else -1
    if wanted==bias:return True
    # Only veto opposite CORE entries when opening breakout has not
    # yet produced a confirmed opposing break of the recovery structure.
    if bias==-1:
        running=l[start];last_low=start
        for j in range(start+1,signal_i+1):
            if l[j]<running-E:running=l[j];last_low=j
        if last_low==start:return False
        protected=max(h[start:last_low+1])
        return any(c[j]>protected+E for j in range(last_low+1,signal_i+1))
    running=h[start];last_high=start
    for j in range(start+1,signal_i+1):
        if h[j]>running+E:running=h[j];last_high=j
    if last_high==start:return False
    protected=min(l[start:last_high+1])
    return any(c[j]<protected-E for j in range(last_high+1,signal_i+1))

EXIT_RULES = ('original', 'book100', 'trail100', 'step30', 'continuous30',
              'lock50', 'lock70', 'delayed')

def _profit_floor(rule, peak):
    """Gross floor after a completed minute. Never lower an existing stop."""
    if rule in ('original','book100') or peak < 100-E:
        return None
    step = 100 + 30*math.floor((peak-100+E)/30)
    if rule == 'trail100': return step
    if rule == 'step30': return step-30
    if rule == 'continuous30': return peak-30
    if rule == 'lock50': return 50
    if rule == 'lock70': return 70
    if rule == 'delayed': return step-60 if step >= 160 else None
    raise ValueError(f'Unknown exit rule {rule}')

def _update_profit_stop(pos, close, options):
    floor = _profit_floor(options.exit_rule, pos.peak)
    if floor is None:
        return
    price = pos.entry + pos.s*floor
    if pos.s*(price-pos.stop) <= E:
        return
    # If the completed candle already closed through the new stop, use
    # the next open. A touched high cannot retroactively fill a stop.
    crossed = pos.s*(close-price) <= E
    if options.fixed_entries:
        pos.comparison_stop = price
        pos.comparison_due = crossed
    else:
        pos.stop = price
        pos.sr = 'TRAIL'
        if crossed:
            pos.pending = 'TRAIL_CLOSE'

# Entry filters evaluated at the proposed fill. Each rule uses the candidate
# stop, before hybrid adjustment. All bar ranges end at or before the signal.
ENTRY_FILTERS = {
    'F3': 'Extended CORE move against the opening gap',
    'F4': 'Repeated price tests against the last 5m candle',
    'F5': 'Small reference against a 15m break',
    'F6': 'Delayed break after a 5m inside bar and 15m doji',
    'F7': 'Weak close at a session extreme with overlapping bars',
    'S3': '5m opposite MSS and inside opposing OB (reversal pullback)',
    'S4': '5m opposite MSS + 1m opposing zone without support',
    'S5': '30m opposing engulf + 5m FVG conflict',
    'S6': '15m opposing sweep + 5m FVG without aligned BOS',
    'F3_WIDE': 'Extended CORE move, widened F3',
    'F4_WIDE': 'Repeated tests near upper range, widened F4',
    'S7': 'Stagnant repeated pullback',
    'S8': 'Opposing OB near recent extreme',
    'S9': 'High-volatility 15m conflict',
}

def entry_filter_reasons(data, row, previous=None):
    """Return the matched IDs. Use only completed bars and the next open."""
    o,h,l,c,_,ix = data
    i = ix[row['signal_time']]
    k = ix[row['entry_time']]
    j = ix.get(row.get('reference'),i-1)
    if i < 3 or k != i+1 or not 0 <= j <= i:
        return ()
    # Mirror PE prices so the same directional conditions apply to both sides.
    side = 1 if row['side']=='CE' else -1
    price = side*o[k]
    risk = price - side*row['sl']
    if risk <= 0:
        return ()
    O,C = side*o[:k], side*c[:k]
    H,L = (h[:k],l[:k]) if side==1 else (-l[:k],-h[:k])
    avg = max(.01,np.mean(H[max(0,i-10):i]-L[max(0,i-10):i]))
    reasons = []

    # F3. Previous close is unavailable after a data gap. Do not infer it.
    if (i>=5 and row['setup']=='CORE' and previous is not None
            and len(previous)>=3 and previous[2] is not None
            and O[0] < side*previous[2]-risk
            and price-min(L[i-5:i]) >= 3*risk):
        reasons.append('F3')
    if i < 15:
        return tuple(reasons)

    # End offsets are exclusive, aligned to the 09:15 trading session.
    end5, end15 = (k//5)*5, (k//15)*15
    if i >= 30:
        hist = slice(i-30,i)
        high,low = max(H[hist]),min(L[hist])
        touches = np.count_nonzero((L[i-5:i]<=price) & (H[i-5:i]>=price))
        if (touches >= 3 and C[end5-1] < O[end5-5]
                and price > low + .75*max(.01,high-low)):
            reasons.append('F4')

        # F5. The large opposing candle uses the 30-bar mean range.
        # The small reference uses the shorter 10-bar mean range.
        if (abs(O[j]-C[j]) <= .25*avg
                and C[end15-1] < min(L[end15-30:end15-15])):
            avg30 = np.mean(H[hist]-L[hist])
            if any(0 < O[n]-price < risk and O[n]-C[n] > avg30
                   for n in range(i-30,i)):
                reasons.append('F5')

    inside = (max(H[end5-5:end5]) <= max(H[end5-10:end5-5])
              and min(L[end5-5:end5]) >= min(L[end5-10:end5-5]))
    span15 = max(.01,max(H[end15-15:end15])-min(L[end15-15:end15]))
    if i-j >= 3 and inside and abs(C[end15-1]-O[end15-15]) < .20*span15:
        reasons.append('F6')

    # F7. Overlap as a fraction of the smaller range in each adjacent pair.
    if (H[i]-C[i] >= .20*max(.01,H[i]-L[i])
            and price >= max(H[:i])-.5*avg):
        hi,lo = H[i-15:i],L[i-15:i]
        ranges = hi-lo
        common = np.maximum(0,np.minimum(hi[1:],hi[:-1])-np.maximum(lo[1:],lo[:-1]))
        smaller = np.maximum(.01,np.minimum(ranges[1:],ranges[:-1]))
        if np.mean(common/smaller) >= .70:
            reasons.append('F7')
    return tuple(reasons)



# Structural quality and profit-protection rules researched on completed OHLC.
# No cached trades, outcomes, date exceptions, or future bars are used.

def _research_market_checks(d,r,p):
 o,h,l,c,t,ix=d
 i=ix[r['signal_time']];j=ix[r['reference']];k=ix[r['entry_time']]
 assert j<=i==k-1
 s=1 if r['side']=='CE' else -1
 H,L,O,C=(h,l,o,c) if s==1 else (-l,-h,-o,-c)
 px=s*o[k];risk=px-s*r['sl']
 x={}
 x['F1wide']=_opposing_impulse_f1(r,d,.6,False)
 x['F1F2']=weak_pullback_f1(r,d) or extreme_consolidation_f2(r,d)
 x['noRecentFVG']=qualifying_directional_fvg_edge(d,i,r['side']) is None
 x['openGuard']=not opening_core_reversal_guard(d,i,r['side'])
 for n in [1,5]:
    z=(i+1)//n
    if z<3:continue
    a=O[:z*n:n];hi=H[:z*n].reshape(z,n).max(axis=1);lo=L[:z*n].reshape(z,n).min(axis=1);cl=C[n-1:z*n:n]
    def put(f,v):x[f+str(n)]=bool(v)
    # Last confirmed price structure. A pivot needs two completed bars on both sides.
    top=bot=None;bias=0;last=-1000;breakLevel=None;adverseLevel=None
    for u in range(max(4,z-60),z):
        m=u-2
        if hi[m]>max(hi[m-2:m]) and hi[m]>max(hi[m+1:m+3]):top=hi[m]
        if lo[m]<min(lo[m-2:m]) and lo[m]<min(lo[m+1:m+3]):bot=lo[m]
        if top is not None and cl[u]>top:
            bias=1;last=u;breakLevel=top;top=None
        elif bot is not None and cl[u]<bot:
            bias=-1;last=u;adverseLevel=bot;bot=None
    put('oppMSS',bias==-1);put('noBOS',bias!=1)
    put('failBOS',bias==1 and cl[-1]<breakLevel and z-1-last<=10)
    put('oppRecent',bias==-1 and z-1-last<=5)
    put('oppHold',bias==-1 and cl[-1]<adverseLevel)
    put('rejectHigh',top is not None and hi[-1]>=top and cl[-1]<top)
    put('nearSwing',top is not None and 0<top-px<=risk)
    # 3-bar gaps and last opposing candle before an impulse that closed through five bars.
    # Retire each zone after a close through its far side.
    zones=[]
    for q in range(max(2,z-30),z):
        if hi[q]<lo[q-2] and cl[q-1]<a[q-1]:zones.append(('FVG',-1,q,hi[q],lo[q-2]))
        if lo[q]>hi[q-2] and cl[q-1]>a[q-1]:zones.append(('FVG',1,q,hi[q-2],lo[q]))
        if q<5 or abs(cl[q]-a[q])<.6*(hi[q]-lo[q]):continue
        side=1 if cl[q]>max(hi[q-5:q]) else -1 if cl[q]<min(lo[q-5:q]) else 0
        if not side:continue
        m=next((m for m in range(q-1,q-4,-1) if (cl[m]-a[m])*side<0),None)
        if m is not None:zones.append(('OB',side,q,lo[m],hi[m]))
    for typ in ['FVG','OB']:
        wall=inside=support=touch=rej=False
        for tag,side,q,low,high in zones:
            if tag!=typ:continue
            if side==-1 and max(cl[q:])<=high:
                wall|=low<=px+risk and px<=high
                inside|=low<=px<=high
                rej|=q<z-1 and hi[-1]>=low and cl[-1]<low and px<low
            if side==1 and min(cl[q:])>=low and high>=px-risk and low<=px:
                support=True
                touch|=q<z-1 and min(lo[q+1:])<=high and cl[-1]>high
        put('opp'+typ,wall);put('inside'+typ,inside);put('no'+typ,not support);put('reject'+typ,rej);put('retest'+typ,touch)
    def on(f):return x.get(f+str(n),False)
    put('oppZone',on('oppFVG') or on('oppOB'))
    put('confluence',on('oppFVG') and on('oppOB'))
    put('noSupport',on('noFVG') and on('noOB'))
    put('MSSzone',on('oppMSS') and on('oppZone'))
    put('MSSreject',on('oppMSS') and (on('rejectFVG') or on('rejectOB')))
    put('MSSconf',on('oppMSS') and on('confluence'))
 for name,keys in {'bothMSS':['oppMSS1','oppMSS5'],'bothReject':['oppMSS1','oppMSS5','oppZone5'],'bothWalls':['oppZone1','oppZone5'],'bothFVG':['oppFVG1','oppFVG5'],'bothOB':['oppOB1','oppOB5'],'noBOSwall':['noBOS1','oppZone5'],'failedWall':['failBOS1','oppZone5'],'weakF1zone':['F1wide','oppZone5'],'failedFVG':['failBOS1','oppFVG5'],'MSSconflict':['oppMSS5','oppZone1','noSupport1'],'strongCounter':['oppMSS5','confluence1','noSupport1'],'swingFVG':['nearSwing1','oppFVG5'],'sweepOB':['rejectHigh1','oppOB5'],'doubledown':['oppHold1','oppHold5'],'breakfail':['failBOS1','oppMSS5'],'oppFresh':['oppRecent1','oppRecent5']}.items():
    x[name]=all(x.get(q,False) for q in keys)
 return {q for q,v in x.items() if v}

def _research_wide_signals(d,r,p,scale):
    o,h,l,c,t,ix=d
    i=ix[r['signal_time']];j=ix.get(r.get('reference'),i-1);k=ix[r['entry_time']]
    assert k==i+1 and j<=i and i>=3
    s=1 if r['side']=='CE' else -1
    H,L,O,C=(h,l,o,c) if s>0 else (-l,-h,-o,-c)
    px=s*o[k];risk=px-s*r['sl']
    if risk<=0:return []
    A=max(.01,np.mean(H[max(0,i-10):i]-L[max(0,i-10):i]))
    tests=[]
    if i>=5 and r['setup']=='CORE' and p and px-min(L[i-5:i])>=3*risk*scale and O[0]<s*p[2]-risk*scale:tests.append('extension')
    if i>=15:
        end=(i+1)//5*5
        e15=(i+1)//15*15
        if i>=30:
            hi=max(H[i-30:i]);lo=min(L[i-30:i])
            if sum((L[i-5:i]<=px)&(H[i-5:i]>=px))>=3 and C[end-1]<O[end-5] and px>lo+.75*scale*max(.01,hi-lo):tests.append('overlap')
            if abs(O[j]-C[j])<=.25*A/scale and C[e15-1]<min(L[e15-30:e15-15]) and any(0<O[n]-px<risk and O[n]-C[n]>np.mean(H[i-30:i]-L[i-30:i])*scale for n in range(i-30,i)):tests.append('counter')
        if i-j>=3 and max(H[end-5:end])<=max(H[end-10:end-5]) and min(L[end-5:end])>=min(L[end-10:end-5]) and abs(C[e15-1]-O[e15-15])<.2/scale*max(.01,max(H[e15-15:e15])-min(L[e15-15:e15])):tests.append('doji')
        if H[i]-C[i]>=.2*scale*max(.01,H[i]-L[i]) and px>=max(H[:i])-.5*A/scale:
            ov=[]
            for n in range(i-14,i):
                w=max(0,min(H[n],H[n-1])-max(L[n],L[n-1]))
                ov.append(w/max(.01,min(H[n]-L[n],H[n-1]-L[n-1])))
            if np.mean(ov)>=.7*scale:tests.append('crowded')
    return tests

def _research_htf_flags(d,r,p,M):
 o,h,l,c,t,ix=d;i=ix[r['signal_time']];k=ix[r['entry_time']];s=1 if r['side']=='CE' else -1
 O,H,L,C=(o,h,l,c) if s==1 else (-o,-l,-h,-c)
 px=s*r['entry'];risk=px-s*r['sl'];f=set()
 if risk<=0:return f
 # Previous completed HTF candle(s). Reject continuation toward a swept liquidity high which remains uncleared.
 for n in (5,15,30):
  z=(i+1)//n
  if z<3:continue
  oo=O[:z*n:n];hh=H[:z*n].reshape(z,n).max(1);ll=L[:z*n].reshape(z,n).min(1);cc=C[n-1:z*n:n]
  for j in range(max(1,z-4),z):
   # close back in previous range on sweep; remain un-reclaimed; current entry in upper half or within 1R of sweep.
   if hh[j]>hh[j-1] and cc[j]<hh[j-1] and cc[j]<(hh[j]+ll[j])/2 and max(C[(j+1)*n:i+1],default=-np.inf)<=hh[j] and 0<hh[j]-px<=risk:
    f.add(f'sweep{n}')
    if cc[j]<oo[j]:f.add(f'sweepOpp{n}')
    if f'oppMSS5' in M:f.add(f'sweepBOS{n}')
   # opposing 5/15/30 full body engulf of previous candle, entry inside upper portion of impulse, not reclaimed.
   if cc[j]<oo[j] and cc[j]<ll[j-1] and oo[j]>=cc[j-1] and (oo[j]-cc[j])>=.6*(hh[j]-ll[j]) and max(C[(j+1)*n:i+1],default=-np.inf)<=hh[j] and (hh[j]+ll[j])/2<=px<=hh[j]:
    f.add(f'engulf{n}')
    if 'oppMSS5' in M:f.add(f'engulfBOS{n}')
   # narrow inside range with unreclaimed prior sweep: trading into range wall.
   if hh[j]<=hh[j-1] and ll[j]>=ll[j-1] and max(C[(j+1)*n:i+1],default=-np.inf)<=hh[j-1] and 0<hh[j-1]-px<=.5*risk and px>=ll[j-1]:
    f.add(f'insideWall{n}')
    if 'oppMSS5' in M:f.add(f'insideWallBOS{n}')
 # unreclaimed opposing HTF FVG+OB combined or narrower directional confirmation no space
 htf=r.get('htf',{});v=r.get('lock_features',{})
 for n in (5,15,30):
  if htf.get(f'OB{n}_inside',0)>0 and htf.get(f'FVG{n}_inside',0)>0:f.add(f'overlapOBFVG{n}')
  if htf.get(f'OB{n}_inside',0)>0 and 'oppMSS5' in M:f.add(f'HTFOB{n}BOS')
  if htf.get(f'FVG{n}_inside',0)>0 and 'oppMSS5' in M:f.add(f'HTFFVG{n}BOS')
  if htf.get(f'FVG{n}_inside',0)>0 and htf.get(f'FVG{n}_support',0)==0 and htf.get(f'OB{n}_support',0)==0 and 'oppMSS5' in M:f.add(f'HTFNoSupport{n}')
 # repeated close failures near existing resistance over a 15m window
 for n in (10,15,20):
  if v.get(f'range_unresolved{n}',0) and v.get(f'range_rejects{n}',0)>=2 and v.get(f'range_wallroom{n}',99)<=.5:
   f.add(f'failedRange{n}')
   if 'oppMSS5' in M:f.add(f'failedRangeBOS{n}')
 return f

def _research_exit_events(d):
 o,h,l,c,t,ix=d;n=len(t);result={}
 for s in (1,-1):
  O,H,L,C=(s*o,h if s==1 else -l,l if s==1 else -h,s*c)
  A=np.array([max(.01,np.mean(H[max(0,i-10):i]-L[max(0,i-10):i])) if i else H[0]-L[0] for i in range(n)])
  for w in (2,5):
   # Signal opposite direction: close past last confirmed directional pullback high.
   ph=[j for j in range(w,n-w) if H[j]>max(H[j-w:j]) and H[j]>=max(H[j+1:j+w+1])]
   pl=[j for j in range(w,n-w) if L[j]<min(L[j-w:j]) and L[j]<=min(L[j+1:j+w+1])]
   bos=[];pull=[];lvl=None;q=-100;ref=None;seq=[]
   for i in range(2*w+1,n-1):
    p=next((v for v in reversed(ph) if v+w<i),None);bb=next((v for v in reversed(pl) if v+w<i),None)
    if p is not None and bb is not None and bb>p and C[i]>H[p]+.1*A[i] and C[i-1]<=H[p] and C[i]-O[i]>=.6*(H[i]-L[i]) and C[i]-O[i]>=.8*A[i]:
     lvl=H[p];q=i;floor=L[bb];ref=None
     bos.append((i,p,q));seq.append((i,p,bb))
    if lvl is None or i<=q:continue
    if i-q>15 or C[i]<floor or C[i]<lvl-.5*A[i]:lvl=None;continue
    if C[i]<O[i] and C[i-1]>O[i-1] and L[i]<L[i-1]:ref=i
    if ref is not None and i>ref and i-ref<=4 and C[i]>H[ref] and C[i]>lvl and C[i]-O[i]>=.5*(H[i]-L[i]):
     pull.append((i,ref,q));lvl=None
   result[(s,w,'BOS')]=bos;result[(s,w,'PB')]=pull
  # 5m BOS signal, close beyond most recent confirmed swing; 1m fresh pullback afterwards
  z=n//5;oo=O[:z*5:5];hh=H[:z*5].reshape(z,5).max(1);ll=L[:z*5].reshape(z,5).min(1);cc=C[4:z*5:5]
  pivh=[j for j in range(2,z-2) if hh[j]>max(hh[j-2:j]) and hh[j]>=max(hh[j+1:j+3])]
  pivl=[j for j in range(2,z-2) if ll[j]<min(ll[j-2:j]) and ll[j]<=min(ll[j+1:j+3])]
  arr=[]
  for i in range(5,z):
   p=next((j for j in reversed(pivh) if j+2<i),None);l0=next((j for j in reversed(pivl) if j+2<i),None)
   if p is not None and l0 is not None and l0>p and cc[i]>hh[p] and cc[i-1]<=hh[p] and cc[i]-oo[i]>=.6*(hh[i]-ll[i]):
    arr.append((i*5+4,p*5,i*5+4))
  result[(s,5,'HTF')]=arr
  # Opposite 1m BOS+pback within 15 min after HTF BOS.
  result[(s,5,'HTFPB')]=[(i,p,q) for i,p,q in result[(s,2,'PB')] if any(0<=i-z[0]<=15 for z in arr)]
 return result


def _s7_s8_context_flags(data, r, options, m):
    o,h,l,c,t,ix=data
    i=ix[r['signal_time']];k=ix[r['entry_time']]
    sign=1 if r['side']=='CE' else -1
    H,L,O,C=(h,l,o,c) if sign==1 else (-l,-h,-o,-c)
    px=sign*o[k];risk=px-sign*r['sl']
    if i<3 or risk<=0 or i>=k:return
    A=max(.01,np.mean(H[max(0,i-10):i]-L[max(0,i-10):i]))
    if options.enable_s7 and i>=30 and r['pullback']>1:
        if abs(C[i]-O[i-30])<np.mean(H[i-30:i]-L[i-30:i]):m.add('S7')
    if options.enable_s8 and i>=15 and 'insideOB1' in m:
        if abs(max(H[i-15:i])-px)<.25*A:m.add('S8')

def _s9_block(data,r):
    if r.get('continuation_type') or r['setup']!='CORE':return False
    o,h,l,c,t,ix=data;i=ix[r['signal_time']];k=ix[r['entry_time']]
    sign=1 if r['side']=='CE' else -1
    if i<3 or sign*(o[k]-r['sl'])<=0 or i>=k:return False
    A=max(.01,np.mean(h[max(0,i-10):i]-l[max(0,i-10):i]))
    end=(i+1)//15*15
    return A>=15 and end>=15 and sign*o[k]<sign*o[end-15]

def _s10_block(data,r):
    o,h,l,c,t,ix=data;i=ix[r['signal_time']];k=ix[r['entry_time']]
    sign=1 if r['side']=='CE' else -1
    O,H,L,C=(o,h,l,c) if sign==1 else (-o,-l,-h,-c)
    if i<25 or O[k]-sign*r['sl']<=0:return False
    a=i-25;hh=H[a:i];ll=L[a:i];cc=C[a:i]
    top=max(hh);bot=min(ll);W=top-bot
    if W<=0:return False
    mid=(top+bot)/2
    cross=int(np.sum((cc[:-1]>mid)!=(cc[1:]>mid)))
    peaks=[v for v in range(1,24) if hh[v]>=hh[v-1] and hh[v]>hh[v+1] and hh[v]>=top-.22*W]
    troughs=[v for v in range(1,24) if ll[v]<=ll[v-1] and ll[v]<ll[v+1] and ll[v]<=bot+.22*W]
    return (len(peaks)>=2 and len(troughs)>=2 and cross>=3 and bot<O[k]<top and C[i]<top
            and abs(C[i]-O[a])<=.2*max(.01,sum(abs(np.diff(C[a:i+1])))))

CONTINUATION_TYPES=('FAILED_PULLBACK_CONTINUATION','INTERNAL_BOS_CONTINUATION')

def continuation_candidates(day,data,options):
    o,h,l,c,t,ix=data;n=len(t)
    result=[]
    # Major and internal wings are separate, causal confirmation windows.
    def known_pivots(H,L,wing):
        events={}
        for j in range(wing,n-wing):
            hi=H[j]>max(H[j-wing:j]) and H[j]>=max(H[j+1:j+wing+1])
            lo=L[j]<min(L[j-wing:j]) and L[j]<=min(L[j+1:j+wing+1])
            if hi!=lo:events[j+wing]=(j,1 if hi else -1)
        return events
    major_events=known_pivots(h,l,options.continuation_major_wing)
    # Native major bias changes only on a close through the protected swing.
    states=[];latest={};bias=0;protected=None;bos=None
    consumed=set()
    for i in range(n):
        if i in major_events:
            j,k=major_events[i];latest[k]=j
        for s in (1,-1):
            if s not in latest or -s not in latest:continue
            a,b=latest[s],latest[-s]
            if a>=i or b>=i or (s,a) in consumed:continue
            edge=h[a] if s==1 else l[a]
            if s*(c[i]-edge)<=E:continue
            if bias==-s and protected is not None and s*(c[i]-(h[protected] if s==1 else l[protected]))<=E:continue
            consumed.add((s,a))
            if bias!=s or b>(protected if protected is not None else -1):
                bias,protected,bos=s,b,i
        states.append((bias,protected,bos))
    for s in (1,-1):
        O,H,L,C=(o,h,l,c) if s==1 else (-o,-l,-h,-c)
        A=np.maximum(E,np.array([np.mean((H-L)[max(0,i-10):i]) if i else H[0]-L[0] for i in range(n)]))
        ev=known_pivots(H,L,options.continuation_internal_wing);piv=[];internal=[]
        for i in range(n):
            if i in ev:
                j,k=ev[i]
                if piv and piv[-1][1]==k:
                    q=piv[-1][0]
                    if (H[j]>H[q] if k==1 else L[j]<L[q]):piv[-1]=(j,k)
                else:piv.append((j,k))
            # Countertrend sequence: high, low, lower high, lower low.
            if len(piv)>=4 and [k for _,k in piv[-4:]]==[1,-1,1,-1]:
                a,b,j,k=[q for q,_ in piv[-4:]]
                if (H[j]<H[a]-E and L[k]<L[b]-E and C[i]>H[j]+E and i>0 and C[i-1]<=H[j]+E
                    and C[i]-O[i]>=options.continuation_bos_body*max(E,H[i]-L[i])
                    and C[i]-H[j]>=options.continuation_bos_atr*A[i]):
                    bias,pr,mb=states[i]
                    if bias==s and pr is not None and mb is not None:
                        top=int(mb+np.argmax(H[mb:i+1]))
                        if top<=a and H[top]>C[i]+E and min(L[pr:i+1])>=L[pr]-E:
                            internal.append((i,j,k,pr,top,mb))
            if i<10 or i+1>=n or t[i+1]>='15:00':continue
            if C[i]<=O[i]+E or (C[i]-O[i])/max(E,H[i]-L[i])<options.continuation_body:continue
            ref=None
            # Existing candle pattern: opposing bar takes prior directional
            # candle low (mirrored high for PE), then first close beyond ref.
            for j in range(i-1,max(0,i-4),-1):
                prior=next((q for q in range(j-1,max(-1,j-4),-1) if C[q]>O[q]+E),None)
                if prior is None or C[j]>=O[j]-E or L[j]>=L[prior]-E:continue
                if C[i]<=H[j]+E or max(C[j+1:i],default=-np.inf)>H[j]+E:continue
                ref=j;break
            if ref is None:continue
            j=ref;risk=s*(o[i+1]-s*L[i])
            if risk<=E or risk>25+E or s*o[i+1]<=H[j]+E:continue
            if C[i]-H[j]<options.continuation_break_atr*A[i]:continue
            bias,pr,mb=states[i]
            major_valid=bias==s and pr is not None and mb is not None and min(L[pr:i+1])>=L[pr]-E
            # Use the last two COMPLETED 15-minute candles only.
            completed=(i+1)//15*15
            if options.continuation_htf_displacement and (completed<30 or
                C[completed-1]-O[completed-30]<options.continuation_htf_displacement*A[i]):continue
            side='CE' if s==1 else 'PE'
            base=dict(date=day,setup_family='CORE',side=side,pullback=1,
                      reference=t[j],signal_time=t[i],entry_time=t[i+1],entry=float(o[i+1]),
                      sl=float(s*L[i]),A=float(A[i]),risk_A=float(risk/A[i]),
                      body_A=float((C[i]-O[i])/A[i]),bodypct=float((C[i]-O[i])/max(E,H[i]-L[i])),
                      qualified=True,continuation_major_bos=t[mb] if mb is not None else '',continuation_protected=float(s*L[pr]) if pr is not None else None,
                      continuation_protected_index=pr,continuation_major_index=mb)
            # Existing F1/F2 use CORE-specific feature definitions.
            probe=dict(base,setup='CORE')
            probe['lock_features']={'efficiency10':abs(C[i]-C[i-10])/max(E,np.abs(np.diff(C[i-10:i+1])).sum())}
            if options.enable_f1 and weak_pullback_f1(probe,data):continue
            if options.enable_f2 and extreme_consolidation_f2(probe,data):continue
            base['lock_features']=probe['lock_features']
            if options.enable_failed_pullback_continuation:
                result.append(dict(base,setup=CONTINUATION_TYPES[0],continuation_state_at_signal=mb))
            if options.enable_internal_bos_continuation and major_valid:
                match=next((z for z in reversed(internal) if z[0]<j and i-z[0]<=options.continuation_window
                            and z[3]==pr and z[5]==mb and min(L[z[0]:i+1])>=L[z[2]]-E
                            and max(H[z[0]:i+1])<H[z[4]]-E and s*o[i+1]<H[z[4]]-E),None)
                if match:
                    q,_,_,_,top,_=match
                    fvg_retest=any(L[g]>H[g-2]+E and L[j]<=L[g]+E and H[j]>=H[g-2]-E
                                   and min(C[g+1:i+1])>=H[g-2]-E and C[i]>L[g]+E
                                   for g in range(max(2,q),j))
                    if (H[top]-s*o[i+1]>=options.continuation_room_r*risk and
                        (not options.continuation_fvg_retest or fvg_retest)):
                        result.append(dict(base,setup=CONTINUATION_TYPES[1],continuation_bos=t[q],
                                           continuation_range_edge=float(s*H[top])))
    return result,states

def _allowed_type1(data,r,realized,states,strict):
 o,h,l,c,t,ix=data;s=1 if r['side']=='CE' else -1
 same=[z for z in realized if z['side']==r['side']]
 if len(same)!=1:return False
 tr=same[0]
 if tr['reason']!='SL' or tr['net']>=0 or setup_family(tr)!='CORE':return False
 a,e=ix[tr['entry_time']],ix[tr['exit_time']];i,j=ix[r['signal_time']],ix[r['reference']]
 if not a<=e<j<i or i-e>25 or a<3:return False
 O,H,L,C=(o,h,l,c) if s==1 else (-o,-l,-h,-c)
 # known local BOS before initial trade; original protective swing stays intact
 prior=[q for q in range(max(3,a-35),a) if C[q]>max(H[max(0,q-5):q])+E]
 bias,prot,mb=states[a-1]
 if not prior and bias!=s:return False
 if prior:
  q=prior[-1];known=[z for z in range(2,q-1) if L[z]<min(L[z-2:z]) and L[z]<=min(L[z+1:z+3])]
  protected=L[known[-1]] if known else min(L[:q+1])
 else:protected=L[prot]
 if min(C[a:i+1])<protected-E:return False
 if bias==s and prot is not None and min(C[a:i+1])<L[prot]-E:return False
 # no major BOS opposite the original direction after entry
 if any(st[0]==-s and st[2] is not None and st[2]>=a for st in states[a:i+1]):return False
 # directional resumption must happen after the SL and before fresh pullback reference.
 edge=max(s*tr['entry'],max(H[a:e],default=s*tr['entry']))
 bos=None
 for q in range(e+1,j):
  lev=edge if strict else max(H[max(e,q-3):q])
  A=max(.01,np.mean(H[max(0,q-10):q]-L[max(0,q-10):q]))
  if C[q]>lev+E and C[q]-O[q]>=.6*max(E,H[q]-L[q]) and C[q]-O[q]>=.6*A:
   bos=q;break
 if bos is None:return False
 if not strict and C[bos]<=s*tr['sl']+E:return False
 r['continuation_bos']=t[bos];r['continuation_failed_entry']=tr['entry_time'];return True
def _continuation_gate(r,data,realized,states,previous,options,ctx,virtual_seeds=()):
 typ=r['continuation_type']
 o,h,l,c,t,ix=data;i=ix[r['signal_time']];k=i+1;s=1 if r['side']=='CE' else -1
 A=max(.01,np.mean(h[max(0,i-10):i]-l[max(0,i-10):i]));end=k//15*15
 if s*(c[i]-c[i-10])<0:return False
 if typ==CONTINUATION_TYPES[0] and s*(c[i]-o[i])<1.2*A:return False
 if typ==CONTINUATION_TYPES[1] and (end<30 or s*(c[end-1]-o[end-30])<2*A):return False
 if typ==CONTINUATION_TYPES[0] and not _allowed_type1(data,r,sorted([*realized,*virtual_seeds],key=lambda z:z['entry_time']),states,False):return False
 if options.enable_s10 and _s10_block(data,r):
  r['continuation_filter']='S10';return False
 same=[z for z in realized if z['side']==r['side']]
 if len(same)>=3:return False
 if typ==CONTINUATION_TYPES[1] and any(z.get('continuation_bos')==r['continuation_bos'] for z in same):return False
 if entry_filter_reasons(data,r,previous):return False
 rr,cc=_research_candidate_context(data,[r],previous,options)
 k=(r['entry_time'],r['side'],r['setup'])
 if not rr[0]['qualified'] or _research_order_filter(r,cc[k]):return False
 ctx[k]=cc[k]
 return True

def _public_trade(row):
    return dict(row,setup=row['continuation_type']) if row.get('continuation_type') else row

def _research_candidate_context(data, rows, previous, options):
    """Rebuild the same candidate-level context as the research, per session."""
    o,h,l,c,t,ix=data
    # Pivots are only considered when their right confirmation bars are complete.
    n=len(t)
    piv={w:([j for j in range(w,n-w) if h[j]>max(h[j-w:j]) and h[j]>=max(h[j+1:j+w+1])],
            [j for j in range(w,n-w) if l[j]<min(l[j-w:j]) and l[j]<=min(l[j+1:j+w+1])])
         for w in (5,8)}
    context={}
    for r in rows:
        key=(r['entry_time'],r['side'],r['setup'])
        m=_research_market_checks(data,r,previous)
        hf=_research_htf_flags(data,r,previous,m)
        s=1 if r['side']=='CE' else -1
        R=s*(r['entry']-r['sl'])
        # Same key semantics as the research: last candidate context of a
        # duplicate key, not the result of any later trade.
        context[key]=(m,hf, R, _research_wide_signals(data,r,previous,.90),
                                    _research_wide_signals(data,r,previous,.95))
    for r in rows:
        key=(r['entry_time'],r['side'],r['setup'])
        _s7_s8_context_flags(data,r,options,context[key][0])
    out=[]
    for r in rows:
        if options.enable_structure_filters and r['qualified']:
            i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1
            H,L,C=(h,l,c) if s==1 else (-l,-h,-c)
            highs,lows=piv[5] if s==1 else piv[5][::-1]
            hs=[j for j in highs if j+5<=i and j>=i-90];ls=[j for j in lows if j+5<=i and j>=i-90]
            rev=(r['setup']=='STRUCTURE_REVERSAL' and len(hs)>=2 and len(ls)>=2
                 and H[hs[-1]]<H[hs[-2]]-E and L[ls[-1]]<L[ls[-2]]-E and C[i]<=H[hs[-1]]+E)
            ahead=[H[j] for j in piv[8][0 if s==1 else 1] if j+8<=i and j>=i-120
                   and H[j]>s*r['entry']+E and max(C[j+1:i+1])<=H[j]+E]
            risk=s*(r['entry']-r['sl'])
            room=(r['setup']=='open_price_pullback_2' and risk>0 and bool(ahead)
                  and min(ahead)-s*r['entry']<.5*risk)
            if rev or room:r=dict(r,qualified=False,structure_filter='S1' if rev else 'S2')
        out.append(r)
    return out,context

def _research_order_filter(row, ctx):
    m,hf,R,w90,w95=ctx
    if row['setup']=='REVERSAL_PULLBACK_RELEASE' and {'oppMSS5','insideOB5'}<=m:return ('S3',)
    if {'oppMSS5','oppZone1','noSupport1'}<=m:return ('S4',)
    if 'engulfBOS30' in hf and {'insideFVG5','rejectFVG5'}&m:return ('S5',)
    if 'sweepOpp15' in hf and {'insideFVG5','noBOS5'}<=m:return ('S6',)
    if 'extension' in w90:return ('F3_WIDE',)
    if 'overlap' in w95:return ('F4_WIDE',)
    if 'S7' in m:return ('S7',)
    if 'S8' in m:return ('S8',)
    return ()

def _research_position_class(base, data, context, options):
    signals={k:{x[0]:x[2] for x in v} for k,v in _research_exit_events(data).items()}
    class ResearchPosition(base):
        def close_bar(self,o,h,l,c,i):
            super().close_bar(o,h,l,c,i)
            if self.pending or self.r.get('virtual_entry'):return
            s=self.s;r=self.r
            m,hf,R,_,_=context[(r['entry_time'],r['side'],r['setup'])]
            floors=[]
            if options.enable_profit_e1_e3:
                if 'oppZone5' in m and self.peak>=80:floors.append(50) # E1
                if r['setup']!='CORE' and self.peak>=80:floors.append(5) # E2
                if r['pullback']>1 and self.peak>=100:floors.append(65) # E3
            if floors:
                px=self.entry+s*max(floors)
                if s*(px-self.stop)>E:
                    self.stop=px;self.sr='SELECTIVE_PROFIT_LOCK'
                    if s*(c[i]-px)<=E:self.pending='SELECTIVE_PROFIT_LOCK_CLOSE'
            if not options.enable_profit_e4_e6 or self.pending or hasattr(self,'comparison_exit'):return
            floors=[]
            if r['setup']!='CORE' and self.peak>=90:floors.append(40) # E4
            if r['setup'].startswith('SMC_NEW') and self.peak>=70:floors.append(5) # E6
            opp=signals.get((-s,5,'BOS'),{})
            if R>0 and self.peak>=5*R and i in opp and opp[i]>=self.k:
                floor=max(3,.25*R) # E5: initial candidate risk, before execution stop adjustment
                gain=s*(c[i]-self.entry)
                if gain>floor:
                    if options.enable_profit_e7 and 80<=self.peak<100 and r['setup']!='REVERSAL_PULLBACK_RELEASE':
                        floor=max(floor,min(.5*self.peak,gain-2)) # E7
                    floors.append(floor)
            if not floors:return
            px=self.entry+s*max(floors)
            if s*(px-self.stop)>E and (not hasattr(self,'comparison_stop') or s*(px-self.comparison_stop)>E):
                self.comparison_stop=px
                self.comparison_due=s*(c[i]-px)<=E
    if not options.enable_e8:return ResearchPosition
    class E8Position(ResearchPosition):
        def close_bar(self,o,h,l,c,i):
            super().close_bar(o,h,l,c,i)
            if self.pending or self.r.get('virtual_entry') or hasattr(self,'comparison_exit'):return
            R=context[(self.r['entry_time'],self.r['side'],self.r['setup'])][2]
            if R<=0 or i-self.k<20:return
            fav=self.s*((h if self.s==1 else l)[self.k:i+1]-self.entry)
            peak=max(0.,float(fav.max()))
            last_peak=max([0]+list(np.flatnonzero(fav>=peak-1e-7)))
            if peak>=20 or i-self.k-last_peak<20:return
            if self.s*(c[i]-self.entry)>-.2*R:return
            opp=signals.get((-self.s,2,'BOS'),{})
            if i not in opp or opp[i]<self.k:return
            self.comparison_stop=self.entry+self.s*(self.s*(c[i]-self.entry))
            self.comparison_due=True
    return E8Position


def replay(data,rows,mode,position_cls,prefix=False,options=DEFAULT_OPTIONS,previous=None,day=None):
 o,h,l,c,t,ix=data;by={};active=None;locked=False;out=[];audit=[];piv=[]
 early_ifvg_used=False;failed_episode=None;range_locked=False
 research_enabled=options.enable_structure_filters or options.enable_profit_e1_e3 or options.enable_profit_e4_e6 or options.enable_e8 or options.enable_failed_pullback_continuation or options.enable_internal_bos_continuation
 research_context={}
 if research_enabled:
  rows,research_context=_research_candidate_context(data,rows,previous,options)
  if options.enable_profit_e1_e3 or options.enable_profit_e4_e6 or options.enable_e8:
   position_cls=_research_position_class(position_cls,data,research_context,options)
 # Keep the original scheduling state in out. In fixed mode an earlier
 # exit is recorded separately and cannot create a fresh entry slot.
 realized=[];virtual_seeds=[]
 def open_position(row, index):
  # Only test rows the original scheduler would actually fill.
  reasons=entry_filter_reasons(data,row,previous) if options.enable_f3_f7 else ()
  if not reasons and options.enable_structure_filters:
   reasons=_research_order_filter(row,research_context[(row['entry_time'],row['side'],row['setup'])])
  if not reasons and options.enable_s9 and _s9_block(data,row):reasons=('S9',)
  if reasons:
   row=dict(row,virtual_entry=True,entry_filters=reasons)
  return position_cls(row if row.get('continuation_type') else entry_stop_row(row,data,options),index,mode)
 def profit_exit(i,px,reason):
  if options.fixed_entries or options.enable_profit_e4_e6:
   result=active.finish(t[i],px,reason)
   result['mfe_before_original_sl']=round(max(active.pre_original_sl_mfe,result['mfe']),2)
   active.comparison_exit=result
  else:
   finish(i,px,reason)
 actual_failure=None;actual_failure_index=-1;actual_rows=[]
 actual_bars=[Bar(tt,oo,hh,ll,cc) for tt,oo,hh,ll,cc in zip(t,o,h,l,c)] if options.enable_core_failure_protection else []
 for r in rows:by.setdefault(ix[r['entry_time']],[]).append(r)
 states=None
 if options.enable_failed_pullback_continuation or options.enable_internal_bos_continuation:
  date=day or (rows[0]['date'] if rows else None)
  if date:
   extras,states=continuation_candidates(date,data,options)
   for r in extras:
    row=dict(r,continuation_type=r['setup'],setup='CORE',pullback=2 if r['setup']==CONTINUATION_TYPES[0] else 1)
    by.setdefault(ix[row['entry_time']],[]).append(row)
 def finish(i,px,reason):
  nonlocal active,locked,failed_episode,actual_failure,actual_failure_index
  tr=active.finish(t[i],px,reason)
  tr['mfe_before_original_sl']=round(active.pre_original_sl_mfe,2)
  if 'ssl_original_sl' in active.r:
   tr.update({k:v for k,v in active.r.items() if k.startswith('ssl_')})
  if active.r['setup'] in OPEN_PRICE_SETUPS.values():
   tr.update({k:active.r[k] for k in ('open_price_reference','open_price_breakout','open_price_candle_count')})
  if getattr(active,'ssl6_exit',False):tr['ssl6_switch']=True
  out.append(tr)
  if active.r.get('virtual_entry') and 'S9' in active.r.get('entry_filters',()) and reason=='SL' and tr['net']<0:virtual_seeds.append(tr)
  if options.enable_core_failure_protection and reason=='SL' and tr['net']<0 and setup_family(active.r)=='CORE':
   # Match the tested gate: freeze from the failed trade's signal candle.
   actual_failure=Failure(active.r['signal_time'],t[i],'BUY' if active.s==1 else 'SELL')
   actual_failure_index=i;actual_rows.clear()
  if options.enable_episode_lock and reason=='SL' and tr['net']<0 and active.r['setup']=='REVERSAL_PULLBACK_RELEASE' and failed_episode is None:
   failed_episode=build_failed_episode(data,piv,active,i,i-1)
  # out includes virtual exits for the original scheduling and reversal rules.
  # Only real trades count toward PnL, trade statistics and daily locks.
  if not active.r.get('virtual_entry'):
   realized.append(getattr(active,'comparison_exit',tr))
   locked |= tr['net']>=150
  if options.daily_lock_100 and math.fsum(float(z['net']) for z in realized)>=100-E:
   locked=True
  active=None
 for i in range(len(t)):
  j=i-9
  if j>=8:
   hi=h[j]>max(h[j-8:j].max(),h[j+1:j+9].max());lo=l[j]<min(l[j-8:j].min(),l[j+1:j+9].min())
   if hi!=lo:piv.append((j,1 if hi else -1,h[j] if hi else l[j]))
  if active and not hasattr(active,'comparison_exit'):
   if options.exit_rule=='book100' and active.s*(o[i]-active.entry)>=100-E:
    active.peak=max(active.peak,active.s*(o[i]-active.entry))
    profit_exit(i,o[i],'BOOK_GAP')
   elif hasattr(active,'comparison_stop') and (active.comparison_due or active.s*(o[i]-active.comparison_stop)<=E):
    profit_exit(i,o[i],'TRAIL_GAP')
  if active:
   if active.pending:finish(i,o[i],active.pending)
   elif t[i]>='15:10':finish(i,o[i],'EOD')
   elif active.s*(o[i]-active.stop)<=E:finish(i,o[i],active.sr)
  if options.enable_episode_lock and failed_episode is not None and i>0:
   failed_episode,released=update_structural_episode(data,i-1,failed_episode)
   if released:range_locked=False
  cutoff=options.cutoff_1430 and t[i]>'14:30'
  for r in sorted(by.get(i,[]),key=lambda x:x['setup'].startswith('ICT_')):
   p=active
   allowed=r['qualified']
   if r.get('continuation_type'):
    allowed=allowed and active is None and not locked and not cutoff and _continuation_gate(r,data,realized,states,previous,options,research_context,virtual_seeds)
   if options.selective_pb2 and r.get('post_bos_pb2'):
    allowed=allowed and not out and active is None
   if r['setup']=='HTF_OB_SWEEP_PULLBACK' and active is not None:
    allowed=False
   if allowed and r['setup']=='CORE' and not out and active is None and r['side']=='CE':
    allowed=(r.get('post_bos_pb2',False) or opening_core_reversal_guard(data,ix[r['signal_time']],r['side']))
   if r['setup']=='SMC_NEW_FVG' and (not out or out[-1]['side']==r['side'] or i-ix[out[-1]['exit_time']]>30):allowed=False
   if mode=='previous' and (r['pullback']>3 or r['setup'] in ('REVERSAL_PULLBACK_RELEASE',) or r['setup'].startswith('SWEEP_')):allowed=False
   if mode=='unlimited' and (r['setup']=='REVERSAL_PULLBACK_RELEASE' or r['setup'].startswith('SWEEP_')):allowed=False
   if mode=='unlimited_reversal' and r['setup'].startswith('SWEEP_'):allowed=False
   if r['setup'].startswith('ICT_'):
    allowed=allowed and active is None and not any(z['setup'].startswith('ICT_') for z in out)
    if allowed and options.enable_f3_f7 and entry_filter_reasons(data,r,previous):allowed=False
    if allowed and options.enable_structure_filters and _research_order_filter(r,research_context[(r['entry_time'],r['side'],r['setup'])]):allowed=False
   rejection=None
   if allowed and options.enable_core_failure_protection and actual_failure is not None:
    if i<=actual_failure_index:allowed=False;rejection='ACTUAL_FAILED_RANGE'
    else:
     # Use completed candles only. Retain qualified candidate history to
     # reconstruct BUILD/LOCKED/WAIT_PULLBACK transitions exactly as tested.
     ar=dict(time=r['signal_time'],side='BUY' if r['side']=='CE' else 'SELL',reference=r['reference'],decision='STRUCTURE_PASS',entry_decision='STRUCTURE_PASS',local_bos=actual_local_bos(actual_bars[:i],r['side']))
     actual_rows.append(ar)
     aa,_=failed_range_gate(actual_bars[:i],[x for x in actual_rows if x['time']>actual_failure.failure_time],actual_failure)
     if not aa or aa[-1]['reentry_decision']!='STRUCTURE_PASS':allowed=False;rejection='ACTUAL_FAILED_RANGE'
     elif aa[-1]['range_state']=='OFF':actual_failure=None
   if allowed and options.enable_episode_lock and failed_episode is not None:
    if r['setup']=='REVERSAL_PULLBACK_RELEASE' and r['side']==failed_episode['side'] and active is None and not locked:range_locked=True
    if range_locked:allowed=False;rejection='STRUCTURAL_EPISODE_LOCK'
   if allowed and r['setup']==EARLY_IFVG_SETUP and (early_ifvg_used or active is not None):
    allowed=False;rejection='EARLY_IFVG_SESSION_LIMIT' if early_ifvg_used else 'EARLY_IFVG_ACTIVE_POSITION'
   if not allowed:decision=rejection or r.get('continuation_filter') or 'FILTER_BLOCK'
   elif locked:decision='DAILY_LOCK'
   elif active is None and cutoff:decision='AFTER_1430'
   elif active is None:
    active=open_position(r,i);decision='ENTER'
    if r['setup']==EARLY_IFVG_SETUP:early_ifvg_used=True
   elif r['setup'].startswith(('SMC_NEW_','ICT_')):decision='NEW_SETUP_ACTIVE_BLOCK'
   elif active.r['side']==r['side']:decision='SAME_SIDE_ACTIVE'
   else:
    s=active.s;profit=s*(c[i-1]-active.entry);ret=profit/max(active.peak,1e-9);pp=[z for z in piv if active.k<=z[0]<active.peak_i and z[1]==-s];level=pp[-1][2] if pp else active.r['sl'];br=-s*(c[i-1]-level)/r['A'];ok=(active.peak>=100 and ret>=.7) if r['setup']=='CISD_RECLAIM' else br>=.5
    if 'tight' in mode and r['setup']!='CISD_RECLAIM':ok=br>=1.0 and r['body_A']>=1.0 and r['bodypct']>=.65
    # SSL6 is an additional narrow release of the existing OSRE gate.
    ssl6_override=not ok and ssl6_can_switch(active,r,data,i,options)
    if ssl6_override:active.ssl6_exit=True
    if ok or ssl6_override:
     finish(i,o[i],'OSRE_'+r['setup'])
     if locked:decision='EXIT_ONLY_DAILY_LOCK'
     elif cutoff:decision='EXIT_ONLY_TIME'
     else:
      decision='SWITCH'
      active=open_position(r,i)
    else:decision='MAJOR_STRUCTURE_BLOCK'
   record=active.r if decision in ('ENTER','SWITCH') else r
   if decision in ('ENTER','SWITCH') and record.get('virtual_entry'):
    decision='VIRTUAL_'+record['entry_filters'][0]
   audit.append(dict(record,mode=mode,decision=decision,active_before=None if p is None else p.r['signal_time']))
  if prefix and i==len(t)-1:
   state=None if active is None else dict(row=active.r,stop=active.stop,stop_reason=active.sr,peak=active.peak,mae=active.mae)
   if active and active.r.get('virtual_entry'):
    return realized,audit,None
   if active and hasattr(active,'comparison_exit'):
    return realized+[active.comparison_exit],audit,None
   return realized,audit,state
  if active:
   adv=l[i] if active.s==1 else h[i]
   s=active.s
   fav=h[i] if s==1 else l[i]
   if (hasattr(active,'comparison_stop') and not hasattr(active,'comparison_exit')
       and s*(adv-active.comparison_stop)<=E and s*(active.comparison_stop-active.stop)>E):
    profit_exit(i,active.comparison_stop,'TRAIL')
   # On an ambiguous bar the already active stop is evaluated first.
   if s*(adv-active.stop)<=E:
    finish(i,min(active.stop,o[i]) if s==1 else max(active.stop,o[i]),active.sr)
   elif (options.exit_rule=='book100' and not hasattr(active,'comparison_exit')
         and s*(fav-active.entry)>=100-E):
    active.peak=100.
    active.pre_original_sl_mfe=max(active.pre_original_sl_mfe,100.)
    profit_exit(i,active.entry+s*100,'BOOK')
    if active:active.close_bar(o,h,l,c,i)
   else:
    active.close_bar(o,h,l,c,i)
    if options.enable_profit_e4_e6 or not hasattr(active,'comparison_exit'):
     _update_profit_stop(active,c[i],options)
 assert active is None
 assert all(a['exit_time']<=b['entry_time'] for a,b in zip(realized,realized[1:]))
 return [_public_trade(r) for r in realized],audit


PROFILE='SMC56'
IMAGE_RULES=[('SMC20','SMC_NEW_DOUBLE',[('sweep_delay','>=',6),('shift_displacement','<=',1)]),('SMC19','SMC_NEW_FVG',[('shift_displacement','<=',1.2),('shift_gap','<=',.2)]),('SMC22','SMC_NEW_DOUBLE',[('shift_body','<=',.6),('shift_ratio','<=',.4)]),('SMC21','SMC_NEW_FVG',[('mother_bars','>=',1),('shift_displacement','<=',1.2)])]
RULES=[(n,z['setup'],z['conditions']) for n,z in zip(['CB-A','CB-B','CB-C','CB-D','CB-E','DB1','DB2','DB3','DB4','FV1','FV2','FV3','FV4','CB1','CB2','CB3','CB4'],WINNER_SAFE+NEXT_SMC)]
GENERIC={'daypos','failed_attempts10','failed_attempts20','overextension10','ref_range_A','break_A','efficiency10','range_rejects20','adverse_body5m3','pullback_age'}
PRI={'SMC_NEW_DOUBLE':1,'SMC_NEW_RANGE':2,'SMC_NEW_FVG':3,'SMC_NEW_EARLY_IFVG':4}

def image_features(r,d):
    """Reconstructed SMC19–22 features; numeric parity with 208 saved feature rows.
    All windows end at the signal bar. No saved features or trade data are used.
    """
    o,h,l,c,t,ix=d;i=ix[r['signal_time']];ref=ix[r['reference']]
    s=1 if r['side']=='CE' else -1;H=h if s==1 else -l;L=l if s==1 else -h;Z=s*c;O=s*o
    j=i-int(r['age']) if r['setup']=='SMC_NEW_DOUBLE' else ix[r['origin']]
    def avg(q):return max(.001,float(np.mean(H[max(0,q-10):q]-L[max(0,q-10):q]))) if q else max(.001,H[0]-L[0])
    if not 0<=j<=i:return {}
    f=dict(shift_body=(Z[j]-O[j])/avg(j),shift_ratio=(Z[j]-O[j])/max(.001,H[j]-L[j]),
           shift_displacement=max([0.]+[(Z[q]-O[q])/avg(q) for q in range(max(2,j-2),min(i,j+2)+1)]),
           shift_gap=max([0.]+[(L[q]-H[q-2])/avg(q) for q in range(max(2,j-1),min(i,j+2)+1)]),
           mother_bars=0,mother_width=0.,sweep_delay=np.nan)
    for q in range(max(0,ref-8),ref):
        if max(H[q+1:ref+1])<=H[q] and min(L[q+1:ref+1])>=L[q]:
            f['mother_bars']=ref-q;f['mother_width']=(H[q]-L[q])/avg(i);break
    piv=[q for q in range(3,j-3) if L[q]<min(L[q-3:q]) and L[q]<=min(L[q+1:q+4])]
    for q in range(max(3,j-20),j):
        pp=[v for v in piv if v+3<q]
        if pp and L[q]<L[pp[-1]] and Z[q]>L[pp[-1]]:f['sweep_delay']=j-q
    return f

class _OpenRef:
 def __init__(self,s,options):self.s=s;self.options=options;self.clear()
 def clear(self):self.a=self.q=self.ext=self.ext_t=None;self.age=0
 def step(self,b,st):
  s=self.s;o,h,l,c=b.transform(s);direction=c>o+_PB_E;opposite=c<o-_PB_E
  # Existing directional map is the trend gate; no extra EMA thresholds.
  if st.direction not in (0,s) or (st.protected is not None and s*(b.c-st.protected)<-_PB_E):self.clear();return None
  if self.a is None:
   if direction:self.a=b
   return None
  self.age+=1;ao,ah,al,ac=self.a.transform(s)
  def reset():
   self.clear();self.a=b if direction else None
  if c<al-_PB_E:reset();return None
  if self.q is None:
   if self.age!=1 or not (l<=ao+_PB_E and ((self.options.enable_open_price_pullback_1 and opposite) or (self.options.enable_open_price_pullback_2 and direction))):reset();return None
   self.q=b;self.ext=l;self.ext_t=b.t
  # C2 can be the confirmation itself. C3/C4 use the original C1.
  body=c-o;span=h-l;clean=direction and span>_PB_E and body/span>=.60-_PB_E and (h-c)/span<=.25+_PB_E and body<=30+_PB_E
  if c>ah+_PB_E and clean:
   a=self.a;q=self.q;ext=self.ext;et=self.ext_t;age=self.age;reset()
   return dict(time=b.t,side='BUY' if s==1 else 'SELL',reference=q.t,ref_high=q.h,ref_low=q.l,breakout=s*ah,breakout_source=a.t,close=b.c,body=round(body,2),body_pct=round(100*body/span,2),anchor=a.t,structure_reference=q.t,pullback_extreme=s*ext,pullback_extreme_time=et,body_ok=True,pb_open=1 if q.transform(s)[3]<q.transform(s)[0]-_PB_E else 2,pb_deep=ext<=al+_PB_E,pb_length=age+1)
  if self.age>=3:reset();return None
  if l<self.ext-_PB_E:self.ext=l;self.ext_t=b.t
  return None


def _open_structure_step(self,b,cands):
    self.local.step(b);sw=self.tracker;sw.step(b);old=self.direction;broken=False;opening=False
    hs=sw.levels(1);ls=sw.levels(-1)
    if not self.init_dir and (b.c>self.open.h+_PB_E or b.c<self.open.l-_PB_E):
        self.init_dir=self.direction=1 if b.c>self.open.h else -1
        initial=ls if self.direction==1 else hs
        self.protected_t,self.protected,_=initial[-1] if initial else (self.open.t,self.open.l if self.direction==1 else self.open.h,b.t)
        self.peak=b.h if self.direction==1 else b.l;opening=True
    if self.direction and self.protected is not None and self.direction*(b.c-self.protected)<-_PB_E:
        self.direction=0;self.pending=None;self.last_break=b.t;broken=True;self.peak=None
    # Opening anchor is provisional. A complete post-opening opposite
    # swing ladder plus a close through its latest trend swing supersedes it.
    opening_shift=False
    if self.direction and self.protected_t==self.open.t and not opening:
        s=-self.direction
        trend=[x for x in (hs if s==1 else ls) if x[0]>self.open.t]
        pull=[x for x in (ls if s==1 else hs) if x[0]>self.open.t]
        if (len(trend)>=2 and len(pull)>=2 and s*(trend[-1][1]-trend[-2][1])>_PB_E
                and s*(pull[-1][1]-pull[-2][1])>_PB_E and pull[-1][0]>trend[-1][0]
                and s*(b.c-trend[-1][1])>_PB_E):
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
        progressive=anchor is not None and s*(p-anchor[1])>_PB_E
        # A new directional structure requires break of the last completed
        # impulse swing, not just the entry-reference candle.
        bos=bool(trend and s*(b.c-trend[-1][1])>_PB_E)
        swing_pair=bool(len(pull)>=2 and s*(pull[-1][1]-pull[-2][1])>_PB_E and len(trend)>=2 and s*(trend[-1][1]-trend[-2][1])>_PB_E)
        ev=self.local.evidence(a,b)
        a.update(ev)
        reason='STRUCTURE_UNESTABLISHED'
        early_local=False
        if opening:reason='OPENING_REVERSAL'
        elif opening_shift:reason='OPENING_STRUCTURE_SHIFT'
        elif self.direction==s:
            if self.first and self.init_dir==s:
                if not (self.protected is not None and s*(p-self.protected)>_PB_E):reason='INITIAL_IMPULSE_NO_CONFIRMED_PULLBACK'
                elif s*(b.c-(self.open.h if s==1 else self.open.l))<=_PB_E:reason='FIRST_PULLBACK_INSIDE_OPENING'
                elif trend:reason='STRUCTURE_PASS'
                elif ev['local_bos'] and not ev['opposing_ladder'] and not ev['overlapping_swings'] and ev['local_impulse_time'] < a['structure_reference'] and ev['local_impulse_time'] > self.open.t:
                    # The local impulse is confirmed before the reference. A close
                    # beyond it qualifies the first continuation, without promoting
                    # a smaller swing into the opening primary structure.
                    # Require full adverse-side extreme penetration of the directional anchor.
                    ref=next(x for x in self.local.bars if x.t==a['structure_reference'])
                    anchor_bar=next(x for x in self.local.bars if x.t==a['anchor'])
                    if (a.get('pb_open',0) and ref.transform(s)[2]<=anchor_bar.transform(s)[0]+_PB_E) or ref.transform(s)[2]<anchor_bar.transform(s)[2]-_PB_E:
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
            if self.first or self.peak is None or s*(v-self.peak)>_PB_E:
                if self.protected is None or s*(p-self.protected)>_PB_E:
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
        if trend and pull and pull[-1][0]>trend[-1][0] and s*(v-trend[-1][1])>_PB_E and not self.first:
            t,p,_=pull[-1]
            if self.protected is None or s*(p-self.protected)>_PB_E:
                self.protected=p;self.protected_t=t
        if self.peak is None or s*(v-self.peak)>_PB_E:self.peak=v
    self.last_bar=b
    return out


def _open_probes(bars,options):
 lanes=[_pb_pending.Lane(1,bars[0]),_pb_pending.Lane(-1,bars[0])];st=_pb_engine.Structure(bars[0]);opens={s:_OpenRef(s,options) for s in (1,-1)};pending={};rows=[];events=[]
 for b in bars[1:]:
  candidates=[];proposed=[];new={}
  for lane in lanes:
   s=lane.s;o,h,l,c=b.transform(s);side='BUY' if s==1 else 'SELL'
   if s in pending:
    a=dict(pending[s]);body=c-o;span=h-l
    if span>_PB_E and 0<body<=25+_PB_E and body/span>=.60-_PB_E and (h-c)/span<=.25+_PB_E and c>s*a['breakout']+_PB_E:
     a.update(time=b.t,close=b.c,body=round(body,2),body_pct=round(100*body/span,2),body_ok=True);proposed.append(a)
   # Snapshot original pullback before the archived lane consumes the unclean break.
   snap=None
   if lane.ref is not None:
    snap=dict(side=side,reference=lane.ref.t,ref_high=lane.ref.h,ref_low=lane.ref.l,breakout=s*h,breakout_source=b.t,anchor=lane.anchor.t,structure_reference=lane.structure_ref or lane.ref.t,pullback_extreme=s*lane.pull_ext,pullback_extreme_time=lane.pull_ext_t)
   a,es=lane.step(b)
   p=opens[s].step(b,st)
   if a:candidates.append(a)
   elif p:
    candidates.append(p);events.append(dict(time=b.t,side=side,event='BREAK',reference=p['reference']))
   for ev,ref in es:
    events.append(dict(time=b.t,side=side,event=ev,reference=ref))
    if ev=='UNCLEAN_BREAK' and snap is not None:new[s]=snap
  normal=st.step(b,candidates);rows.extend(normal);normal_sides={r['side'] for r in normal}
  for a in proposed:
   if a['side'] in normal_sides:continue
   s=1 if a['side']=='BUY' else -1;ev=st.local.evidence(a,b);a.update(ev);a.update(signed_extension=round(s*(b.c-bars[0].o),2),decision='PENDING_PROBE',entry_decision='PENDING_PROBE',structure='PENDING_PROBE',direction_after=st.direction,qualification='PENDING_PROBE');rows.append(a)
  pending=new
 return rows,events


def _open_raw_audit(bars):
 rows,events=_pb_seq.probes(bars);base=_pb_seq.apply_location(rows,210)
 a0,_=_pb_seq.range_gate(bars,base,structural_release=True,lane_events=events)
 first=next((a for a in a0 if a['price_range_decision']=='STRUCTURE_PASS' and not a.get('pb_open',0)),None)
 ix={b.t:i for i,b in enumerate(bars)};failure=None
 if first:
  i=ix[first['time']];s=1 if first['side']=='BUY' else -1;sl=_pb_seq.stop(bars,i,s)
  h=next((b for b in bars[i+1:] if _pb_seq.hit(b,sl,s)),None)
  if h:failure=Failure(first['time'],h.t,first['side'])
 z,fe=failed_range_gate(bars,base,failure) if failure else ([dict(a,reentry_decision=a['entry_decision'],range_state='OFF',range_low=None,range_high=None,range_low_time='',range_high_time='',range_break_time='') for a in base],[])
 out,pe=_pb_seq.range_gate(bars,z,structural_release=True,lane_events=events)
 return out,fe,pe


@contextmanager
def _open_scanner(options):
    """Scope the experimental scanner to a single synchronous candidate pass.
    Existing CLI workers are separate processes; do not use concurrent threads.
    Restore the original engine even if a scan raises an exception.
    """
    if not (options.enable_open_price_pullback_1 or options.enable_open_price_pullback_2):
        yield
        return
    old_step=_pb_engine.Structure.step
    old_probes=_pb_seq.probes
    old_raw=_pb_seq.raw_audit
    old_own_raw=_pb_ownership.raw_audit
    try:
        _pb_engine.Structure.step=_open_structure_step
        _pb_seq.probes=lambda bars:_open_probes(bars,options)
        _pb_seq.raw_audit=_open_raw_audit
        _pb_ownership.raw_audit=_open_raw_audit
        yield
    finally:
        _pb_engine.Structure.step=old_step
        _pb_seq.probes=old_probes
        _pb_seq.raw_audit=old_raw
        _pb_ownership.raw_audit=old_own_raw


def core_candidates(day,g,options=DEFAULT_OPTIONS):
    d,rows,_,_=le.eng.candidates(day,g,enable_mss_delay=options.enable_mss_delay)
    if options.enable_open_price_pullback_1 or options.enable_open_price_pullback_2:
        raw=le.eng.se.checkpoint.frame(le.eng.se.session(g),day)
        lookup={(x['time'],'CE' if x['side']=='BUY' else 'PE'):x for x in raw.to_dict('records')}
        for r in rows:
            x=lookup.get((r['signal_time'],r['side']),{})
            if pd.notna(x.get('pb_open')) and r['setup']=='CORE':
                r.update(pb_open=int(x['pb_open']),pb_anchor=x['anchor'],
                         pb_breakout=x['breakout'],pb_length=int(x['pb_length']))
    # Use the original scanner's structural pullback number, not fill count.
    # Apply before the existing downstream qualification filters.
    if options.max_core_pullbacks>0:
        for r in rows:
            if r['setup']=='CORE' and r['pullback']>options.max_core_pullbacks:
                r['qualified']=False;r['pb_cap_block']=True
    accepted=[]
    for r in le.prepare(d,rows):
        f=le.next_features(r,d) if r['qualified'] else {}
        veto=any((sc=='ALL' or sc==r['setup']) and le.matches(f,sp) for sc,sp in le.NEXT_SPECS)
        accepted.append(dict(r,qualified=r['qualified'] and not veto))
    return d,accepted

def reject(r,why,remove=False):
    r['research_rejection']=why
    r['qualified']=False
    return not remove

def merge_open_price_candidates(data, original_rows, experimental_rows):
    """R12_3: preserve original CORE stream; admit only new qualified shallow
    C4 confirmations with a five-bar close break. Original signals have priority.
    """
    o,h,l,c,t,ix=data
    seen={(r['signal_time'],r['side']) for r in original_rows if r['qualified']}
    extra=[]
    for r in experimental_rows:
        key=(r['signal_time'],r['side'])
        if not (r['qualified'] and r.get('pb_open')) or key in seen:continue
        i=ix[r['signal_time']];a=ix[r['pb_anchor']];j=a+1
        s=1 if r['side']=='CE' else -1
        H=h if s==1 else -l;L=l if s==1 else -h;C=s*c
        if not L[j]>L[a]+E:continue
        if not C[i]>max(H[max(0,i-5):i])+E:continue
        if r['pb_length']!=4:continue
        row=dict(r,setup=OPEN_PRICE_SETUPS[int(r['pb_open'])],setup_family='CORE',
                 open_price_reference=r['pb_anchor'],open_price_breakout=r['pb_breakout'],
                 open_price_candle_count=r['pb_length'])
        for k in ('pb_open','pb_anchor','pb_breakout','pb_length'):row.pop(k,None)
        extra.append(row);seen.add(key)
    return sorted(original_rows+extra,key=lambda r:(r['entry_time'],PRI.get(setup_family(r),0),r['side']))


def apply_reversal_near_sl(data,rows,options):
    """R12_3: only qualified reversal pullbacks with original risk <=12.
    Widen to the known reference-to-confirmation extreme by at most 3 points.
    """
    if not options.enable_reversal_near_sl:return rows
    o,h,l,c,t,ix=data;out=[]
    for r in rows:
        if r['qualified'] and r['setup']=='REVERSAL_PULLBACK_RELEASE':
            i=ix[r['signal_time']];j=ix.get(r['reference']);s=1 if r['side']=='CE' else -1
            if j is not None and j<=i:
                target=min(l[j:i+1]) if s==1 else max(h[j:i+1])
                old=s*(r['entry']-r['sl']);risk=s*(r['entry']-target)
                if (0<old<risk<=30+E and old<=REVERSAL_NEAR_SL_MAX_ORIGINAL_RISK+E
                        and risk-old<=REVERSAL_NEAR_SL_MAX_EXTRA+E):
                    r=dict(r,sl=target,risk_A=risk/r['A'],ssl_original_sl=r['sl'],
                           ssl_original_risk=old,ssl_extra_risk=risk-old,ssl_mode='reversal_near')
        out.append(r)
    return out


# F1/F2: exact four-year research predicates. CORE only; OPEN and SMC
# families retain their original qualification. All features are causal.
def _opposing_impulse_f1(r,d,body=.6,exempt=True):
 if not r['qualified'] or r['setup']!='CORE':return False
 o,h,l,c,t,ix=d;i=ix[r['signal_time']];ref=ix[r['reference']];s=1 if r['side']=='CE' else -1;H=h if s==1 else -l;L=l if s==1 else -h;C=s*c;O=s*o;A=max(.001,np.mean((h-l)[max(0,i-10):i]))
 for j in reversed(range(4,i,5)):
  if j>=ref or i-j>15:continue
  oo=O[j-4];cc=C[j];hh=max(H[j-4:j+1]);ll=min(L[j-4:j+1]);
  if cc>=oo or max(C[j+1:i+1])>=oo or C[i]<cc:continue
  return (oo-cc)/(hh-ll)>=body and (oo-C[i])/A<=.5 and (not exempt or not r.get('external',{}).get('ifvg_favour10',0))
 return False

def extreme_consolidation_f2(r,d):
 if not r['qualified'] or r['setup']!='CORE':return False
 o,h,l,c,t,ix=d;i=ix[r['signal_time']];s=1 if r['side']=='CE' else -1;H=h if s==1 else -l;L=l if s==1 else -h;C=s*c;A=max(.001,np.mean((h-l)[max(0,i-10):i]));b=[(max(H[j-4:j+1]),min(L[j-4:j+1])) for j in range(4,i+1,5)]
 if len(b)<6:return False
 bh,bl=np.array(b[-6:]).T;aa=np.mean(bh-bl);hi=max(bh);lo=min(bl);overlap=np.mean(np.maximum(0,np.minimum(bh[1:],bh[:-1])-np.maximum(bl[1:],bl[:-1]))/np.maximum(.001,np.minimum(bh[1:]-bl[1:],bh[:-1]-bl[:-1])))
 return (hi-lo)/aa<=1.5 and 0<=(hi-C[i])/A<=1 and overlap>=.7

def weak_pullback_f1(row,data):
    # F1eff is the validated variant, not the broader original F1.
    return _opposing_impulse_f1(row,data,.6,False) and row.get('lock_features',{}).get('efficiency10',np.inf)<=.5


def apply_f1_f2(data,rows,options=DEFAULT_OPTIONS):
    """Final candidate veto, after all original qualification and SL preparation."""
    if not (options.enable_f1 or options.enable_f2):return rows
    out=[]
    for row in rows:
        reasons=[]
        if options.enable_f1 and weak_pullback_f1(row,data):reasons.append('F1_WEAK_OPPOSING_5M_IMPULSE')
        if options.enable_f2 and extreme_consolidation_f2(row,data):reasons.append('F2_EXTREME_5M_CONSOLIDATION')
        out.append(dict(row,qualified=False,research_rejection='+'.join(reasons)) if reasons else row)
    return out


def post_bos_second_pullback_candidates(day,g,market,options):
    """Optional symmetric PB2 after a completed local close-BOS.

    Produce only candidates whose classical pullback has already been detected by
    the archived candle scanner. The scanner is relaxed for discovery only; all
    its other candidates are discarded. Requires separate earlier close-BOS,
    opposite reference sweep, confirmation close, and next-open risk <=25.
    This dedicated setup bypasses the original R6/R18/L2/overlap vetoes only;
    it does not mutate any of those rules for existing setups.
    """
    import textwrap
    orig=_pb_engine.Structure.step
    source=textwrap.dedent(inspect.getsource(orig))
    veto="if ev['overlapping_swings'] and not ev['local_bos'] and not (swing_pair and ev['local_touch']):"
    if veto not in source:raise RuntimeError('Archived scanner structure changed; cannot apply scoped PB2 probe')
    scope=_pb_engine.__dict__.copy()
    exec(source.replace(veto,'if False:'),scope)
    try:
        _pb_engine.Structure.step=scope['step']
        probe_data,rows,_,_=le.eng.candidates(day,g,enable_mss_delay=options.enable_mss_delay)
    finally:
        _pb_engine.Structure.step=orig
    o,h,l,c,t,ix=market
    output=[]
    for r in rows:
        if r['setup']!='CORE' or r['pullback']!=2:continue
        i=ix[r['signal_time']];j=ix[r['reference']]
        if not 8<=j<i or i-j>4 or t[i+1]>='15:00':continue
        sd=1 if r['side']=='CE' else -1
        O=sd*o;C=sd*c;H=h if sd==1 else -l;L=l if sd==1 else -h
        # Classical opposing reference breaks the latest directional candle low.
        prior=next((k for k in range(j-1,max(-1,j-5),-1) if C[k]>O[k]+E),None)
        if prior is None or not(C[j]<O[j]-E and L[j]<L[prior]-E):continue
        if not(C[i]>O[i]+E and C[i]>H[j]+E):continue
        # Confirmed close-BOS BEFORE pullback, not wick-only / future bars.
        breaks=[q for q in range(max(12,j-12),j) if C[q]>max(H[q-12:q])+E
                and C[q]-O[q]>=.6*max(E,H[q]-L[q])]
        if not breaks:continue
        q=breaks[-1]
        # Hold above the BOS candle's adverse extreme through confirmation.
        if min(L[q+1:i+1])<min(L[max(0,q-5):q+1])-E:continue
        risk=sd*(float(r['entry'])-float(r['sl']))
        if not 0<risk<=25+E:continue
        proposed=dict(r,qualified=True,setup='CORE',post_bos_pb2=True,
                      post_bos_break_time=t[q],post_bos_break_level=float(sd*max(H[q-12:q])),
                      post_bos_original_rejections=';'.join(x for x in
                       (r.get('rules',''),r.get('F_matches',''),r.get('J_matches','')) if x))
        output.append(proposed)
    return output


def _pb2_confirmation(d,side,i,j,q):
    o,h,l,c,t,ix=d
    s=1 if side=='CE' else -1
    O,H,L,C=(o,h,l,c) if s==1 else (-o,-l,-h,-c)
    first=next((k for k in range(1,q) if L[k]<L[0]-E or H[k]>H[0]+E),None)
    failed=first is not None and L[first]<L[0]-E and H[first]<=H[0]+E and C[q]>L[0]+E and min(C[q:i+1])>L[0]+E
    sweep=(i==j+1 and L[i]<L[j]-E and C[i]>H[j]+E)
    strong=C[i]-O[i]>=.6*(H[i]-L[i])
    return failed,sweep,strong


def _htf_pe_candidates(day,d,counts):
    o,h,l,c,t,ix=d
    n=len(t)
    # Intraday, completed 5m bars, bearish displacement breaks a 3-bar low.
    bars=[(o[j],max(h[j:j+5]),min(l[j:j+5]),c[j+4]) for j in range(0,n-4,5)]
    sh=[];sl=[]
    for j in range(2,n-2):
        if h[j]>max(h[j-2:j]) and h[j]>max(h[j+1:j+3]):sh.append(j)
        if l[j]<min(l[j-2:j]) and l[j]<min(l[j+1:j+3]):sl.append(j)
    used=set();found={}
    for k in range(3,len(bars)):
        op,hi,lo,cl=bars[k]
        if not (op-cl>=.6*(hi-lo) and cl<min(v[2] for v in bars[k-3:k])-E):continue
        ob=next((m for m in range(k-1,-1,-1) if bars[m][3]>bars[m][0]+E),None)
        if ob is None or ob in used:continue
        used.add(ob)
        low,high=bars[ob][2],bars[ob][1]
        if max(v[3] for v in bars[ob+1:k+1])>high:continue
        counts['OB']+=1
        start=5*k+5
        touched=False
        for a in range(start,n-1):
            if t[a]>='14:59' or h[a]>high+E:break
            if h[a]<low-E:continue
            if not touched:counts['mitigated']+=1;touched=True
            # The sweep wick is inside the OB. Pivot known before sweep.
            u=next((m for m in reversed(sh) if m+2<a),None)
            if u is None or not (h[a]>h[u]+E and c[a]<h[u]-E and max(h[u+1:a])<=h[u]+E):continue
            v=next((m for m in reversed(sl) if u<m and m+2<a),None)
            if v is None or min(c[v+1:a+1])<l[v]-E:continue
            counts['type_a']+=1
            # First MSS close after rejection. Cancel on a new sweep high.
            mss=None;gaps=[]
            for m in range(a+1,n-1):
                if h[m]>h[a]+E:break
                if m>=a+2 and h[m]<l[m-2]-E and c[m-1]<o[m-1]:gaps.append((m,h[m],l[m-2]))
                if c[m]<l[v]-E:
                    mss=m;break
            if mss is None:continue
            counts['MSS']+=1
            # Allow the break candle to be the middle bar of the FVG.
            m=mss+1
            if m>=a+2 and h[m]<l[m-2]-E and c[m-1]<o[m-1]:gaps.append((m,h[m],l[m-2]))
            if not gaps:continue
            counts['FVG']+=1
            ref=None;hit=False;gapid=None
            for j in range(mss+1,n-1):
                if t[j+1]>='15:00' or h[j]>h[a]+E:break
                live=[z for z in gaps if z[0]<j and max(c[z[0]+1:j+1])<=z[2]+E]
                if not live:continue
                touch=next((z for z in reversed(live) if h[j]>=z[1] and l[j]<=z[2]),None)
                if touch or h[j]>=low:hit=True;gapid=touch or live[-1]
                if not hit:continue
                if c[j]>o[j]+E and c[j-1]<o[j-1]-E and h[j]>h[j-1]+E:
                    ref=j;break
            if ref is None:continue
            # Require the actual pullback reference to trade in a live FVG.
            if h[u]<low or not touch:continue
            counts['pullback']+=1
            for i in range(ref+1,n-1):
                if t[i+1]>='15:00' or h[i]>h[a]+E or c[i]>gapid[2]+E:break
                if h[i]>h[ref]+E:break
                if c[i]>=l[ref]-E:continue
                if c[i]>=gapid[1]:break
                if c[i]>=o[i] or o[i+1]>=h[ref] or o[i+1]<=0:break
                av=max(E,float(np.mean(h[i-10:i]-l[i-10:i])))
                row=dict(date=day,setup='HTF_OB_SWEEP_PULLBACK',setup_family='CORE',side='PE',pullback=1,reference=t[ref],signal_time=t[i],entry_time=t[i+1],entry=o[i+1],sl=h[ref],A=av,risk_A=(h[ref]-o[i+1])/av,body_A=(o[i]-c[i])/av,bodypct=(o[i]-c[i])/max(E,h[i]-l[i]),qualified=True,obstart=t[5*ob],obknown=t[start-1],oblow=low,obhigh=high,pivot=t[u],pivotlow=t[v],type_a=t[a],mss=t[mss],fvg=t[gapid[0]],gaplow=gapid[1],gaphigh=gapid[2])
                found.setdefault(i,row)
                break
            if any(x['type_a']==t[a] for x in found.values()):break
    counts['distinct_type_b']+=len(found)
    return [found[i] for i in sorted(found)]

def _selective_pb2_ok(d,r):
    if r.get('post_bos_original_rejections')!='R18':return False
    ix=d[-1]
    return all(_pb2_confirmation(d,r['side'],ix[r['signal_time']],ix[r['reference']],ix[r['post_bos_break_time']]))

def _merge_strong(day,d,rows,options):
    from collections import Counter
    if options.selective_pb2:
        rows=[r for r in rows if not r.get('post_bos_pb2') or _selective_pb2_ok(d,r)]
        rows.sort(key=lambda r:(r['entry_time'],bool(r.get('post_bos_pb2'))))
    if options.htf_pe_direct:
        # Type A never opens a position. Require immediate Type B rejection.
        ix=d[-1]
        strong=[r for r in _htf_pe_candidates(day,d,Counter())
                if ix[r['signal_time']]==ix[r['reference']]+1
                and ix[r['reference']]-ix[r['mss']]<=15
                and r['bodypct']>=.6]
        rows=sorted(rows+strong,key=lambda r:r['entry_time'])
    return rows

def prepare_candidates(day,g,previous=None,profile=PROFILE,options=DEFAULT_OPTIONS):
    # Separate passes: rejected OPEN candidates cannot change original CORE.
    original_options=replace(options,enable_open_price_pullback_1=False,
                             enable_open_price_pullback_2=False)
    d,rows=_prepare_candidates(day,g,previous,profile,original_options)
    if options.enable_open_price_pullback_1 or options.enable_open_price_pullback_2:
        with _open_scanner(options):
            _,experimental_rows=_prepare_candidates(day,g,previous,profile,options)
        rows=merge_open_price_candidates(d,rows,experimental_rows)
    if options.enable_second_pullback_bos or options.selective_pb2:
        existing={(r['signal_time'],r['side']) for r in rows if r['qualified']}
        extras=post_bos_second_pullback_candidates(day,g,d,options)
        # A post-BOS PB2 is its own experimental eligibility path. Existing
        # CORE/SMC candidates are never requalified or rewritten.
        extras=[r for r in extras if (r['signal_time'],r['side']) not in existing]
        rows=sorted(rows+extras,key=lambda r:(r['entry_time'],PRI.get(r['setup'],0),r['side']))
    rows=_merge_strong(day,d,rows,options)
    rows=apply_reversal_near_sl(d,rows,options)
    return d,apply_f1_f2(d,rows,options)


def _prepare_candidates(day,g,previous=None,profile=PROFILE,options=DEFAULT_OPTIONS):
    # previous=(PDH,PDL,PDC); None if continuity unavailable.
    p=previous[:2] if previous else None
    d,rows=core_candidates(day,g,options)
    if profile=='CORE': return d,rows
    if profile!=PROFILE: raise ValueError('Unknown profile; use SMC56 or CORE.')
    for r in rows:
        if r['qualified']:r['lock_features']=le.feat(r,d)
    for s in (1,-1):
        rr=[r for r in rows if r['qualified'] and (r['side']=='CE')==(s==1)]
        if rr:
            f=dayfeatures(d,p,s,{d[-1][r['signal_time']] for r in rr})
            for r in rr:r['external']=f[d[-1][r['signal_time']]]
    htf(d,rows)
    for r in rows:
        if r['qualified'] and (any(matches(r,q) for q in C['entry_rules']) or any(hit(r,q) for q in C['htf_rules'])):reject(r,'SMC1-5')
    features(d,rows,p)
    for r in rows:
        if r['qualified'] and any(match(r,q) for q in Q7):reject(r,'SMC7')
    # Fresh IFVG detection, using the original fresh branch of replay_smc.worker.
    for r in candidate_rows(day,d):
        if r['body_A']<1.2:continue
        r['qualified']=True;r['lock_features']=le.feat(r,d)
        if (r['signal_time'],r['side']) in {(x['signal_time'],x['side']) for x in rows}:continue
        i=d[-1][r['signal_time']];r['external']=dayfeatures(d,p,1 if r['side']=='CE' else -1,{i})[i];htf(d,[r])
        if le.consolidation_veto(r,d) or le.matched_rules(r,d) or any(le.blocked(r,d,q) for q in le.RULES):continue
        if any((sc=='ALL' or sc==r['setup']) and le.matches(r['lock_features'],sp) for sc,sp in le.SPECS):continue
        f=le.next_features(r,d)
        if any((sc=='ALL' or sc==r['setup']) and le.matches(f,sp) for sc,sp in le.NEXT_SPECS):continue
        if any(matches(r,q) for q in C['entry_rules']) or any(hit(r,q) for q in C['htf_rules']):continue
        r['ctx']=context(r,d,p)
        if not any(match(r,q) for q in Q7) and r['ctx']['retest15']:rows.append(r)
    for r in rows:
        if r['qualified']:
            f=structural(r,d,p)
            if any((sc=='ALL' or sc==r['setup']) and le.matches(f,q) for sc,q in Q9):reject(r,'SMC9-11')
    # Fresh SMC12-14 candidates, strict guards. The final research stream did not retain the intermediate 0:1:1 limits.
    raw=detect(day,d); au=[]
    if raw: _,au=guard(d,raw,p)
    patterns={};image_patterns={}
    for r in au:
        f=new_setup_features(r,d); im=image_features(r,d)
        patterns.setdefault((r['signal_time'],r['side']),{})[r['setup']]=f
        image_patterns.setdefault((r['signal_time'],r['side']),{})[r['setup']]=im
        if r['guard_reasons']:continue
        if any(r['setup']==sc and finite_match(f,q) for _,sc,q in RULES):continue
        if any(r['setup']==sc and finite_match(im,q) for _,sc,q in IMAGE_RULES):continue
        rows.append(r)
    if options.enable_early_ifvg:
        early=early_ifvg_candidates(day,d)
        if early:
            accepted,_=guard(d,early,p)
            seen={(r['signal_time'],r['side']) for r in rows if r['qualified']}
            rows.extend(r for r in accepted if (r['signal_time'],r['side']) not in seen)
    rows.sort(key=lambda r:(r['entry_time'],PRI.get(r['setup'],0),r['side']))
    # Extended rules use same-side matching pattern features calculated from raw OHLC.
    result=[]
    for r in rows:
        if not r['qualified']:result.append(r);continue
        f=dict(r.get('lock_features') or le.feat(r,d));f['daypos']=r['daypos'];f['pullback_age']=d[-1][r['signal_time']]-d[-1][r['reference']]
        pat=patterns.get((r['signal_time'],r['side']),{})
        if any((name,r['setup']) in map(tuple,EXTENDED) and r['setup']!=sc and ((all(k in GENERIC for k,_,_ in q) and finite_match(f,q)) or (sc in pat and finite_match(pat[sc],q))) for name,sc,q in RULES):continue
        impat=image_patterns.get((r['signal_time'],r['side']),{})
        if any((name,r['setup']) in map(tuple,EXTENDED) and r['setup']!=sc and sc in impat and finite_match(impat[sc],q) for name,sc,q in IMAGE_RULES):continue
        # Selected later predicates, with original match semantics (inf may be meaningful).
        blocked=False
        for rnd,fn in ((2,basefeat),(4,round4_feat),(5,round5_feat),(6,round6_feat),(7,round7_feat),(8,round8_feat),(9,round9_feat),(10,lambda r,d:round10_feat(r,d,previous))):
            f=fn(r,d)
            if any((sc=='ALL' or r['setup']==sc) and all(f[k]>=v if op=='>=' else f[k]<=v for k,op,v in q) for name,sc,q in ROUND_RULES[rnd]):blocked=True;break
        if not blocked:result.append(r)
    return d,apply_structural_sl(day,g,d,result,options)

def run_session(day,g,previous=None,profile=PROFILE,prefix=False,options=DEFAULT_OPTIONS):
    if profile == "CORE": options=CORE_OPTIONS
    # The R18 predicate lives in the packaged integrated engine. Scope the
    # experiment to this session and always restore the original rules.
    saved_r18 = le.eng.R.pop('18', None) if options.disable_r18 else None
    try:
        d,rows=prepare_candidates(day,g,previous,profile,options)
        cls=Base if profile=='CORE' else make_cls(C['exit'],previous[:2] if previous else None)
        return replay(d,rows,le.CFG[2],cls,prefix,options,previous=previous,day=day)
    finally:
        if saved_r18 is not None:
            le.eng.R['18'] = saved_r18

# ---- Public backtest CLI and shared market-data loader ----
EXPECTED=pd.date_range('2000-01-01 09:15',periods=375,freq='min').strftime('%H:%M').tolist()
OHLC=['open','high','low','close']
RESULT_COLUMNS=['date','setup','side','pullback','reference','signal_time','entry_time','entry','sl','risk','risk_A','exit_time','exit_price','reason','net','mfe','mae']

def read_data(paths,raw=None):
    if raw is None:raw=pd.concat([pd.read_csv(p,usecols=['datetime',*OHLC],float_precision='round_trip') for p in paths],ignore_index=True)
    else:raw=raw.copy();raw[OHLC]=raw[OHLC].apply(pd.to_numeric,errors='raise')
    ts=pd.to_datetime(raw.datetime,format='ISO8601',errors='raise')
    if ts.dt.tz is not None:ts=ts.dt.tz_convert('Asia/Kolkata').dt.tz_localize(None)
    if not ts.eq(ts.dt.floor('min')).all():raise ValueError('Timestamp must be start-labelled whole minutes')
    raw['datetime']=ts
    raw['date']=ts.dt.strftime('%Y-%m-%d');raw['t']=ts.dt.strftime('%H:%M')
    return raw[raw.t.between('09:15','15:29')].sort_values('datetime')

def sessions(paths,year=None,month=None,date=None,use_packaged_coverage=False,raw=None):
    raw=read_data(paths,raw); tasks=[];excluded=[];prev=None;bad=set()
    if use_packaged_coverage:
        c=pd.read_csv(ROOT/'doc/data_coverage.csv');bad=set(c.loc[~c.included,'date'])
    for day,g in raw.groupby('date',sort=True):
        valid=(g.t.tolist()==EXPECTED and np.isfinite(g[OHLC].to_numpy(float)).all() and (g[OHLC]>0).all().all() and (g.high>=g[['open','low','close']].max(axis=1)).all() and (g.low<=g[['open','high','close']].min(axis=1)).all())
        if not valid:bad.add(day);excluded.append((day,len(g)));prev=None;continue
        p=None
        if prev and (pd.Timestamp(day)-pd.Timestamp(prev[0])).days<=4 and not any(prev[0]<x<day for x in bad):p=prev[1:]
        prev=(day,float(g.high.max()),float(g.low.min()),float(g.close.iloc[-1]))
        if (date and day!=date) or (year and int(day[:4])!=year) or (month and int(day[5:7])!=month):continue
        tasks.append((day,g[['datetime',*OHLC]],p))
    return tasks,excluded

def execute_task(task):
    day,g,p,profile,*extra=task
    tr,audit=run_session(day,g,p,profile,options=extra[0] if extra else DEFAULT_OPTIONS)
    for r in tr+audit:
        for key in ('lock_features','external','htf','continuation','ctx'):r.pop(key,None)
    return day,tr,audit

# Each comparison changes only one feature (or one explicitly named group).
# These are separate full-session replays, not hypothetical per-signal fills.
RULE_COMPARISONS = (
    ('Selective second pullback after BOS', 'OFF'),
    ('5m OB + sweep + MSS Type B PE', 'OFF'),
    ('Lock +50 gross after +100 MFE', 'OFF'),
    ('Daily booked net profit reaches +100', 'OFF'),
    ('14:30 entry cutoff', 'OFF'),
    ('F1-F7 entry-quality filters', 'OFF'),
    ('F3-F7 final order filters', 'OFF'),
    ('S1-S6 + widened F3/F4', 'OFF'),
    ('E1-E3 selective locks', 'OFF'),
    ('E4-E6 protected exits', 'OFF'),
    ('E7 structural 50% lock', 'OFF'),
    ('S7 stagnant pullback', 'OFF'),
    ('S8 opposing OB extreme', 'OFF'),
    ('E8 stalled trade opposite BOS', 'OFF'),
    ('S9 high-vol 15m conflict', 'OFF'),
    ('S10 continuation range trap', 'OFF'),
    ('Type 1 failed pullback', 'OFF'),
    ('Type 2 internal BOS', 'OFF'),
)

def rule_comparison_replays(d, raw_rows, previous, options=DEFAULT_OPTIONS, day=None):
    # Candidate detection is shared; every replay has independent position
    # state. F1/F2 are the final candidate vetoes and can be reapplied.
    import copy
    rows=apply_f1_f2(d,raw_rows,options)
    def play(candidates,opts):
        cls=make_cls(C['exit'],previous[:2] if previous else None)
        return replay(d,copy.deepcopy(candidates),le.CFG[2],cls,
                      options=opts,previous=previous,day=day)
    real,audit=play(rows,options)
    variants=[
        ([r for r in rows if not r.get('post_bos_pb2')],replace(options,selective_pb2=False)),
        ([r for r in rows if r['setup']!='HTF_OB_SWEEP_PULLBACK'],replace(options,htf_pe_direct=False)),
        (rows,replace(options,exit_rule='original')),
        (rows,replace(options,daily_lock_100=False)),
        (rows,replace(options,cutoff_1430=False)),
        (raw_rows,replace(options,enable_f1=False,enable_f2=False,enable_f3_f7=False)),
        (rows,replace(options,enable_f3_f7=False)),
        (rows,replace(options,enable_structure_filters=False)),
        (rows,replace(options,enable_profit_e1_e3=False)),
        (rows,replace(options,enable_profit_e4_e6=False,enable_profit_e7=False)),
        (rows,replace(options,enable_profit_e7=False)),
        (rows,replace(options,enable_s7=False)),
        (rows,replace(options,enable_s8=False)),
        (rows,replace(options,enable_e8=False)),
        (rows,replace(options,enable_s9=False)),
        (rows,replace(options,enable_s10=False)),
        (rows,replace(options,enable_failed_pullback_continuation=False)),
        (rows,replace(options,enable_internal_bos_continuation=False)),
    ]
    def counts(trades):
        import math
        return (sum(r['net']>0 for r in trades),
                sum(r['net']<0 for r in trades),
                sum(r['net']==0 for r in trades),
                math.fsum(float(r['net']) for r in trades))
    def key(r):return (r['entry_time'],r['side'],r['setup'])
    active={key(r):r for r in real}
    assert len(active)==len(real)
    results=[]
    for candidates,opts in variants:
        alternate,_=play(candidates,opts)
        alt={key(r):r for r in alternate}
        assert len(alt)==len(alternate)
        # Alternative-only fills exclude matching entries with changed exits.
        # Win/loss flips and exit PnL changes appear in the total comparison.
        alt_only=[r for k,r in alt.items() if k not in active]
        actual_only=[r for k,r in active.items() if k not in alt]
        both=active.keys() & alt.keys()
        results.append((counts(real),counts(alternate),counts(alt_only),counts(actual_only),
                        sum(active[k]['net']>0 and alt[k]['net']<0 for k in both),
                        sum(active[k]['net']<0 and alt[k]['net']>0 for k in both)))
    return real,audit,results

def execute_report_task(task):
    day,g,p,profile,options=task
    # Prepare before F1/F2 so the alternative can restore candidates actually
    # rejected by those filters; simply toggling flags at replay is inadequate.
    d,raw_rows=prepare_candidates(day,g,p,profile,
                                  replace(options,enable_f1=False,enable_f2=False))
    tr,audit,comparison=rule_comparison_replays(d,raw_rows,p,options,day=day)
    for r in tr+audit:
        for key in ('lock_features','external','htf','continuation','ctx'):r.pop(key,None)
    return day,tr,audit,comparison

def print_rule_comparisons(comparisons,dates,virtual_by_period,period_size):
    import math
    from datetime import date
    kind={10:'DAILY',7:'MONTHLY',4:'YEARLY'}[period_size]
    periods=sorted({day[:period_size] for day in dates})
    names=('Selective second pullback','HTF OB + MSS','Lock50',
           'Daily +100 lock','14:30 cutoff','F1-F7 filters','F3-F7 order filters',
           'S1-S6 + widened F3/F4','E1-E3 selective locks','E4-E6 protected exits','E7 structural 50% lock',
           'S7 stagnant pullback','S8 opposing OB extreme','E8 stalled trade BOS','S9 high-vol 15m conflict','S10 continuation range trap','Type 1 failed pullback','Type 2 internal BOS')
    for period in periods+(['TOTAL'] if len(periods)>1 else []):
        selected=[r for day,r in comparisons if period=='TOTAL' or day[:period_size]==period]
        label=date.fromisoformat(period+'-01').strftime('%B %Y') if period_size==7 and period!='TOTAL' else period
        print(f"\n{kind} RULE IMPACT - {label}")
        print(f"{'Rule':27s} | {'Wins blocked':>12s} | {'Losses blocked':>14s} | {'Wins added':>10s} | {'PnL impact':>10s}")
        print('-'*85)
        for i,name in enumerate(names):
            rec=[v[i] for v in selected]
            wins_blocked=sum(a[2][0] for a in rec)
            losses_blocked=sum(a[2][1] for a in rec)
            wins_added=sum(a[3][0] for a in rec)
            impact=math.fsum(a[0][3]-a[1][3] for a in rec)
            print(f"{name:27s} | {wins_blocked:12d} | {losses_blocked:14d} | {wins_added:10d} | {impact:+10.2f}")
        counts=[sum(c[rule] for y,c in virtual_by_period.items() if period=='TOTAL' or y==period) for rule in ENTRY_FILTERS]
        if sum(counts):
            print('Virtual orders by first match: '+', '.join(f'{rule}={n}' for rule,n in zip(ENTRY_FILTERS,counts)) + f' | Total={sum(counts)}')
    print('PnL impact = enabled minus disabled. Counts are distinct fills; each rule is compared separately.')


def summary(d,dates):
    if not d.empty:
        entry_hour=pd.to_datetime(d.entry_time,format='%H:%M').dt.strftime('%H:00')
        report_data=d.assign(_entry_hour=entry_hour)
    else:
        report_data=d.assign(_entry_hour=pd.Series(dtype='object'))
    def group(n):
        periods=sorted({day[:n] for day in dates})
        q=report_data.assign(period=d.date.str[:n]).groupby('period').agg(
            entries=('net','size'),wins=('net',lambda x:int((x>0).sum())),
            losses=('net',lambda x:int((x<0).sum())),net=('net','sum'),
            mfe=('mfe','sum'),mae=('mae','sum'),avg_mae=('mae','mean'))
        q=q.reindex(periods,fill_value=0)
        q['avg_mae']=q['avg_mae'].fillna(0)
        return q
    return group(4),group(7),group(10)

MFE_THRESHOLDS=(20,30,40,50,60,80,100,130,150,180,200,250,300)
GREEN='\033[32m'; RED='\033[31m'; YELLOW='\033[33m'; RESET='\033[0m'

def _color_sign(value):
    value=float(value)
    color=GREEN if value>0 else RED if value<0 else ''
    return f'{color}{value:.2f}{RESET if color else ""}'

def _colored_table(frame):
    # Apply ANSI color after pandas has aligned the plain text table.
    plain=frame.to_string(float_format=lambda x:f'{x:.2f}')
    import re
    return re.sub(r'(?<![\w.])(-?\d+\.\d{2})(?!\w)',
                  lambda match:_color_sign(match.group(1)),plain)

def _hour_counts(d,mask=None):
    data=d if mask is None else d.loc[mask]
    hours=data['_entry_hour'] if '_entry_hour' in data.columns else pd.to_datetime(data.entry_time,format='%H:%M').dt.strftime('%H:00')
    counts=hours.value_counts()
    return ', '.join(f'{h}={int(counts.get(h,0))}' for h in (f'{hour:02d}:00' for hour in range(9,16)))

def _print_trade_table(d, columns):
    """Print one compact, aligned line per trade without terminal wrapping."""
    labels={
        'date':'Date','setup':'Setup','side':'Side','pullback':'PB','reference':'Ref',
        'signal_time':'Signal','entry_time':'EntryTime','entry':'Entry','sl':'SL',
        'risk_pts':'RiskPts','exit_time':'Exit','exit_price':'ExitPx',
        'reason':'Reason','net':'PnL','mfe':'MFE','mae':'MAE',
        'qualified':'Qual','decision':'Decision','shadow_exit':'ShExit',
        'shadow_px':'ShPx','shadow_reason':'ShReason','shadow_pnl':'ShPnL',
        'shadow_mfe':'ShMFE','shadow_mae':'ShMAE',
    }
    widths={
        'date':10,'setup':14,'side':4,'pullback':2,'reference':5,
        'signal_time':6,'entry_time':8,'entry':9,'sl':9,'risk_pts':7,
        'exit_time':5,'exit_price':9,'reason':20,'net':8,'mfe':7,'mae':7,
        'qualified':4,'decision':12,'shadow_exit':5,'shadow_px':9,
        'shadow_reason':16,'shadow_pnl':8,'shadow_mfe':7,'shadow_mae':7,
    }
    def value(v, width, numeric=False):
        if pd.isna(v):
            s=''
        elif isinstance(v,(float,np.floating)):
            s=f'{v:.2f}'
        else:
            s=str(v)
        if len(s)>width:
            s=s[:max(0,width-1)]+'~'
        return s.rjust(width) if numeric else s.ljust(width)
    numeric={'entry','sl','risk_pts','exit_price','net','mfe','mae',
             'shadow_px','shadow_pnl','shadow_mfe','shadow_mae'}
    setup_names={'REVERSAL_PULLBACK_RELEASE':'REV_PB_RELEASE',
                 'STRUCTURE_REVERSAL':'STRUCT_REV',
                 'open_price_pullback_1':'OPEN_PB_1',
                 'open_price_pullback_2':'OPEN_PB_2',
                 'HTF_OB_SWEEP_PULLBACK':'HTF_OB_TYPE_B'}
    widths_for={c:widths.get(c,max(6,len(labels.get(c,c)))) for c in columns}
    header=' '.join(labels.get(c,c)[:widths_for[c]].ljust(widths_for[c]) for c in columns)
    print(header)
    print(' '.join('-'*widths_for[c] for c in columns))
    for row in d[columns].itertuples(index=False,name=None):
        parts=[]
        for c,v in zip(columns,row):
            if c=='setup':v=setup_names.get(v,v)
            cell=value(v,widths_for[c],c in numeric)
            if v is None or pd.isna(v):
                parts.append(cell)
                continue
            if c in ('net','shadow_pnl'):
                color=GREEN if float(v)>0 else RED if float(v)<0 else YELLOW
                cell=f'{color}{cell}{RESET}'
            elif c in ('mfe','shadow_mfe'):cell=f'{GREEN}{cell}{RESET}'
            elif c in ('mae','shadow_mae'):cell=f'{RED if float(v)>0 else YELLOW}{cell}{RESET}'
            elif c=='qualified':
                color=GREEN if str(v)=='YES' else RED
                cell=f'{color}{cell}{RESET}'
            elif c=='decision':
                color=GREEN if str(v) in ('ENTER','SWITCH') else RED
                cell=f'{color}{cell}{RESET}'
            parts.append(cell)
        print(' '.join(parts))

def print_excursion_report(d,dates):
    if d.empty:
        return
    print('\nENTRIES BY ENTRY HOUR (CUMULATIVE)')
    hourly=d.assign(_entry_hour=pd.to_datetime(d.entry_time,format='%H:%M').dt.strftime('%H:00'))
    print(hourly.groupby('_entry_hour').size().reindex([f'{h:02d}:00' for h in range(9,16)],fill_value=0).rename('entries').to_string())
    mfe_column='mfe_before_original_sl' if 'mfe_before_original_sl' in d.columns else 'mfe'
    print('\nMFE BEFORE ORIGINAL SL / ICT ACTUAL EXIT (CUMULATIVE THRESHOLD COUNTS)')
    print(pd.DataFrame({'MFE points':[f'{n}+' for n in MFE_THRESHOLDS],
                        'trades reaching':[int((d[mfe_column]>=n).sum()) for n in MFE_THRESHOLDS]}).to_string(index=False))

def print_report(d,dates,entries=False,tasks=None):
    y,m,day=summary(d,dates)
    if len(dates)<=31:print('\nDAILY\n'+_colored_table(day))
    print('\nMONTHLY\n'+_colored_table(m))
    print('\nYEARLY\n'+_colored_table(y))
    if not d.empty:
        setup=d.groupby('setup').net.agg(entries='size',wins=lambda x:int((x>0).sum()),losses=lambda x:int((x<0).sum()),net='sum')
        print('\nSETUP\n'+_colored_table(setup))
        if entries:
            trade_view=d.assign(risk_pts=(d.entry-d.sl).abs())
            if 'post_bos_pb2' in trade_view:
                trade_view.loc[trade_view.post_bos_pb2.eq(True),'setup']='CORE_PB2_BOS'
            columns=['date','setup','side','pullback','reference','signal_time','entry_time',
                     'entry','sl','risk_pts','exit_time','exit_price','reason','net','mfe','mae']
            print('\nACTUAL EXECUTED TRADES (ONLY FILLED ENTRIES)')
            _print_trade_table(trade_view,columns)
        if 'ssl_mode' in d.columns:print('Structural SL fills:',int(d.ssl_mode.notna().sum()),flush=True)
        if 'ssl6_switch' in d.columns:print('SSL6 overrides:',int(d.ssl6_switch.eq(True).sum()),flush=True)
    if len(dates)>1:
        print_excursion_report(d,dates)
    print(f'\nTOTAL {len(d)} W={int((d.net>0).sum())} L={int((d.net<0).sum())} FLAT={int((d.net==0).sum())} NET={_color_sign(d.net.sum())} MFE={_color_sign(d.mfe.sum())} MAE={_color_sign(d.mae.sum())} AVG_MAE={_color_sign(d.mae.mean() if not d.empty else 0)} INDEX POINTS',flush=True)
    print('Terminal report only; the fitted model may be saved locally (no cached trade results).',flush=True)

def _candidate_standalone_replay(row, market, previous, profile, options):
    """Research-only shadow trade: assume this one candidate was filled.

    This deliberately ignores entry filters, active-position exclusivity and
    daily entry locks. It reuses the existing position management and SL/exit
    implementation. It must NEVER be included in actual strategy PnL.
    """
    o,h,l,c,t,ix=market
    try:
        k=ix[row['entry_time']]
        copied=dict(row,qualified=True)
        cls=Base if profile=='CORE' else make_cls(C['exit'],previous[:2] if previous else None)
        if options.enable_profit_e1_e3 or options.enable_profit_e4_e6:
            _,ctx=_research_candidate_context(market,[copied],previous,options)
            cls=_research_position_class(cls,market,ctx,options)
        active=cls(copied if copied.get('continuation_type') else entry_stop_row(copied,market,options),k,le.CFG[2])
        for i in range(k,len(t)):
            if i>k:
                if options.exit_rule=='book100' and active.s*(o[i]-active.entry)>=100-E:
                    active.peak=max(active.peak,active.s*(o[i]-active.entry))
                    return active.finish(t[i],float(o[i]),'BOOK_GAP')
                if hasattr(active,'comparison_stop') and (active.comparison_due or active.s*(o[i]-active.comparison_stop)<=E):
                    return active.finish(t[i],float(o[i]),'TRAIL_GAP')
                if active.pending:
                    return active.finish(t[i],float(o[i]),active.pending)
                if t[i]>='15:10':
                    return active.finish(t[i],float(o[i]),'EOD')
                if active.s*(o[i]-active.stop)<=E:
                    return active.finish(t[i],float(o[i]),active.sr)
            adv=l[i] if active.s==1 else h[i]
            if (hasattr(active,'comparison_stop') and active.s*(adv-active.comparison_stop)<=E
                and active.s*(active.comparison_stop-active.stop)>E):
                return active.finish(t[i],float(active.comparison_stop),'TRAIL')
            if active.s*(adv-active.stop)<=E:
                px=min(active.stop,o[i]) if active.s==1 else max(active.stop,o[i])
                return active.finish(t[i],float(px),active.sr)
            fav=h[i] if active.s==1 else l[i]
            if options.exit_rule=='book100' and active.s*(fav-active.entry)>=100-E:
                active.peak=100.
                return active.finish(t[i],active.entry+active.s*100,'BOOK')
            active.close_bar(o,h,l,c,i)
            _update_profit_stop(active,c[i],replace(options,fixed_entries=False))
    except (KeyError,ValueError,TypeError,IndexError,AttributeError,ZeroDivisionError) as exc:
        return {'shadow_error':f'{type(exc).__name__}: {exc}'}
    return {'shadow_error':'No closed position found'}


def print_candidate_diagnostics(audit,dates,options,tasks=None,profile=PROFILE,shadow=False):
    """Two independent sections: executed trades stay in TRADES; candidates are research only."""
    from collections import Counter,defaultdict
    grouped=defaultdict(list)
    for r in audit:
        grouped[r['date']].append(r)
    task_lookup={day:(g,previous) for day,g,previous in (tasks or [])}
    print('\nALL DETECTED CANDIDATES (NOT ACTUAL TRADES)')
    print(f'CORE pullback cap: {"OFF" if options.max_core_pullbacks == 0 else options.max_core_pullbacks}')
    print('Every row is a generated setup candidate, including rejected signals.')
    print('Qualified means setup filters passed; ENTER/SWITCH means an actual trade occurred.')
    print('Virtual final-order filters mark skipped orders; S10 blocks continuation eligibility. The first matching rule is shown.')
    if options.fixed_entries or options.enable_profit_e4_e6:
        print('Protected exits use the reference position schedule even after an earlier profit exit.')
    print('The actual executed trades, with actual PnL/MFE/MAE, are printed separately above.')
    for day in dates:
        rows=grouped.get(day,[])
        if not rows:
            continue
        market=None;previous=None
        if shadow and day in task_lookup:
            g,previous=task_lookup[day]
            o,h,l,c=(g[key].to_numpy(dtype=float) for key in OHLC)
            t=g.datetime.dt.strftime('%H:%M').tolist()
            market=(o,h,l,c,t,{x:i for i,x in enumerate(t)})
        records=[];shadow_errors=[]
        for r in rows:
            z={'date':day,'entry_time':r.get('entry_time'),'setup':r.get('continuation_type',r.get('setup')),
               'side':r.get('side'),'pullback':r.get('pullback'),
               'reference':r.get('reference'),'signal_time':r.get('signal_time'),
               'entry':r.get('entry'),'sl':r.get('sl'),
               'risk_pts':abs(float(r['entry'])-float(r['sl'])) if r.get('entry') is not None and r.get('sl') is not None else None,
               'qualified':'YES' if r.get('qualified') else 'NO','decision':r.get('decision')}
            if shadow and market is not None:
                result=_candidate_standalone_replay(r,market,previous,profile,options)
                z.update(shadow_exit=result.get('exit_time'),shadow_px=result.get('exit_price'),
                         shadow_reason=result.get('reason'),shadow_pnl=result.get('net'),
                         shadow_mfe=result.get('mfe'),shadow_mae=result.get('mae'))
                if result.get('shadow_error'):
                    shadow_errors.append((r.get('entry_time'),result['shadow_error']))
            records.append(z)
        columns=['date','entry_time','setup','side','pullback','reference','signal_time',
                 'entry','sl','risk_pts','qualified','decision']
        if shadow:
            columns+=['shadow_exit','shadow_px','shadow_reason','shadow_pnl','shadow_mfe','shadow_mae']
        if records:
            _print_trade_table(pd.DataFrame(records),columns)
        if shadow_errors:
            print('  Shadow simulation errors:',shadow_errors)
        if shadow:
            print('  Shadow outcomes are hypothetical standalone fills, even for rejected candidates; they ignore overlaps and entry blocks.')

def main():
    import argparse,multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from datetime import datetime
    parser=argparse.ArgumentParser(
        description='NIFTY single-lot replay with periodic strategy rule impact.',
        allow_abbrev=False)
    parser.add_argument('--year',type=int)
    parser.add_argument('--month',help='Month number with year, or YYYY-MM')
    parser.add_argument('--date','--day',dest='date')
    parser.add_argument('--data',type=Path,nargs='+',help='Custom one-minute OHLC CSV files')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--print-trades','--print-entries',dest='print_entries',
                        action='store_true',help='Print actual trades with P&L, MFE and MAE.')
    parser.add_argument('--show-candidates',action='store_true',help='Show detected signals and entry decisions.')
    parser.add_argument('--simulate-candidates',action='store_true',help='Show standalone hypothetical outcomes.')
    a=parser.parse_args()
    a.profile=PROFILE
    options=DEFAULT_OPTIONS
    print('F1-F7 + S1-S10 + widened F3/F4 enabled | Virtual tracking on | Realized P&L only',flush=True)
    print('E1-E8 selective profit protection enabled | E4-E8 preserve original entry scheduling',flush=True)
    print('Type 1 failed pullback + Type 2 internal BOS | CE and PE | S9 virtual failure seed',flush=True)
    print('SMC56 | SINGLE LOT | Selective PB2 + 5m OB Type B PE | +100 locks +50 gross',flush=True)
    print('14:30 cutoff ON | Daily booked net profit +100: no new entries | Re-entry on valid signals',flush=True)
    print('Rule impact report enabled (separate OHLC replays)',flush=True)
    if a.workers<1:parser.error('workers must be positive')
    month=None
    if a.month:
        if a.month.isdigit() and 1<=int(a.month)<=12:month=int(a.month)
        else:
            for fmt in ('%Y-%m','%b%Y','%B%Y'):
                try:dt=datetime.strptime(a.month,fmt);break
                except ValueError:pass
            else:parser.error('Invalid --month')
            if a.year and a.year!=dt.year:parser.error('Month/year conflict')
            a.year=dt.year;month=dt.month
        if not a.year:parser.error('Numeric --month requires --year')
    if a.date:
        try:day=datetime.strptime(a.date,'%Y-%m-%d')
        except ValueError:parser.error('Date must be YYYY-MM-DD')
        if (a.year and a.year!=day.year) or (month and month!=day.month):parser.error('Conflicting date filter')
        a.year=day.year;month=day.month
    from sync_monthly_data import sync_december_data,MasterLockedError
    synced_raw=None
    try:sync_december_data(ROOT/'data')
    except MasterLockedError as exc:
        print('Data sync: master CSV is locked; changes could not be saved. Close it in Excel and retry to save. Continuing with merged data in memory.',flush=True)
        if not a.data:
            others=sorted(p for p in (ROOT/'data').glob('NIFTY_*_1min.csv') if p.name!='NIFTY_2026_1min.csv')
            synced_raw=pd.concat([exc.merged,*[pd.read_csv(p,float_precision='round_trip') for p in others]],ignore_index=True)
    paths=a.data or sorted((ROOT/'data').glob('NIFTY_*_1min.csv'))
    tasks,excluded=sessions(paths,a.year,month,a.date,not a.data,raw=synced_raw)
    if not tasks:parser.error('No complete regular sessions selected')
    dates=[x[0] for x in tasks]
    print('PROFILE',a.profile,'| FRESH OHLC REPLAY | sessions',len(tasks),flush=True)
    if excluded:print('Skipped invalid/incomplete sessions in supplied CSV(s):',excluded,flush=True)
    tr=[]
    from collections import Counter
    from collections import defaultdict
    period_size=10 if a.date else 7 if month is not None else 4
    virtual_by_period=defaultdict(Counter)
    comparisons=[]
    all_audit=[] if (a.show_candidates or a.simulate_candidates) else None
    def collect(results):
        for i,(day,rows,au,comparison) in enumerate(results,1):
            tr.extend(rows)
            skipped=Counter(r['entry_filters'][0] for r in au if r.get('virtual_entry'))
            virtual_by_period[day[:period_size]].update(skipped)
            comparisons.append((day,comparison))
            if all_audit is not None:
                all_audit.extend(au)
            if i%25==0 or i==len(tasks):print(f'Processed {i}/{len(tasks)} sessions',flush=True)
    items=[(*t,a.profile,options) for t in tasks]
    if a.workers==1:collect(map(execute_report_task,items))
    else:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn')) as pool:collect(pool.map(execute_report_task,items,chunksize=2))
    d=pd.DataFrame(tr) if tr else pd.DataFrame(columns=RESULT_COLUMNS)
    print_report(d,dates,a.print_entries or bool(a.date),tasks)
    print_rule_comparisons(comparisons,dates,virtual_by_period,period_size)
    if a.show_candidates or a.simulate_candidates:
        print_candidate_diagnostics(all_audit,dates,options,tasks,a.profile,a.simulate_candidates)

# Refined FVG and OTE experimental additions, identical to the prior replay.
def _extra_old_fvg(day,d,p,refined=False):
 o,h,l,c,t,ix=d; rr=[]
 for s in (1,-1):
  H,L,O,C=(h,l,o,c) if s==1 else (-l,-h,-o,-c)
  for i in range(30,len(t)-1):
   if t[i+1]>'14:30':break
   a=max(.01,np.mean(H[i-10:i]-L[i-10:i])); rng=H[i]-L[i]; body=C[i]-O[i]; risk=s*o[i+1]-L[i]
   if not (0<rng<=40 and 0<risk<=8 and body/rng>=.8 and body>=.8*a):continue
   z=(i+1)//5; hh=H[:z*5].reshape(z,5).max(axis=1); ll=L[:z*5].reshape(z,5).min(axis=1); oo=O[:z*5:5]; cc=C[4:z*5:5]
   if not(C[i]>C[i-30] and cc[-1]>cc[-4] and C[i]>np.mean(C[i-20:i]) and any(cc[k]>max(hh[k-3:k]) and cc[k]>oo[k] for k in range(max(3,z-4),z))):continue
   if _extra_oppob(hh,ll,oo,cc,s*o[i+1]):continue
   for j in range(max(2,i-10),i):
    if L[j]>H[j-2] and C[j-1]-O[j-1]>=.8*a and C[j-1]>max(H[max(0,j-6):j-1]) and min(C[j:i])>=H[j-2] and H[j-2]<=L[i]<=L[j] and C[i]>L[j]:
     if i-j<=2 and (not refined or (i-j==2 and L[i]<L[j])) and L[j]-H[j-2]<=.2*a and opening_core_reversal_guard(d,i,'CE' if s==1 else 'PE'):rr.append(_extra_row(day,d,s,i,a,'ICT_RECOVERY'))
     break
 return rr
def _extra_oppob(hh,ll,oo,cc,price):
 z=len(cc)
 for k in range(max(3,z-8),z):
  if cc[k]<min(ll[k-3:k]) and oo[k]-cc[k]>=.6*(hh[k]-ll[k]):
   j=next((j for j in range(k-1,max(-1,k-5),-1) if cc[j]>oo[j]),None)
   if j is not None and max(cc[k:z])<=hh[j] and ll[j]<=price<=hh[j]:return True
 return False
def _extra_row(day,d,s,i,a,setup):
 o,h,l,c,t,ix=d;rng=h[i]-l[i]; body=s*(c[i]-o[i]);sl=l[i] if s==1 else h[i];risk=s*(o[i+1]-sl)
 return dict(date=day,setup=setup,setup_family='CORE',side='CE' if s==1 else 'PE',pullback=1,reference=t[i],signal_time=t[i],entry_time=t[i+1],entry=o[i+1],sl=sl,A=a,risk_A=risk/a,body_A=body/a,bodypct=body/rng,qualified=True)
def _extra_work(task):
 day,d,p,rows,_=task;op=DEFAULT_OPTIONS;o,h,l,c,t,ix=d
 old=_extra_old_fvg(day,d,p); better=_extra_old_fvg(day,d,p,True)
 vr={'OTE70_3R':[]}
 # Closed-bar only. Each condition is mirrored for PE.
 for s in (1,-1):
  H,L,O,C=(h,l,o,c) if s==1 else (-l,-h,-o,-c)
  side='CE' if s==1 else 'PE'
  for i in range(30,len(t)-1):
   if t[i+1]>'14:30':break
   a=max(.01,np.mean(H[i-10:i]-L[i-10:i])); rng=H[i]-L[i]; body=C[i]-O[i]; risk=O[i+1]-L[i]
   if not(0<rng<=40 and 0<risk<=12 and body/rng>=.7 and body>=.65*a and C[i]>=O[i+1]-.25*a):continue
   if not opening_core_reversal_guard(d,i,side):continue
   z=(i+1)//5; hh=H[:z*5].reshape(z,5).max(axis=1); ll=L[:z*5].reshape(z,5).min(axis=1); oo=O[:z*5:5]; cc=C[4:z*5:5]
   if _extra_oppob(hh,ll,oo,cc,O[i+1]):continue
   trend=C[i]>C[i-30] and cc[-1]>cc[-4] and C[i]>np.mean(C[i-20:i])
   bos=any(cc[k]>max(hh[k-3:k]) and cc[k]-oo[k]>=.6*(hh[k]-ll[k]) for k in range(max(3,z-4),z))
   mss=C[i]>max(H[i-3:i])
   room=max(H[i-30:i])-O[i+1]>=1.5*risk
   # CISD: fresh sweep of old liquidity, break open of the bearish candle run.
   cisd=False
   for j in range(i-4,i):
    if L[j]<min(L[j-15:j]) and C[j]>min(L[j-15:j]) and C[j]<O[j]:
     q=j
     while q>max(0,j-5) and C[q-1]<O[q-1]:q-=1
     if C[i]>max(O[q:j+1]) and max(C[j:i])<=max(O[q:j+1]) and min(L[j+1:i+1])>=L[j] and mss:cisd=True
   # Bearish FVG flips into support, then first retest of top of gap.
   ifvg=False
   for j in range(max(2,i-18),i-1):
    if H[j]>=L[j-2] or O[j-1]-C[j-1]<a:continue
    edge=L[j-2]; inv=next((k for k in range(j+1,i) if C[k]>edge and C[k]-O[k]>=.8*a),None)
    if inv is not None and 1<=i-inv<=4 and min(L[inv+1:i],default=edge)>edge and H[j]<=L[i]<=edge<C[i] and C[i]>H[i-1]:ifvg=True;break
   # 5m order block after displacement and BOS, first return to the proximal edge.
   ob5=False; breaker=False
   for k in range(max(3,z-9),z):
    if cc[k]>max(hh[k-3:k]) and cc[k]-oo[k]>=.6*(hh[k]-ll[k]):
     j=next((j for j in range(k-1,max(-1,k-4),-1) if cc[j]<oo[j]),None)
     if j is not None and 1< i-(k*5+4)<=30 and min(L[k*5+5:i],default=hh[j]+1)>hh[j] and ll[j]<=L[i]<=hh[j]<C[i] and mss:ob5=True
    if cc[k]<min(ll[k-3:k]) and oo[k]-cc[k]>=.6*(hh[k]-ll[k]):
     j=next((j for j in range(k-1,max(-1,k-4),-1) if cc[j]>oo[j]),None)
     if j is None:continue
     edge=hh[j]
     inv=next((q for q in range(k*5+5,i) if C[q]>edge and C[q]-O[q]>=a),None)
     if inv is not None and 1<=i-inv<=5 and min(L[inv+1:i],default=edge+1)>edge and ll[j]<=L[i]<=edge<C[i] and mss:breaker=True
   # OTE: last impulse pivot high and prior low, actual 62–79% retracement.
   ote=False
   for j in range(i-3,max(i-18,2),-1):
    if H[j]<=max(H[j-3:j]) or H[j]<max(H[j+1:i+1]):continue
    low=min(L[max(0,j-20):j]); span=H[j]-low
    if span<3*a:continue
    rtr=(H[j]-L[i])/span
    if .62<=rtr<=.79 and min(L[j+1:i+1])>=low and mss and H[j]-O[i+1]>=2*risk:ote=True; ote_room=H[j]-O[i+1]
    break
   # Previous-day and opening range sell-side liquidity sweep (mirrored).
   pdlevel=(p[1] if s==1 else -p[0]) if p else None
   pds=pdlevel is not None and L[i]<pdlevel<C[i] and min(L[:i])>=pdlevel and mss and (C[i]-pdlevel)>=.5*rng
   orl=min(L[:15]); ors=L[i]<orl<C[i] and min(L[15:i])>=orl and mss and (C[i]-orl)>=.5*rng
   # Retest of confirmed 15m FVG zone using 1m displacement confirmation.
   q=(i+1)//15; H15=H[:q*15].reshape(q,15).max(axis=1);L15=L[:q*15].reshape(q,15).min(axis=1)
   f15=False
   for j in range(max(2,q-4),q):
    if L15[j]>H15[j-2] and j*15+15<=i and min(L[j*15+15:i],default=L15[j]+1)>L15[j] and H15[j-2]<=L[i]<=L15[j]<C[i] and mss:f15=True
   tests={'CISD':cisd and room,'IFVG':ifvg and trend,'OB5':ob5 and trend,'BREAKER':breaker and room,'OTE':ote and bos,'PDL_SWEEP':pds and room,'OR_SWEEP':ors and room,'FVG15':f15 and trend}
   strict=body/rng>=.8 and body>=.8*a and risk<=8
   if tests['OTE'] and strict and rtr<=.70 and risk<=5 and C[i]>C[i-30] and ote_room>=3*risk:
    vr['OTE70_3R'].append(_extra_row(day,d,s,i,a,'ICT_OTE'))
 return better+vr['OTE70_3R']

import collections, itertools
from concurrent.futures import ProcessPoolExecutor, as_completed

def _ict_v38(D,entry_stream=False):
    S={}
    for day,a,t in D:
     o,h,l,c=a.T; ss={};
     for w in [5,10,15,30,45,60]:
      for mode in ['break','reclaim','flip']:
       sig={}; state={}
       for i in range(max(w,15),len(a)-1):
        hi=max(h[i-w:i]);lo=min(l[i-w:i]);
        for s in [1,-1]:
         b=hi if s==1 else lo; opp=lo if s==1 else hi
         if mode=='break' and s*(c[i]-b)>0:sig[i]=s
         if mode=='reclaim' and (l[i]<opp<c[i] if s==1 else h[i]>opp>c[i]):sig[i]=s
         if mode=='flip':
          if s in state:
           j,v=state[s]
           if i-j> w:del state[s]
           elif (l[i]<=v<c[i] if s==1 else h[i]>=v>c[i]):sig[i]=s;del state[s]
          if s*(c[i]-b)>0 and s not in state:state[s]=(i,b)
       ss[mode,w]=sig
     S[day]=ss

    def run(keys,risk,trail,activate):
     R=[]
     for day,a,t in D:
      o,h,l,c=a.T; sig={i:(s,k) for k in keys for i,s in S[day][k].items()};pos=None
      for i in range(30,len(a)-1):
       if pos:
        j,s,e,sl,mfe,k=pos
        if (l[i]<=sl if s==1 else h[i]>=sl):x=min(o[i],sl) if s==1 else max(o[i],sl)
        elif t[i]>='15:20':x=c[i];mfe=max(mfe,s*((h[i] if s==1 else l[i])-e))
        else:
         mfe=max(mfe,s*((h[i] if s==1 else l[i])-e));
         if mfe>=activate:sl=max(sl,e+mfe-trail) if s==1 else min(sl,e-mfe+trail)
         pos=j,s,e,sl,mfe,k;continue
        R.append((str(day),t[j],s,k,round(s*(x-e),2),round(mfe,2)));pos=None;continue
       if i in sig and t[i+1]<'15:00':s,k=sig[i];e=o[i+1];pos=i+1,s,e,e-s*risk,0,k
     return R

    k=('reclaim',5); base=run([k],30,70,50); print('BASE',len(base),sum(x[4] for x in base),sum(x[4]>0 for x in base)); wins={x for x in base if x[4]>0}; losses={x for x in base if x[4]<0}; orig={d:dict(ss[k]) for d,ss in S.items()}; F={}
    for d,a,t in D:
     o,h,l,c=a.T; f={}
     for i,s in orig[d].items():
      if i<30:continue
      rng=h[i]-l[i]; prev=h[i-5:i].max()-l[i-5:i].min(); level=l[i-5:i].min() if s==1 else h[i-5:i].max(); sweep=level-l[i] if s==1 else h[i]-level
      f[i]=[s*(c[i]-o[i]),rng,sweep,s*(c[i]-level),s*(c[i]-c[i-5]),s*(c[i]-c[i-15]),s*(c[i]-c[i-30]),prev, (c[i]-l[i])/rng if s==1 and rng else (h[i]-c[i])/rng if rng else 0, s*(c[i]-o[0]),s*(c[i]-c[i-1])]
     F[d]=f

    cur={d:{i:s for i,s in orig[d].items() if i not in F[d] or F[d][i][1]<=40} for d in S}
    for d in S:S[d][k]=cur[d]
    b=run([k],30,70,50); wins={x for x in b if x[4]>0}; print('base',sum(x[4] for x in b))
    # two-dimensional structural context: opposite candle sequence and sweep depth relative to range
    for d,a,t in D:
     o,h,l,c=a.T
     for i,s in cur[d].items():
      if i not in F[d]:continue
      f=F[d][i];f.extend([f[2]/max(f[1],.01),f[3]/max(f[1],.01),s*(o[i]-c[i-1]),s*(c[i]-o[i-1]),sum(s*(c[i-j]-o[i-j])>0 for j in range(1,6)),s*(c[i]-np.mean(c[i-10:i])),s*(c[i]-np.mean(c[i-20:i]))])
    for d in S:cur[d]={i:s for i,s in cur[d].items() if i not in F[d] or not(F[d][i][5]<=-43 and F[d][i][14]>=-1.8)}
    def replay(cur):
     for d in S:S[d][k]=cur[d]
     return run([k],30,70,50)
    r=replay(cur);print('START',len(r),sum(x[4] for x in r),flush=True);start=r; wins={x for x in r if x[4]>0}

    rules=[(5,7,-1,-1,91.29999999999927,-60.04999999999927),(0,3,-1,1,-6.549999999999272,9.049999999999272),(0,12,1,-1,4.849999999998545,-0.4651162790698024),(0,3,1,-1,3.849999999998545,-5.19999999999909),(0,5,-1,-1,1.1000000000021828,51.35000000000218)]
    for j,z,sj,sz,v,u in rules:cur={d:{i:s for i,s in cur[d].items() if i not in F[d] or not(F[d][i][j]*sj>=v and F[d][i][z]*sz>=u)} for d in cur}
    r=replay(cur);start=r;wins={x for x in r if x[4]>0};print('V7',len(r),sum(x[4] for x in r));
    # structural features: range overlap, prior sweep frequency, external liquidity distances, directional efficiency
    for d,a,t in D:
     o,h,l,c=a.T
     for i,s in cur[d].items():
      if i not in F[d]:continue
      f=F[d][i]
      for w in [10,15,30]:
       hi=max(h[i-w:i]);lo=min(l[i-w:i]);span=hi-lo; level=lo if s==1 else hi
       f.extend([s*(c[i]-level),s*((hi if s==1 else lo)-c[i]),span,abs(c[i]-c[i-w])/max(sum(abs(np.diff(c[i-w:i+1]))),.01),sum((l[j]<min(l[j-5:j])<c[j] if s==1 else h[j]>max(h[j-5:j])>c[j]) for j in range(i-w+5,i)),max(0,min(max(h[i-w:i-w//2]),max(h[i-w//2:i]))-max(min(l[i-w:i-w//2]),min(l[i-w//2:i])))/max(span,.01)])

    rrules=[(24,35,1,1,33.400000000001455,0.4181529924692778),(18,19,1,1,30.94999999999709,31.650000000001455),(18,30,-1,1,-4.400000000001455,43.35000000000218)]
    for j,z,sj,sz,v,u in rrules:cur={d:{i:s for i,s in cur[d].items() if i not in F[d] or not(F[d][i][j]*sj>=v and F[d][i][z]*sz>=u)} for d in cur}

    def sim(rule, exitrule=None, entries_only=False):
     mode,w,n,release=rule; R=[]; opened=[]
     for day,a,t in D:
      o,h,l,c=a.T; pos=None; locks={}; sig=cur[day]
      for i in range(30,len(a)-1):
       for s,(hi,lo,count) in list(locks.items()):
        if (c[i]>hi or c[i]<lo) if release==0 or s==0 else (c[i]>hi if s==1 else c[i]<lo):del locks[s]
       if pos:
        j,s,e,sl,mfe=pos
        if (l[i]<=sl if s==1 else h[i]>=sl):x=min(o[i],sl) if s==1 else max(o[i],sl)
        elif t[i]>='15:20':x=c[i];mfe=max(mfe,s*((h[i] if s==1 else l[i])-e))
        elif exitrule and i>j and mfe<exitrule[0] and i-j>=exitrule[1] and s*(c[i]-e)<-exitrule[2] and (c[i]<min(l[i-exitrule[3]:i]) if s==1 else c[i]>max(h[i-exitrule[3]:i])):x=c[i]
        else:
         mfe=max(mfe,s*((h[i] if s==1 else l[i])-e))
         if mfe>=50:sl=max(sl,e+mfe-70) if s==1 else min(sl,e-mfe+70)
         pos=j,s,e,sl,mfe;continue
        pnl=round(s*(x-e),2);R.append((str(day),t[j],s,k,pnl,round(mfe,2)));pos=None
        if pnl<0 and (mode==0 or mfe<mode):
         key=s if n>0 else 0; old=locks.get(key); hi=max(h[max(0,j-w):i+1]);lo=min(l[max(0,j-w):i+1]);locks[key]=(hi,lo,(old[2] if old else 0)+1)
        continue
       if i in sig and t[i+1]<'15:00':
        s=sig[i]; lock=locks.get(s if n>0 else 0)
        if lock and lock[2]>=abs(n):continue
        e=o[i+1];pos=i+1,s,e,e-s*30,0
        if entries_only:opened.append((str(day),t[i+1],s,k,0.,0.))
     return opened if entries_only else R

    rule=(50,30,-2,1); start=sim(rule); protected={x for x in start if x[4]>0}; dec={x for x in start if x[0][5:7]=='12'}; best=sum(x[4] for x in start)
    # test directional efficiency and range compression using completed bars
    features={}
    for d,a,t in D:
     o,h,l,c=a.T; features[d]={}
     for i,s in cur[d].items():
      if i<30:continue
      features[d][i]=[(abs(c[i]-c[i-w])/max(sum(abs(np.diff(c[i-w:i+1]))),.01),(max(h[i-w:i+1])-min(l[i-w:i+1]))/max(sum(h[i-w:i+1]-l[i-w:i+1]),.01),s*(c[i]-c[i-w])) for w in [5,10,15,30]]

    for w,ef,comp in [(0,.1,.3),(1,.2,.2)]:
     cur={d:{i:s for i,s in cur[d].items() if i not in features[d] or not(features[d][i][w][0]<=ef and features[d][i][w][1]<=comp)} for d in cur}
    start=sim(rule);print('BASE',len(start),sum(x[4] for x in start),flush=True)
    protected={x for x in start if x[4]>0 or x[0][5:7]=='12'};r=start
    G={}
    for d,a,t in D:
     o,h,l,c=a.T;G[d]={}
     for i,s in cur[d].items():
      if i<30: G[d][i]=[0]*20;continue
      f=[]
      for w in [5,10,15,30]:
       hi=max(h[i-w:i]);lo=min(l[i-w:i]);span=max(hi-lo,.01);b=s*(c[i-w:i]-o[i-w:i]);f.extend([s*(c[i]-c[i-w])/span,s*(c[i]-(hi+lo)/2)/span,sum(b<0)/w,max(0,max(-b))/span,s*(c[i]-(max(h[i-3:i]) if s==1 else min(l[i-3:i])))/span])
      G[d][i]=f
    idx={(str(d),t[i+1]):(d,i) for d,a,t in D for i in cur[d]}

    cur={d:{i:s for i,s in cur[d].items() if not(G[d][i][12]>=.7 and -G[d][i][17]>=-.5666656666666666)} for d in cur}
    r=sim(rule);start=r;protected={x for x in r if x[4]>0 or x[0][5:7]=='12'};dec={x for x in r if x[0][5:7]=='12'}

    # precompute candidate masks; structural swing, opening range, directional delivery, wick and overlap
    H={}; idx={}
    for d,a,t in D:
     o,h,l,c=a.T
     for i,s in cur[d].items():
      idx[str(d),t[i+1]]=(d,i);f=[]
      for w in [5,10,15,30]:
       j=max(0,i-w); hi=max(h[j:i]);lo=min(l[j:i]);span=max(hi-lo,.01);mid=(hi+lo)/2
       f.extend([s*(c[i]-mid)/span,s*(c[i]-c[j])/span,(c[i]-l[i])/(max(h[i]-l[i],.01)) if s==1 else (h[i]-c[i])/max(h[i]-l[i],.01),s*(c[i]-(hi if s==1 else lo))/span, sum(s*np.diff(c[j:i+1])<0)/w,abs(c[i]-c[j])/max(sum(abs(np.diff(c[j:i+1]))),.01), (max(h[j:i+1])-min(l[j:i+1]))/max(sum(h[j:i+1]-l[j:i+1]),.01)])
      H[d,i]=f

    # Frozen V12 and V13 filters, in original acceptance order.
    FINAL_RULES = [(4, 19, 1, -1, 0.8, -0.09866016052373555), (8, 26, -1, -1, 0.4, -0.06542055074766355), (4, 9, -1, -1, -0.5, -0.44022769398478884), (0, 7, 1, -1, -0.2, 0.27416667666661815), (2, 3, 1, -1, 0.6, 0.9701754485964147), (15, 19, -1, -1, 0.6, -0.31176103542630196), (5, 20, -1, 1, -0.5, 0.42613030547880554), (17, 20, -1, -1, 0.6, -0.20344826586206902), (8, 15, -1, 1, -0.5, 0.58373669925461), (14, 25, 1, 1, -0.2, 0.5666666766666667), (1, 5, 1, 1, 0, 0.27797834935021654), (1, 5, -1, -1, 0.6, -0.5168539225842282), (15, 25, -1, -1, -0.2, -0.43333332333333335), (1, 7, -1, 1, 0, 0.2342398122249289), (6, 19, 1, -1, 0.4, -0.023400926037444682), (6, 27, 1, -1, 0.6, -0.16829108811565693)]
    for j,z,sj,sz,v,u in FINAL_RULES:
     cur={d:{i:side for i,side in cur[d].items() if not(H[d,i][j]*sj>=v and H[d,i][z]*sz>=u)} for d in cur}
    r=sim(rule)
    rules14=[(7,1,0.022087552981598778,8,-1,0.20776255707763092),(0,1,-0.011695906432792082,26,1,0.4331144141029769),(0,1,-0.274964393100142,1,-1,0.6686716791979425),(15,-1,0.7167419437203422,21,1,-0.22400824867162258),(8,-1,0.8855713168770223,21,1,-0.4353717774905172)]
    rules14 += [(5, -1, -0.09750379014912013, 14, -1, 0.4084135687078324), (1, 1, -0.33358433734939397, 22, -1, 0.9019443350584758), (1, 1, -0.5341055341055041, 5, 1, 0.8620363156948198), (8, -1, 0.8516370540565849, 14, 1, -0.42842993244413463), (4, 1, 1.0, 13, -1, -0.2916576160495015), (18, -1, -0.5333333333333333, 19, 1, 0.5462794043718963)]
    rules14 += [(5, -1, -0.047474596126049484, 26, -1, -0.02873888688380817), (15, -1, 0.9019628034313998, 19, -1, -0.45066599595477), (15, 1, -0.6041316188840553, 20, 1, 0.4446584056346064), (0, 1, -0.015527943300776618, 7, -1, 0.1941714285714532)]
    rules14 += [(0, 1, -0.2633358380082511, 22, -1, 0.8590318772136981), (2, -1, -0.1748832866478133, 27, -1, -0.1533892100637897), (0, 1, -0.11498138682890297, 5, 1, 0.4254863068519032)]
    rules14 += [(8,1,-0.7112992190612071,12,1,0.7498504847341072),(2,1,0.7795555555554478,8,-1,0.8820821562393475),(22,-1,0.7122844827586389,26,-1,-0.19711671143871684)]
    rules14 += [(15, 1, -0.23848880326144148, 25, 1, 0.6333333333333333), (2, -1, -0.35294117647055845, 20, -1, -0.20770960680828196), (7, 1, -0.22973487583259486, 15, -1, 0.7325537809226852), (7, 1, -0.18862275449101792, 8, -1, 0.6038781163435955), (8, 1, 0.3786396069575424, 11, 1, 0.6)]
    rules14 += [(18, 1, 0.6666666666666666, 26, -1, -0.03369274191226967), (0, 1, -0.36744186046518396, 3, -1, 0.867441860465184), (6, 1, 0.5538776617912513, 7, 1, -0.1509120848570502), (0, 1, -0.11973056773222122, 6, 1, 0.5189408583102093), (12, -1, -0.523091680051388, 13, 1, 0.49421189997956033)]
    rules14 += [(2, 1, 0.9377291841887135, 19, 1, 0.6104066512258359), (1, 1, 0.027906976744118364, 6, 1, 0.440740740740757), (18, 1, 0.7333333333333333, 25, -1, -0.5), (13, 1, 0.3134452233830943, 20, -1, -0.2076437390516248), (14, -1, 0.08610271903341227, 21, 1, 0.20503068289962287)]
    rules14 += [(14, -1, 0.033629650091563344, 15, 1, 0.3871363623685881), (8, -1, 0.8418096102039914, 13, -1, -0.32472853405338786), (0, 1, -0.4115753570196138, 21, -1, 0.47737490081987694), (2, -1, -0.20053788337556008, 27, -1, -0.15429560701146527), (14, 1, -0.16010241300656555, 15, -1, 0.5271359180719382)]
    rules14 += [(11, -1, -0.4, 22, -1, 0.8587114184516819), (18, 1, 0.6666666666666666, 21, 1, 0.048377425765095794), (21, -1, 0.04970868927740015, 22, 1, 0.3304134346261683), (0, 1, -0.256364261168477, 8, -1, 0.784238003486561), (25, 1, 0.5983333333333329, 27, -1, -0.13992883885832322), (0, -1, 0.48913770297394626, 15, 1, 0.48097017420341126)]
    rules14 += [(14, 1, -0.015288587647217081, 42, -1, 0.5111226835314674), (0, 1, -0.38433224343625405, 14, -1, 0.46218140444937716), (14, 1, 0.09405827034827187, 45, 1, 0.6333333333333333)]
    rules14 += [(22,1,0.488319084857675,47,-1,0.3509402517066667),(14,1,-0.24893333098617382,22,-1,0.744281830814886),(7,-1,0.47563577402287605,36,1,0.5241584395994956)]
    rules14 += [(0, 1, -0.47860962566841875, 3, -1, 0.9786096256684674), (14, 1, -0.024865477201970423, 42, -1, 0.5022717387568526), (0, 1, -0.43015332644677334, 6, 1, 0.7861783815711195), (15, -1, 0.8502280108488919, 37, 1, -0.2229428574890562), (22, 1, -0.5430981739252319, 40, 1, 0.8666666666666667)]
    rules14 += [(14, 1, -0.1310712173521016, 40, 1, 0.678787878787879), (11, -1, -0.5, 22, -1, 0.8702156470062137), (0, -1, 0.38293783717090524, 30, -1, 0.0), (7, 1, -0.4328813528452235, 14, -1, 0.4610261923352918), (0, -1, 0.3576988342042108, 26, 1, 0.7360211183105333)]
    rules14 += [(0, 1, -0.2906599147978135, 15, -1, 0.8464228164618741), (0, 1, -0.4300155520995366, 3, -1, 0.9300155520995366), (15, -1, 0.7753265738474868, 40, -1, -0.4), (0, 1, -0.23554823759891208, 36, 1, 0.8355640535373219), (0, 1, -0.49878787878789643, 41, -1, -0.0432900432900392), (0, -1, 0.11954550314429961, 5, -1, -0.0021321961620158147)]
    rules14 += [(6, 1, 0.7807606263982123, 46, -1, -0.17955458163436266), (0, 1, -0.3803088803088964, 3, -1, 0.8803088803088496), (1, -1, 0.6323663616548657, 37, 1, -0.22068468491077467), (14, 1, 0.09950404303732137, 18, 1, 0.6), (8, -1, 0.43583383645529006, 15, 1, 0.42327485608115173)]
    rules14 += [(14, -1, 0.45007074730112656, 32, 1, -0.30246584867264575), (0, 1, -0.32237103174596354, 32, -1, 0.8114890710382919), (0, 1, -0.050487317157675606, 32, -1, 0.5175015038450284)]
    rules14 += [(37,1,-0.31465562513951867,42,-1,0.30263377126873914),(2,-1,-0.31608783864416834,47,-1,0.49415754701062853)]
    rules14 += [(1,1,0.38012958963277405,2,1,0.977209383753407),(0,1,-0.49799799799799077,7,-1,0.4991935483871085)]
    rules14 += [(22,1,0.27502284893590556,35,1,0.8),(14,1,0.09467629379359165,37,-1,0.6279422731060819)]
    rules14 += [(1,1,-0.11639105660848931,40,1,0.8)]
    for j,s,v,z,t,u in rules14:
     for d in cur:cur[d]={i:b for i,b in cur[d].items() if i<30 or not((list(H[d,i])+list(G[d][i]))[j]*s>=v and (list(H[d,i])+list(G[d][i]))[z]*t>=u)}
    r=sim(rule)

    for j,sg,v,z,t,u in [(32, 1, -0.29547879256272336, 37, -1, 0.2502438684504041), (1, -1, 0.463576158940442, 5, -1, -0.2485507973601423), (12, -1, -0.04252601263470954, 30, -1, -0.2)]:
     for d in cur:cur[d]={i:b for i,b in cur[d].items() if i<30 or not((list(H[d,i])+list(G[d][i]))[j]*sg>=v and (list(H[d,i])+list(G[d][i]))[z]*t>=u)}

    r=sim(rule)

    from collections import defaultdict
    base=r; fullD=D; protected={x for x in base if x[4]>0 or x[0][5:7] in ('02','05','12')}; data={d:(d,a,t) for d,a,t in D}; features={}; specs=[]
    for w in (5,10,20,30):
     for d,a,t in D:
      o,h,l,c=a.T
      for i,s in cur[d].items():
       if i<30:continue
       hi=max(h[i-w:i]);lo=min(l[i-w:i]);span=max(hi-lo,.01); atr=max(np.mean(h[i-w:i]-l[i-w:i]),.01); body=s*(c[i]-o[i]); opp=(h[i]-c[i] if s==1 else c[i]-l[i]); level=hi if s==1 else lo
       # earlier breakout and return, overlapping range, sweep weak body, opposing rejection, repeated failed excursions
       f=[sum((h[j]>max(h[j-5:j]) and c[j]<max(h[j-5:j])) if s==1 else (l[j]<min(l[j-5:j]) and c[j]>min(l[j-5:j])) for j in range(i-w+5,i)),span/atr,body/atr,opp/atr,sum((h[j]>hi-.2*span and c[j]<hi-.2*span) if s==1 else (l[j]<lo+.2*span and c[j]>lo+.2*span) for j in range(i-w,i))]
       features.setdefault((d,i),[]).extend(f)
    active=list(features); X=np.array([features[k] for k in active]).reshape(-1,20); ix={k:j for j,k in enumerate(active)}; live=np.ones(len(active),bool)
    for j,sg,v,z,t,u in [(14, 1, 6.0, 16, 1, 9.047421840854284), (12, -1, 0.2583850931675619, 18, -1, -0.276315789473967), (3, -1, -0.01055780430364996, 8, 1, 0.010551365192692156), (1, 1, 2.926136363636355, 6, -1, -2.9638009049776275), (2, 1, 1.0241831720707495, 7, -1, -0.7636738906086097), (8, -1, -0.5353535353534619, 18, 1, 0.6908831908829883), (2, 1, 1.0241831720707495, 16, -1, -3.8529364074698402), (8, -1, -0.047425474255034114, 18, 1, 0.046127234288081596), (1, -1, -1.597802551123353, 14, 1, 5.0)]:
     mask=(X[:,j]*sg>=v)&(X[:,z]*t>=u)
     for d in cur:cur[d]={i:b for i,b in cur[d].items() if (d,i) not in ix or not mask[ix[d,i]]}
     live &= ~mask
    r=sim(rule);base=r;protected={x for x in r if x[4]>0 or x[0][5:7] in ('02','05','12')}
    print('V37 REPLAY',len(r),sum(x[4]<0 for x in r),sum(x[4] for x in r),flush=True)

    for j,sg,v,z,t,u in [(6, 1, 3.6889045561680867, 11, -1, -3.9651285806854197), (13, -1, -0.09667080345659342, 18, 1, 0.09562194730099569), (3, 1, 0.8253890606831162, 13, -1, -0.6474860687445295)]:
     mask=(X[:,j]*sg>=v)&(X[:,z]*t>=u)
     for d in cur:cur[d]={i:b for i,b in cur[d].items() if (d,i) not in ix or not mask[ix[d,i]]}
    r=sim(rule)
    print("V37 winners missing:",len({x for x in base if x[4]>0}-set(r)))
    print("Protected months equal:",{x for x in base if x[0][5:7] in ("02","05","12")}=={x for x in r if x[0][5:7] in ("02","05","12")})
    return sim(rule,entries_only=True) if entry_stream else r

def _score_features(d,s,i):
 o,h,l,c,t,ix=d;H,L,O,C=(h,l,o,c) if s==1 else (-l,-h,-o,-c)
 A=max(.01,np.mean(H[i-10:i]-L[i-10:i]));rng=max(.01,H[i]-L[i]);body=(C[i]-O[i])/rng;lev=min(L[i-5:i]);recl=(C[i]-lev)/rng;sw=(lev-L[i])/A;risk=O[i+1]-L[i]
 f=[body,recl,sw,risk/A,rng/A,A,(i+1)/375,(C[i]-O[0])/A,(O[i+1]-C[i])/A,(C[i]-L[i])/rng]
 for n in (5,10,15,30,60):
  j=max(0,i-n);hh=max(H[j:i]);ll=min(L[j:i]);span=max(.01,hh-ll)
  f.extend([(C[i]-C[j])/A,(C[i]-ll)/span,(hh-C[i])/A,span/A,(C[i]-C[j])/max(.01,np.abs(np.diff(C[j:i+1])).sum()),np.mean(C[j:i]>O[j:i]),np.sum((H[j:i]-np.maximum(C[j:i],O[j:i])))/max(.01,np.sum(H[j:i]-L[j:i]))])
 z=(i+1)//5;hh=H[:z*5].reshape(z,5).max(axis=1);ll=L[:z*5].reshape(z,5).min(axis=1);oo=O[:z*5:5];cc=C[4:z*5:5]
 bos=any(cc[k]>max(hh[k-3:k]) and cc[k]>oo[k] for k in range(max(3,z-4),z))
 trend=C[i]>C[i-30] and cc[-1]>cc[-4]
 phase=(max(H[i-15:i])-min(L[i-15:i]))<=6*A
 f.extend([(cc[-1]-oo[-1])/A,(cc[-1]-cc[-4])/A,float(bos),float(trend),float(phase),float(C[i]>max(H[i-3:i]))])
 return np.array(f),risk,A,body,recl,bos,trend,phase

ICT_RETRY_SETUP = 'Re-entry + new selective protection'
ICT_SECOND_WIN_SETUP = 'ICT_SECOND_ENTRY_AFTER_WIN'

def _idle_run(day,cfg,base_map,data_map,signals,details=None,prefix=False,open_state=None,entry_audit=None,same_direction_retry=False,second_after_win=False):
 risk,target,activate,gap,limit,filtername=cfg
 b=base_map[day];o,h,l,c,t,ix=data_map[day];N=len(t)
 busy=np.zeros(N,dtype=bool);starts=set();baseline_net=np.zeros(N)
 for r in b:
  j,k=ix[r[0]],ix[r[5]];busy[j:k+1]=True;starts.add(j);baseline_net[k+1:]+=r[3]
 entries={};entry_context={}
 for i,s,body,reclaim,bos,trend,phase,rs,f in signals:
  ok={'all':True,'body40':body>=.4,'body60':body>=.6,'trend':trend,'bos':bos,'phase':phase,'reclaim':body>=.4 and reclaim>=.5,'compress':phase and body>=.4,'momentum':f[10]>0 and body>=.3,'room':f[12]>=2 and body>=.3}[filtername]
  if ok:entries[i]=s;entry_context[i]=(reclaim,bos)
 r=[];pos=None;booked=0;count=0
 # only advance through signal event bars and active trades
 if not entries:return []
 for i in range(min(entries),min(N,ix.get('15:10',N-1)+1)):
  if pos is None:
   if i not in entries or busy[i] or baseline_net[i]>=100 or baseline_net[i]+booked>=100:continue
   setup='ICT_IDLE'
   if count>=limit:
    # Only a single second entry is possible. Preserve the original
    # loss-only retry and R1 conditions exactly. A winning first trade
    # permits the next independently ML-qualified signal in either direction.
    if not (limit==1 and count==1 and r):continue
    first=r[0]
    if first[3]>0 and second_after_win:
     setup=ICT_SECOND_WIN_SETUP
    elif first[3]<0 and same_direction_retry and entries[i]==(1 if first[1]=='CE' else -1):
     reclaim,bos=entry_context[i]
     if i-ix[first[5]]<=3 and first[4]>=20 and reclaim<.5 and not bos:continue
     setup=ICT_RETRY_SETUP
    else:continue
   s=entries[i];e=o[i];pos=(i,s,e,e-s*risk,0.);count+=1;mae=0.
   if entry_audit is not None:
    entry_audit.append(dict(date=day,setup=setup,side='CE' if s==1 else 'PE',pullback=1,
       reference=t[i-1],signal_time=t[i-1],entry_time=t[i],entry=float(e),sl=float(e-s*risk),decision='ENTER'))
  j,s,e,stop,mfe=pos
  adv=l[i] if s==1 else h[i];fav=h[i] if s==1 else l[i]
  reason=None;px=None
  # New baseline order takes precedence at the open (no information from this candle).
  if i in starts and i!=j:reason='BASE_PRIORITY';px=o[i]
  elif t[i]>='15:10':reason='EOD';px=o[i]
  elif s*(o[i]-stop)<=0:reason='GAP_SL';px=o[i]
  elif prefix and i==N-1:
   if open_state is not None:
    open_state.append(dict(row=dict(date=day,setup=setup,side='CE' if s==1 else 'PE',pullback=1,
      reference=t[j-1],signal_time=t[j-1],entry_time=t[j],entry=float(e),sl=float(e-s*risk)),
      stop=float(stop),stop_reason='SL',peak=float(mfe),mae=float(mae)))
   break
  elif s*(adv-stop)<=0:reason='SL';px=stop
  elif target and s*(fav-e)>=target:reason='TARGET';px=e+s*target;mfe=max(mfe,target)
  else:
   mfe=max(mfe,s*(fav-e))
   mae=max(mae,s*(e-adv))
   if activate and mfe>=activate:
    stop=s*max(s*stop,s*e+mfe-gap)
   pos=(j,s,e,stop,mfe);continue
  pnl=round(s*(px-e)-2,2);booked+=pnl;r.append((t[j],'CE' if s==1 else 'PE',setup,pnl,round(mfe,2),t[i],reason));pos=None
  if details is not None:
   # For open exits do not count the rest of the exit candle. For an
   # intrabar target, adverse wick ordering is unknown; use conservative MAE.
   adverse=s*(e-px) if reason!='TARGET' else s*(e-adv)
   details.append(dict(date=day,setup=setup,side='CE' if s==1 else 'PE',
        pullback=1,reference=t[j-1],signal_time=t[j-1],entry_time=t[j],
        entry=float(e),sl=float(e-s*risk),exit_time=t[i],exit_price=float(px),
        reason=reason,net=float(pnl),mfe=round(float(mfe),2),
        mae=round(float(max(0.,mae,adverse)),2),mfe_before_original_sl=round(float(mfe),2)))
 return r

def _prepare_combined(task):
    day,g,p=task
    d,rows=prepare_candidates(day,g,p,options=DEFAULT_OPTIONS)
    return _replay_prepared(day,d,p,rows)

def _replay_prepared(day,d,p,rows):
    extra=_extra_work((day,d,p,rows,None))
    tr,_=replay(d,copy.deepcopy(sorted(rows+extra,key=lambda r:r['entry_time'])),le.CFG[2],
                make_cls(C['exit'],p[:2] if p else None),options=DEFAULT_OPTIONS,previous=p,day=day)
    return day,d,[(r['entry_time'],r['side'],r['setup'],float(r['net']),float(r['mfe']),r['exit_time'],
                   float(r.get('mfe_before_original_sl',r['mfe']))) for r in tr], tr

def _ict_from_csv(path,selected=None,day_overlay=None):
    source=pd.read_csv(path,parse_dates=['datetime'])
    if day_overlay is not None:
        overlay_day=day_overlay.datetime.dt.date.iloc[0]
        source=source[source.datetime.dt.date!=overlay_day]
        source=pd.concat([source,day_overlay],ignore_index=True)
    source=source[source.datetime.dt.strftime('%H:%M')<'15:30']
    days=[]
    for day,g in source.groupby(source.datetime.dt.date):
        if selected is not None and str(day) not in selected:continue
        g=g.sort_values('datetime')
        days.append((day,g[['open','high','low','close']].to_numpy(),g.datetime.dt.strftime('%H:%M').tolist()))
    # V38's own session coverage and input-parser precision are kept unchanged.
    if not days:return path.stem.split('_')[1],[]
    import contextlib,io
    with contextlib.redirect_stdout(io.StringIO()):trades=_ict_v38(days)
    return str(days[0][0])[:4], trades

def _quality_records(data_map,base_map,ict_by_year):
    cfg=(30,60,50,70,1,'all')
    signals=collections.defaultdict(list)
    for y in sorted(ict_by_year):
        for day,t,s,k,_,_ in ict_by_year[y]:
            if day not in data_map or t not in data_map[day][-1] or t>'14:30':continue
            i=data_map[day][-1][t]-1
            if i<30:continue
            f,risk,a,body,reclaim,bos,trend,phase=_score_features(data_map[day],s,i)
            signals[day].append((i+1,s,body,reclaim,bos,trend,phase,risk,f))
    records=[]
    for day,rr in signals.items():
        bb=base_map[day];t=data_map[day][4]
        for rec in rr:
            i=rec[0];time=t[i]
            prior=[r for r in bb if r[5]<time]
            f=np.r_[rec[-1],len(prior),sum(r[3] for r in prior)/100,sum(r[3]>0 for r in prior)]
            tr=_idle_run(day,cfg,base_map,data_map,[rec])
            if tr:records.append((day,rec,f,tr[0][3]>0))
    return records

def _fit_quality(records):
    from sklearn.ensemble import HistGradientBoostingClassifier
    train=[r for r in records if r[0]<'2026']
    X=[r[2] for r in train];Y=[r[3] for r in train]
    model=HistGradientBoostingClassifier(max_iter=35,max_leaf_nodes=8,min_samples_leaf=30,
                                         l2_regularization=3,random_state=0).fit(X,Y)
    lim=np.quantile(model.predict_proba(X)[:,1],.75)
    return model,float(lim),len(train)

def _apply_quality(records,base_map,data_map,bundle):
    model,lim,n=bundle
    cfg=(30,60,50,70,1,'all')
    if not records:return {},[]
    score=model.predict_proba([r[2] for r in records])[:,1]
    sel=collections.defaultdict(list)
    for (d,rec,_,_),sc in zip(records,score):
        if sc>=lim:sel[d].append(rec)
    details=[]
    extra={d:_idle_run(d,cfg,base_map,data_map,rr,details,same_direction_retry=True,second_after_win=True) for d,rr in sel.items()}
    print('Training candidates:',n,'Quality threshold:',float(lim),flush=True)
    return extra,details

def _load_live_quality_model():
    """Read only the trusted model produced locally by --train-model. No fitting during monitoring."""
    import joblib
    path=Path(__file__).parent/'_ict_quality_model_v30301.joblib'
    if not path.is_file():raise ValueError('ICT model missing; copy your own trained model or run backtest --train-model once')
    try:
        payload=joblib.load(path);model,threshold,n=payload['bundle']
    except Exception as exc:raise ValueError('Cannot load trusted ICT model: '+str(exc)) from exc
    if getattr(model,'n_features_in_',None)!=54 or not np.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError('ICT model is incompatible with the 30301 feature schema')
    return model,float(threshold),int(n)

def run_live_session(day,g,previous=None,profile=PROFILE,options=DEFAULT_OPTIONS,bundle=None):
    """Shared chronological prefix replay for SHADOW alerts. Last bar is observed open only.
    Reuse original pullback scheduler, FVG/OTE candidate detection, V38 entry stream,
    and one-position ICT scheduler without using the ICT trade's future outcome.
    """
    if profile=='CORE':
        return run_session(day,g,previous,profile,prefix=True,options=options)
    d,rows=prepare_candidates(day,g,previous,profile,options)
    o,h,l,c,t,ix=d
    extra=_extra_work((day,d,previous,rows,None))
    base,audit,pos=replay(d,copy.deepcopy(sorted(rows+extra,key=lambda r:r['entry_time'])),le.CFG[2],
        make_cls(C['exit'],previous[:2] if previous else None),True,options,previous=previous,day=day)
    if len(t)<32:return base,audit,pos
    if bundle is None:bundle=_load_live_quality_model()
    model,lim,n=bundle
    import contextlib,io,datetime
    with contextlib.redirect_stdout(io.StringIO()):
        signals=_ict_v38([(datetime.date.fromisoformat(day),np.column_stack([o,h,l,c]),t)],entry_stream=True)
    records=[];scores=[]
    for _,tt,sign,_,_,_ in signals:
        if tt>'14:30' or tt not in ix or ix[tt]-1<30:continue
        i=ix[tt]-1
        f,risk,a,body,reclaim,bos,trend,phase=_score_features(d,sign,i)
        rec=(i+1,sign,body,reclaim,bos,trend,phase,risk,f)
        prior=[r for r in base if r['exit_time']<tt]
        features=np.r_[rec[-1],len(prior),sum(r['net'] for r in prior)/100,sum(r['net']>0 for r in prior)]
        records.append(rec);scores.append(features)
    selected=[]
    if scores:
        selected=[rec for rec,score in zip(records,model.predict_proba(scores)[:,1]) if score>=lim]
    compact=[(r['entry_time'],r['side'],r['setup'],float(r['net']),float(r['mfe']),r['exit_time']) for r in base]
    # Active baseline reserves the position through current observed open.
    if pos:
        row=pos['row']
        compact.append((row['entry_time'],row['side'],row['setup'],0.,0.,t[-1]))
    details=[];open_state=[];entries=[]
    _idle_run(day,(30,60,50,70,1,'all'),{day:compact},{day:d},selected,
              details,prefix=True,open_state=open_state,entry_audit=entries,same_direction_retry=True,second_after_win=True)
    if pos and open_state:raise RuntimeError('Combined shadow position overlap')
    return sorted(base+details,key=lambda r:(r['exit_time'],r['entry_time'])),audit+entries,pos or (open_state[0] if open_state else None)

def _print_combined(base_map,extra,year=None,month=None,print_trades=False):
    days=[d for d in sorted(base_map) if (not year or d.startswith(str(year))) and
          (not month or int(d[5:7])==month)]
    def pack(seq):
        return len(seq),sum(r[3]>0 for r in seq),sum(r[3]<0 for r in seq),sum(r[3] for r in seq)
    def period(label,ds):
        base=[r for d in ds for r in base_map[d]]
        ext=[r for d in ds for r in extra.get(d,[])]
        n,w,l,p=pack(base+ext);en,ew,el,ep=pack(ext)
        print(f'{label:10} {n:7} {w:6} {l:7} {p:12.2f} {en:7} {ew:7} {el:7} {ep:12.2f}')
    header='Period     Entries   Wins  Losses      Net PnL   New N   New W   New L      New PnL'
    if print_trades:
        print('Date       Entry Side Setup                      Exit    Net PnL        MFE')
        for day in days:
            for r in sorted(base_map[day]+extra.get(day,[]),key=lambda r:r[0]):
                print(f'{day} {r[0]} {r[1]:4} {r[2]:26} {r[5]} {r[3]:10.2f} {r[4]:10.2f}')
    print('\nMONTHLY | INDEX POINTS (2-point charge included)')
    print(header)
    for m in sorted({d[:7] for d in days}):period(m,[d for d in days if d.startswith(m)])
    print('\nYEARLY')
    print(header)
    for y in sorted({d[:4] for d in days}):period(y,[d for d in days if d.startswith(y)])
    period('TOTAL',days)
    print('Research only: 2023–2025 are model training years; 2026 rule selection was retrospective.')
    print('No cached trades or backtest results; only the fitted model is cached.')


def _model_fingerprint(paths,old_script=None):
    import hashlib, sklearn, platform
    h=hashlib.sha256()
    h.update((sklearn.__version__+'|'+np.__version__+'|'+pd.__version__+'|'+platform.python_version()).encode())
    # Model invalidates automatically when strategy/engine or training CSV bytes change.
    inputs=[Path(__file__)]+paths[:3]+sorted(x for x in (Path(__file__).parent/'_engine').rglob('*') if x.is_file() and '__pycache__' not in x.parts and x.suffix!='.pyc')
    for f in inputs:
        h.update(f.name.encode())
        h.update((old_script if old_script is not None and f==Path(__file__) else f).read_bytes())
    return h.hexdigest()

def _replay_batch(tasks,paths,workers,day_overlay=None):
    data_map={};base_map={};ict_by_year={};details=[]
    if not tasks:return data_map,base_map,ict_by_year,details
    selected={t[0] for t in tasks}
    groups={y:{d for d in selected if d.startswith(y)} for y in {d[:4] for d in selected}}
    print('Fresh pullback sessions:',len(tasks),flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        ifutures=[pool.submit(_ict_from_csv,p,groups[p.stem.split('_')[1]],
                              day_overlay if day_overlay is not None and p.stem.split('_')[1]==str(day_overlay.datetime.dt.year.iloc[0]) else None)
                  for p in paths if p.stem.split('_')[1] in groups]
        futures=[pool.submit(_prepare_combined,t) for t in tasks]
        for i,f in enumerate(as_completed(futures),1):
            day,d,rows,full=f.result();data_map[day]=d;base_map[day]=rows;details.extend(full)
            if i%25==0 or i==len(futures):print(f'Processed {i}/{len(futures)} pullback sessions',flush=True)
        for f in ifutures:
            y,r=f.result();ict_by_year[y]=r
            print('ICT V38',y,'filled trades in selected sessions:',len(r),flush=True)
    return data_map,base_map,ict_by_year,details

def _old_style_combined(base_map,extra,details,days,show_entries=False):
    frame=pd.DataFrame([r for r in details if r['date'] in days],columns=None)
    if frame.empty:frame=pd.DataFrame(columns=RESULT_COLUMNS)
    for col in RESULT_COLUMNS:
        if col not in frame:frame[col]=np.nan
    frame=frame.sort_values(['date','entry_time'],kind='stable')
    print_report(frame,sorted(days),show_entries or len(days)==1)
    print('\nADDITIONAL ICT ENTRY IMPACT')
    dd={d:base_map[d] for d in days}
    _print_combined(dd,extra)
    print('ICT MFE/MAE are measured over the actual trade; target-bar MAE is conservative.')
    print('Original rule-ablation tables are not recalculated for the combined strategy.')

def _complete_day_from_workbook(day,data_dir,explicit=None):
    """Read one completed date without modifying the monthly Excel or yearly CSV."""
    import calendar
    label=f'nifty_{day.year}_{calendar.month_abbr[day.month].lower()}_1min.xlsx'
    candidates=[Path(explicit)] if explicit else [data_dir/label,ROOT/'live/nifty_fetch'/label]
    incomplete=[]
    for path in candidates:
        if not path.is_file():continue
        frame=pd.read_excel(path,sheet_name='1min',engine='openpyxl')
        frame.columns=frame.columns.astype(str).str.strip().str.lower()
        if not {'datetime',*OHLC}.issubset(frame.columns):raise ValueError(f'Workbook lacks NIFTY OHLC: {path}')
        frame=frame[['datetime',*OHLC]].copy()
        frame['datetime']=pd.to_datetime(frame.datetime,format='mixed',dayfirst=True,errors='raise')
        frame=frame[frame.datetime.dt.date==day].sort_values('datetime').reset_index(drop=True)
        labels=frame.datetime.dt.strftime('%H:%M').tolist()
        if labels==EXPECTED and np.isfinite(frame[OHLC].to_numpy(float)).all():
            return frame,path
        missing=sorted(set(EXPECTED)-set(labels))
        incomplete.append(f'{path}: {len(frame)}/375 minutes; first missing {missing[:5]}')
    if explicit:
        raise ValueError('No complete regular session in workbook: '+('; '.join(incomplete) or str(explicit)))
    return None,incomplete

def combined_main():
    import argparse, datetime, joblib, tempfile
    parser=argparse.ArgumentParser(description='Pullback + ICT V38 | old report format + fast selected-date replay')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--year',type=int,choices=[2023,2024,2025,2026])
    parser.add_argument('--month',type=int,choices=range(1,13))
    parser.add_argument('--date','--day',dest='date')
    parser.add_argument('--print-trades','--print-entries',action='store_true')
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--live-workbook',type=Path,help='Completed one-day NIFTY Excel source for --date')
    parser.add_argument('--train-model',action='store_true',help='Fit 2023–2025 model and save it; no report')
    parser.add_argument('--retrain',action='store_true',help='Ignore cached model and retrain')
    a=parser.parse_args()
    if a.workers<1:parser.error('--workers must be positive')
    if a.date:
        try: day=datetime.date.fromisoformat(a.date)
        except ValueError:parser.error('--date must be YYYY-MM-DD')
        if a.date!=day.isoformat():parser.error('--date must be YYYY-MM-DD')
        if a.year and a.year!=day.year or a.month and a.month!=day.month:parser.error('Conflicting date filter')
        if not 2023<=day.year<=2026:parser.error('Year must be 2023–2026')
        a.year=day.year;a.month=day.month
    if a.month and not a.year:parser.error('--month requires --year')
    paths=[a.data_dir/f'NIFTY_{y}_1min.csv' for y in range(2023,2027)]
    for path in paths:
        if not path.is_file():parser.error(f'Missing required file: {path}')
    day_overlay=None
    if a.live_workbook and not a.date:parser.error('--live-workbook requires --date')
    if a.date:
        try:day_overlay,source=_complete_day_from_workbook(day,a.data_dir,a.live_workbook)
        except (ValueError,KeyError,OSError) as exc:parser.error(str(exc))
        if day_overlay is not None:
            print('Selected completed NIFTY workbook:',source,flush=True)
            raw=pd.concat([pd.read_csv(p,usecols=['datetime',*OHLC],float_precision='round_trip') for p in paths],ignore_index=True)
            raw=raw[pd.to_datetime(raw.datetime,format='mixed').dt.date!=day]
            raw=pd.concat([raw,day_overlay],ignore_index=True)
            tasks,excluded=sessions(paths,raw=raw)
        else:tasks,excluded=sessions(paths)
    else:tasks,excluded=sessions(paths)
    def chosen(t):
        d=t[0]
        return (not a.date or d==a.date) and (not a.year or d.startswith(str(a.year))) and (not a.month or int(d[5:7])==a.month)
    selected=[t for t in tasks if chosen(t)]
    if not selected and not a.train_model:parser.error('No complete regular sessions in selected date range')
    fingerprint=_model_fingerprint(paths)
    cache=Path(__file__).parent/'_ict_quality_model_v30301.joblib'
    bundle=None
    if day_overlay is not None and not (a.retrain or a.train_model):
        bundle=_load_live_quality_model()
        print('Using trusted live ICT quality model for workbook date.',flush=True)
    elif cache.exists() and not (a.retrain or a.train_model):
        try:
            payload=joblib.load(cache)
            if payload.get('fingerprint')==fingerprint:bundle=payload['bundle']
            else:
                # Users may preserve the precise prior backtest.py before this live-only update.
                backup=Path(__file__).parent/'backtest_before_live.py'
                if backup.is_file() and payload.get('fingerprint')==_model_fingerprint(paths,backup):
                    bundle=payload['bundle']
                    joblib.dump({'fingerprint':fingerprint,'bundle':bundle},cache)
                    print('Migrated compatible model from verified previous script; no retraining.',flush=True)
        except Exception as exc:print('Model cache unreadable; retraining:',exc)
    print('EXPERIMENTAL | historical research | in-sample training years 2023–2025',flush=True)
    print('Requested report sessions:',len(selected),'Excluded invalid sessions:',excluded,flush=True)
    if bundle is None:
        print('One-time training required: 2023–2025 (model only will be cached).',flush=True)
        selected_days={t[0] for t in selected} if not a.train_model else set()
        batch=[t for t in tasks if t[0]<'2026' or t[0] in selected_days]
        data_map,base_map,ict,details=_replay_batch(batch,paths,a.workers,day_overlay)
        records=_quality_records(data_map,base_map,ict)
        bundle=_fit_quality(records)
        # Atomic write: local trusted model artifact, not a cached trade list.
        fd,tmp=tempfile.mkstemp(prefix=cache.stem,suffix='.tmp',dir=cache.parent)
        os.close(fd)
        try:
            joblib.dump({'fingerprint':fingerprint,'bundle':bundle},tmp)
            os.replace(tmp,cache)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
        print('Saved trained model:',cache.name,'Training candidates:',bundle[2],'Threshold:',bundle[1],flush=True)
        if a.train_model:return
    else:
        print('Loaded trained model; only requested sessions will be replayed.',flush=True)
        data_map,base_map,ict,details=_replay_batch(selected,paths,a.workers,day_overlay)
        records=_quality_records(data_map,base_map,ict)
    days={t[0] for t in selected}
    records=[r for r in records if r[0] in days]
    extra,ict_details=_apply_quality(records,base_map,data_map,bundle)
    _old_style_combined(base_map,extra,details+ict_details,days,a.print_trades)

if __name__=='__main__':
    combined_main()
