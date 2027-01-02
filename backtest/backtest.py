# Experimental NIFTY Pullback + ICT V38 replay, 2023–2026.
# Selective V3 fixed-reservation historical reporting enabled by default.
# No changes to live adapter or original order scheduling.
# Requires the existing NIFTY_Terminal_Workspace/backtest/_engine/ and data/ CSVs.
# PQS V3 research reference 34,906.19 index points on cached original candidates; fresh replay may differ.
# Fixed-schedule shadow reservation policy preserves existing ICT scheduling. 2026 protection threshold selected retrospectively.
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
S7-S10 and refined Type 1 failed-pullback continuation are enabled. Type 2
internal BOS continuation and both open-price pullback entries are disabled.
S9-blocked first pullbacks are tracked virtually for Type 1, without counting virtual PnL.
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

# Post-SMC56 experimental rules. Individual disabled entry types are blocked
# centrally so live and historical replay cannot accidentally re-enable them.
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
                                  enable_open_price_pullback_1=False, enable_open_price_pullback_2=False,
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
                                  enable_internal_bos_continuation=False)
CORE_OPTIONS = StrategyOptions()
EARLY_IFVG_SETUP = 'SMC_NEW_EARLY_IFVG'
OPEN_PRICE_PULLBACK_1 = 'open_price_pullback_1'
OPEN_PRICE_PULLBACK_2 = 'open_price_pullback_2'
OPEN_PRICE_SETUPS = {1: OPEN_PRICE_PULLBACK_1, 2: OPEN_PRICE_PULLBACK_2}
DISABLED_ENTRY_TYPES = ('INTERNAL_BOS_CONTINUATION', OPEN_PRICE_PULLBACK_1, OPEN_PRICE_PULLBACK_2)
_DISABLED_ENTRY_TYPE_SET = frozenset(DISABLED_ENTRY_TYPES)


def enforce_disabled_entry_types(options):
    """Apply the shared live/backtest entry-type block to any supplied options."""
    return replace(options, enable_open_price_pullback_1=False,
                   enable_open_price_pullback_2=False,
                   enable_internal_bos_continuation=False)


def print_disabled_entry_types():
    print('DISABLED ENTRY TYPES | ' + ', '.join(DISABLED_ENTRY_TYPES), flush=True)


def _is_disabled_entry(row):
    return (row.get('setup') in _DISABLED_ENTRY_TYPE_SET or
            row.get('continuation_type') in _DISABLED_ENTRY_TYPE_SET)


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
 def finish(self,t,px,reason):
  result=super().finish(t,px,reason)
  if EXIT_X2_ENABLED and str(reason).startswith('RAPID_REVERSAL'):
   result['_extension_state']=copy.deepcopy({k:v for k,v in self.__dict__.items() if k!='comparison_exit'})
  return result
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
    options=enforce_disabled_entry_types(options)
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
 options=enforce_disabled_entry_types(options)
 rows=[r for r in rows if not _is_disabled_entry(r)]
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
  obj=position_cls(row if row.get('continuation_type') else entry_stop_row(row,data,options),index,mode)
  obj._extension_context=research_context.get((row['entry_time'],row['side'],row['setup']))
  obj._extension_options=options
  return obj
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
    options=enforce_disabled_entry_types(options)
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
    options=enforce_disabled_entry_types(options)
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
    options=enforce_disabled_entry_types(options)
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
    return d,[r for r in apply_f1_f2(d,rows,options) if not _is_disabled_entry(r)]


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
    options=enforce_disabled_entry_types(options)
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
    ('Type 2 internal BOS (disabled)', 'OFF'),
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
           'S7 stagnant pullback','S8 opposing OB extreme','E8 stalled trade BOS','S9 high-vol 15m conflict','S10 continuation range trap','Type 1 failed pullback','Type 2 internal BOS (disabled)')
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
    print_disabled_entry_types()
    print('\nYEARLY\n'+_colored_table(y))
    if not d.empty:
        setup=d.groupby('setup').net.agg(entries='size',wins=lambda x:int((x>0).sum()),losses=lambda x:int((x<0).sum()),net='sum')
        print('\nSETUP\n'+_colored_table(setup))
    if entries:
        trade_view=d.assign(risk_pts=(d.entry-d.sl).abs()) if not d.empty else pd.DataFrame(columns=[*RESULT_COLUMNS,'risk_pts'])
        if 'post_bos_pb2' in trade_view:
            trade_view.loc[trade_view.post_bos_pb2.eq(True),'setup']='CORE_PB2_BOS'
        columns=['date','setup','side','pullback','reference','signal_time','entry_time',
                 'entry','sl','risk_pts','exit_time','exit_price','reason','net','mfe','mae']
        print('\nACTUAL EXECUTED TRADES (ONLY FILLED ENTRIES)')
        _print_trade_table(trade_view,columns)
    if not d.empty:
        if 'ssl_mode' in d.columns:print('Structural SL fills:',int(d.ssl_mode.notna().sum()),flush=True)
        if 'ssl6_switch' in d.columns:print('SSL6 overrides:',int(d.ssl6_switch.eq(True).sum()),flush=True)
    elif entries:
        print('Structural SL fills: 0',flush=True)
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
    print('Type 1 failed pullback enabled | Type 2 internal BOS disabled | CE and PE | S9 virtual failure seed',flush=True)
    print_disabled_entry_types()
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
     # Countertrend protection: loss-only same-direction ICT retry.
     # Use the five completed candles before the signal; no future candles.
     j=i-1;retry_side=entries[i]
     _,_,_,_,_,retry_bos,retry_trend,retry_phase=_score_features(data_map[day],retry_side,j)
     opposing=np.sum(retry_side*(c[j-5:j]-o[j-5:j])<0)
     if not retry_bos and not retry_trend and (opposing==5 or (opposing>=4 and not retry_phase)):continue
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
    source=(pd.read_csv(path,parse_dates=['datetime']) if path.is_file() else
            pd.DataFrame({'datetime':pd.Series(dtype='datetime64[ns]'),**{k:pd.Series(dtype=float) for k in OHLC}}))
    if day_overlay is not None:
        day_overlay=day_overlay.copy()
        day_overlay[OHLC]=day_overlay[OHLC].apply(pd.to_numeric,errors='raise')
        overlay_days=set(day_overlay.datetime.dt.date)
        source=source[~source.datetime.dt.date.isin(overlay_days)]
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
    if not path.is_file():
        path=Path(__file__).parent/'ml_quarterly'/'legacy_ict_backup.joblib'
    if not path.is_file():raise ValueError('ICT model missing; copy your own trained model or run backtest --train-model once')
    try:
        payload=joblib.load(path);model,threshold,n=payload['bundle']
    except Exception as exc:raise ValueError('Cannot load trusted ICT model: '+str(exc)) from exc
    if getattr(model,'n_features_in_',None)!=54 or not np.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError('ICT model is incompatible with the 30301 feature schema')
    return model,float(threshold),int(n)


# ---- PQS V3 | frozen, causal entry scoring for the fixed-schedule research ----
# Models contain only fitted tree values, feature schemas and score cutoffs.
# Historical 2023-24 initial model is in-sample. Every 2025-26 quarter uses
# the preceding 18 months' completed original-stream trades; the final
# HTF override was retrospectively selected using 2026. No order/outcome list.
# A blocked primary fill is a SHADOW reservation: its original exit, booked
# shadow PnL and occupancy remain in the scheduler and ICT feature history.
# Only actual report rows and actual notification actions are suppressed.
_PQS_MODEL_BLOB = 'c-ri}TazTmd8YYaa9t`3KfCLWqM%vXQlyroG&UxawLv7Pg$X3M0I8X=vHkD+KCfq0Wkk9+3hdcCfJCFat12@x!u|8_@E-oxXWxGD-#`27|Ml5#zWMskzyHH`pZ)c}eD?dV{_y8NefinbXFt)u-+lG(fB53-5C8VfZ~v$M^qa50`R>a<e)FAv`|n@;QNMos)p!5#;g8>b^FR3NZ@>7T^K0My@ykDa^@o4|@cVE6lh^tEH@`3XkG{r#zWrwY@!K!{@b6#pn=gO&JO1<MKl1B;|LQmY!GHCW-+ujt|4Kg|j`{QcFE22E!z=iAdI|sc&wuoPcoF~R_A358FLS$$@NymD^+Lk!O2WL9@NzBT?qb62YSQg$(#zGP*Q-glt4Z@}(#zGPyQ@jJtEsn_sV^^6Utgx)UZ&2MsV^^6?_S2g|G)qAJ04A$zrEdP|K)e(?aSfq>*4Ji=H2-At8c#j@SAV`{D(ii{^^f@`1<wtdf?xE$us@#%Rl}3j~{;e_rLnv55N5Ur$772-~YqgU;g5kpTGX$?|$<4Kl}V|Km6lA{p@Fd^OK+cpZem@fBpAA|EHh)`tN`7^Ve_s`@j3=|Du=q_2<9(_1oY5{MVoV^5;MK*@wUR#jn;s^~=xy`SV}?O5gGN;=la-XP^J%S8s3rtAF_Eho67`UqAfqFaGIoe)jm+pa0~SKl^Wf^M^03{_dAQ`T2jjdy!xN@}GYC>wo&?=daiC_ND*&`RD)m;U9kWtMkje{_QXR=JhYx8rm>l{pQOLfBf^;U;o<|zxj_3;iF%T-i5#Y^21L*fBD@%e*W3NK7ICYUwxtd`d7zuk1e*E`%z-8xjcRL^;f_D>QA5j_3<2P3&#<UTv9wn(~tj2FRm~B>Dxbl`SjVJzWwq`w*0^R%kgwPA5SUiKO?s=a>z%BG3E3Wo`SymuTTD-oQl4fj;Qa@+t#P@6rMvGz2=d7A6Z|HPf>q8e?nJx)G%s4#&P7J%geDmb-hx}`pzC|Orz+x?I}HF|4`skbPXkiP)a$XKGD29|IgpS%VzyluBFEuQtG8%zKK8SgY;HnjHT2=m;1y^J(oK4`nsz5>r;IiPvQ0xdc~Y;9Z5fzQ%t(l@LY5sdTQ;cLmzL1r^a93E;Xd450^vK*YjxQ@nZESy?`D>*WJ-Q8!6}ICp!8_wY7MpR#M6R;S=eb^s{;&U0%`~hy0}X)8Fb2>$V0xs`&P%<><QZ977*996Z~{m(zXG2hwdEBbHnv&*1qOCF!~JLw_-9?fEHa8RXkX_9Ja&9I^H~V#|k~_~J8%6tv_HR^HLHZpP`G^j)__m;IJ{^L*$I_b|edqgGvgeT;e}DMx*ZTJ(~KuBGv)+Nh~^UG`BzXvwSY?m0#+%F$ZO`t0o~diA!^b>BuxMfXK7>P7eZBqNuqhoAMKLL6iDsq_$a@3qupZ~Df*evly#Jw?4-XjQM7>gwKWamJvl*V5{p1<Z}mcGaTSW7AEmC6}nhcDwcS`3HR>Jx~1r?^5Qy(8AFQJG3E2jDzJl?iODO`ZzfRU5RdATwROqjK7cP+KWHdh|h(s&#HR;WUYs${lQa>@o3A}(tFgVNK}iK`$*b$1PNW>P&m?N_eFZCYFXXwXRW}_5;(Z`56g9al&mL{iWY>fwvN8~9>ooX72YN5lU(A$_b<Ery6lP`OH^2`T3o5?83y9kkwUDx{#vxxwZ~G?!n^+*tfAIM451fozP#KVt#v)-(%2xa)UaG1T@hFxxn|w#pdGqdAmy|`;?U()Eryhm0)--8)Gc`C1L*I%7D-T8Xm?T1k3Z;vvfJ6JT9mqup7i|RBAuVUmWjSm>skRSKdkEcO+oj(>b>-!+R?R07lB!Uz4mm3qWhz(jJ#2L*5cE;=>*!6^j^2s_x95IG%@kvb(pk~7B8%gp+GT+d_l3T%*U*I*izS?(c;Q_=iAzQ-S`ThdTHI)p?iI_wESFp=cX$xK^tFBY`H!&Us9ykJ<`cj^JeW87E(FIxLmYgb$&KQQ^nPyvx<$)9#SZ-Iy|fH*0@`1ECuZtg+xU^g_s<|;)Wc$j(lj1r=jo4KGF2DY|hdWuRgSm^6kK$Yjfx$Y8el$6uxbJHwqy(jaqcUdZD(7aJp@r|GDx^%jS4#ejsllE^-*fswZ_QP_TovezmBho{o}|%F1?(ds~`CxsL*S^U2s_T-}PuYE%T{eG^A9_y1WrfX;1YPzowXTC6&~tpaCO42V%Tq%I$PP$W>&G>)PdFN=5ANA5-Mp=B|=g}vl;gOWmd<cr$b=aY8EiQcu6gR+90$7W?7>FAaJlb-aFKOXYN$fR+K;>u~XHM9=zvIf10KC2c+(N>9L`B;m>b5mBOSTVGW>RhWj7<8@{1yZfF*2(DZ1CwH9*2aiR>lEL$_c!4zziiF<UX@D>q+lU%nl9IGx$Pu>f~2RUqqVUNivF`qqoSUK7H`q*)uHzk$$WLPmP0vX(o)l^y(~*zTU5%bTdj;~_>hgyku4Q;jA;EFI(9CrQrS2;kS<AEK>KPH3Zr6%zD1cz=(;G~7JowB|3hi0o@&zOt*2Ev4`OW)9bLLJS{v&;B<pcB?G|MW%9D>p+UX-u_gDK(3%KjHtk2X|`v{zPQO|bNwtTxrtkSKEI!Z6W=;N{P;55~O)Lqp<RNoQ$j^4?vx<ZMze2uF^Mu)&L<0;F%zbEu57&W~bafa-<Zw><G1q!-KRFuy=9`JMB>Y0%r>dINzH9c`$YP~2cnZ-rZ6_s1;dpj57AZylZ>$wFz3?i9+ss^1nktd)suihtk^Eub3FAv=m1uI47#oZ``Muj?ko3g8!lj#BiA5+1cyIdbapVpQhrE)H9dHv>CEuf&~sXe2}7j$D<Uxo~2+^ip!jXmq+*GUlk!L)Yu#DngIf)eNTjDK%?xhke;eaFEADREsmDQ0Pf>)0CEIbYeVy<L6#_5dQ~Vp2I2sSkSaZPKZsKPc<b6Ck>t%3J<Q^_rrp(w;)4!3R@ussC3(Lo3==;ZojeQ|feWsz!o}n6dm+m28OGT0v8hVHG^s;99b(38OO@t+K%y?@85>-o6q6wf62yTs<wl-r+h|;jy^HO~m`5lS?JBR?4};)#0O5qX&X!+e8TEP(3SS)yGlZpa{I$kV?ap(Q@ncy*h>zcllwWly33MuMe?KPgVz&?!}>Fa+P__(<Ko=lzQuY)$zVsg?bGIOdW7kIr>ojTt1(do)(o>R3}p??DI_*Lg72Hs+H;<$~|{WZ=R4vd6V*MWhjHTMtD0QNsEYsSzlKa)SB1T(5-NU*F`8t@j3J4itsheC^t#u!wSs0ODf!Sg7Qg~XG9$jy^>exQJ>de>O5%{RiGKNYz@Rlny=Sa#T`OQbz6SayAw|p50OnTU$t&pTP919B!pH=OIlZLl`Zw2D3C(d*{JaHl!vk<-69nik)5GvFj%AE_5LZ!>j-Wnn#$6-Fy#`@s<1lYRDVk=h<$LprB}TwZSGnWqg4X#x}Z@pH&o9l0qmotwpm$`B0lN>BabUwa8__orIYlx+KfsaA8KCJyNdLx&9!TE?aP`%QAindVO8jp9qZMv6GkzrI}qs{81FxP^{EEkyo0h^v2&&$I`COFWXVM(e>*i-D8N)u=`m=}Y1KUi9!~ekqv(DR1@9XxG$12w5Un~g{<=Iyl+F~wy_OyKWtZw!g(+%hT55}9pFKhIP$$1uxK6t=k2-CsLeZ^<bnqB2$({C!;%KBK)o0VQn=K}7ZJpA(o}Trt@qWSaM)bG>nH7DogTUo2qIj*%rA^5}uFpId-QDunkvmv)s>GFSZt5!sAW}H34l>JS##NR4XnkojR2}TAb6=&X9`Hd`twc~CoP*?f@Z31E4#JHR(@XHvUKwuH=+Ny)TF1W7>4<78Dm>&m#$O)#crLn|Iyr)lfbzc3$3D}F*E*o=iSLYj3O+Q5wDXl7#`R{_$<M#_a2v1i6326AP3e%OD%Mj8cSVP{vc4Dtd065=STA2au&P_Hd|Riwj*DfXs5(!loU&F$g-(lIADgxgr?zuPDz5%kB`FP19>H@|uvW+=OPZMu=aKH<U|9#}0P!sipz2k5ttUcy*=IsH++5+!wY6#do=@UP_Q_JyKYHC*m-(Ppj817qRNAt+ZPvGnT0LvMiY{IcYkjCkZB?Z)<zRXDP3%)ak`=^N_hpj$%`yzPye!c!;VEeOI{mvZe%T}{xb)n~!1JcPsWqULrNgt+QC+9fZ>w&0uDUK?8LqCeQ70|ym8cb@6NZ+#7It2rVC8=2u-bJhD$FSZ)~A}yJ|+md!GTVsb^{0WUD$H27MVq8y}IanNrRN?yW!mLD?f%XI)St(lCFHYUr5jt`gK;b;#f9)E_baa<(OH~pW74qH4+}=FWJ4sG&V~>PhMLhDGDF7_Et?lrFD%?m<o3-DFSK=&yT0As!Se%ZZC)QCOOf~<i%9JB{w_Q7Zo@lgWH9%?|aNM@{#LmgJwc-y@tM~;!V#WD|J=!kn+1ipAz9l?oP3i<0dgnx5VsLri?*DHYr*w(NPJRXOgP~R*B&7C*slN+d=;lu(WcUQhQFgFvhO#&z{vOhU@fSPQVmSi!;Mcowy2n$8f;b2F)~(6!-W+m5j8=^hG|>IqE58(;ZV-Oe`-2z4BC^X=<s2RvM&SL*>PJ#p$>u+7)_L9I=ZFVGG8l8>!%=V35}%&ih%LH@HGJr$VFV%4O3f)H~91Q*>0ZvtC-vH?#%^ucJr5DRz99$Q}!ede>`N&W26_kFJ`F*Fknr#&Ul%bkj;#Oi2nv)K>RpQ@T$kNgHQv846wZr%0Dmg>K<68p^&@_}({NeD8Ew1aUn^h6iccrs6nf9~C94s>k{|5Cx*FZXNZv9#O82`6_f(GUx!0oOt;z!p-@#PFoe@%~jMoCD5X6O2M7ZF(^&s_wiXj>0_WVk)7c!-o<8}56(84$E@*|9*(ZlxG`$c$5xK|(AqmF`8m)CdwrLCHQi_0Z3+Wn-Q!e+8%bic?Hcu@OA@VpdbEluiWWzF9PRR)Xo>5gFk)U7`%IFw!?+0Dfc~))chTZGFF;1!97sSIMqi(}x)-E$TBG_mws)Pl3JywP^${3U=$u=fxPA(W))-arNbfmul^t{?ss{t+SjTNp(`cS*XS42D#l+sXP?eba4?hR3U!BoZkq<zG_EMX=$kMB`a~0x3rt37Z3lwQ82WTy6H^;kvGtb4q0DWwQQ8rpwr)TtEI&%X3z`BA0ERvf;sB*_NW2pX`#x5tZ;(<0}zD2=se^?h<&5Rfd^MPd))UsxvqEz|NCt0uW#K`&}kEAefo4%jNeU(ZkQS5!fF|7AcFik4Pwaw|E?vCNRsj2p~KBN|*)_0~5+8)IH?jSytQH6t66k&Paupvyno=J)_jS|BhvZLOfhdy)lX{EbFhwjpgVMMMxmu!6W*4sL)D#|EKu!*#v`{rQ)q~J3t8>q*!0hpD2f*goU=c#~JM=KjGD3?$e)&0(SUE8n=?)FaC_iHaF71gxc*R{?4N_5()<3tayk>*j|ENhU=C-Nz(^r7#DC=LdZskSGG>jPPdAepYdK}Gw~-`{_U<l)1SK#xCaVZLMf0gOs}h)JiyR$WI;omoswdyO7mw(<S*58VXH!A1!O7HNIkDnq40^&e>0tV2j>I+;}Dax@P57e0N6XiOmDpaL%!aEs29sM5SJV$vxTX4g;E=%8v(OyyJ_-DiQmo(A$wDSe<n%{JtC;4><j)I#f^PEKdD-%5FRVs9w*pv0etm9CG*Jx^SP#6u^Vyijk$>@;_6mvvauRmMs~NGFR@#^n(T)JTPh5=QOfxL#BWY>mzn5Uvi^ZMpBXY5E{aX@!EL`^#fsAz4tK(^4oPW41A{+{Zw&GNrtUiAnGKV&p!_2priuDwR`{t1pvf3NW3-dP*cgOSDH+pwZsZ#sLgOJ7rNbTn=L0D#en(v{403T^9|f5?IgR06V4oqVK3HXn~Ri<xQ@)L9X=l6g`L0r)Oe(`}JWBsuW}07RtF4Z|jzRS_NRE+^QV)0fLparC3!=tC<h4hq{4{$%L_~ZcodIU4beM<D2H9UN7dx_^b1VJ@?({W$3E3PxX2Vw|_CvFZS7(sq{{@;wNek&{t;{N7}ya5(=rqRr?nb7O+ICG*9Pgk4I<hpa`c(%k=bFNibnfsd3jaX*@zX4V~P}RzN)T^2g@xDCDr2xHg53v`$}{;q|5iwz%!`u287lv*>~wb7b9+mmXwyT-8#f;=Im*m3e710#V`(!@7Ny2X!-$5l*uZW+l^n%8-I{l#O;;c1Cj+w<m~uOf;4ShvGnEeA-pR(NWCvw7Uaaxm_^GR&<;;eN&F>3WFvMd$9mo>YGGT+p#moRHe+g=!aFo`7SNd3fIOqE{2+@7+&fc=O83BRSy@CALC9vI91O2zA=`$RRQ>_+(nTQkWXErK#y+xhZZ0OS&iqJWVr>RIjI4C$)rIWQMdRBnC7z{Nh1H$-qRyZ+Qs$OD!PSQhXDPYKAPTOEMu(>22Se$x_~D4vbYYq4V}Zev319;xV~$+cuj&J=)6AA+jRr+poTpFlokLJMVb5r<S4<&;2?C1S)5*x=X`;woE{q&M3LlE9BeXm5a`LsHn^_9;-S4xjOv_jd9JdebjvDxJ1}2aKViUns>vEN+fV8Pf)gmJhM7)Redc)@@IwIGc;G>Y&r>|-K4k7`7%fRRq0g?=Ge=J4cu;y@DZ@@P5JjA<Ly#Gd*2S^T-$1vJkkU)m@7v4cR-v9rN_DEZ^ZB+yfs=#KRH~e5uL5h`)G6mB%D7l>#`vEm@p3PLz0&#uSgT)hS_AwNnP~(4#SxR%5UtB0%;;9vb<_$lR*!0)Q$S+*b7cUg-T9CUChgD6fDYVL+aObtmk4`M1&QL_I)xjGJ39Jw+rVDt4Z_fka7E|{%%ZK&qfA={_yALtd>zm%3XwZ*M~pt2l~XC()V}7+{h8cu-2R#1mv+MRF{{!xQ6{IFzIlfdJBt!qol;cQ;WC0NT9GX@;t}YSP}TrFDgeDK$T@OoP%3(|^k!5!Ck63xt#`GXp;tr>#~lxYtdJPfdwPVix$mM7lt5;KYa+XPS@&>kB2!(?z;ZcxSuPEzB1e7A>lUUG4jn*_DYOIExUqxHF#HS4J<N&DaSMH~&uXym8_ASTt@r{uB8qEU_8Ttk0b(B<X$#}s$P{x8O(!#?cBHGZ!FVg5)g|Z|vM&{`c7UtkQkGX_MnylnTvi>>9!Dc;F&(62giRmC-QM|6376AXSyyt-r&BMayqu!aXaG<H#*2dY*2dQ=jlhR9b$z;PvUmY8DhE5znTh0fYuExLH*-O`GG+7$ZK_DflUL+p>c88Ty7e?Vfu=C;S`D#GnW)8sE(Imy(sXx}MBM%f{nGAJYBIpdbUjXem`$S??59==SZ#{9b%$S<4kk+{En}kevGX^cI!pr)Fkt%#TzpldDH7|Pg{cFS$_>Xkox4LEIFzWs*Y^U8(2Y)IUDj|QH2~C=WNsJTRQ0KD9n1tHCmDUVaNnD!gTir1QbM-yl=V~3?gLZeH-n>};(2bWdlV8#`$z{XjV+)$-DPb|0iw<bWlaG9qt;x~)pcW709b0#<wqE*a!+<^Ewl(W6A98V&UcO{Z-U;Ri_g~ku3T20YTi$co90!f%Su$F<DWLrIT{SQqvR)G&SpDW&q=X@ZULVo=PT4D(G=4MJV@_y*f2&C=MLE^2>V*&x*GtisDhs$BUy9flt3JvQB$J#pC{xtfwrWY)PtaYe^_|t?|CLd5!BYKFCbvB<Nztwo_;9C;BG|5H4?kED3qFj<e2juXkg}y(L~J;^+p0L#~lK0d#t7zh0=!6mkv(YUTn1TTrR`508}C#&_y$iyyZR{lz7FtpEgfhLV6F6-Qg?d3GkYopF;W&L0`dJ7+3yUAk|XN(CK?Zb6lsn=N6xi7zzyb9p@rp`!?cHYQiuV+-Dp!vwJ;Q=+*)@W=+%X`xxZ;E~LR4Owf}Q+UmOQWXHo%GoI|&rG6?)0h8#sXOyxA-;=9>bqvv=WvtV~p$E?n(NY~Td`gj_O`x+-DFEHi*4B|S-gnHjkP6v605V#$H%NMd%mE1A*so)<J?`SGP9?5j&{@}#-832UYcfeOSNZ;~+o1TXr*}Jpzyj7zBQe~_g!SzRJYXX-l2>V|XWf>mGk9}~9v#$5O8atH8kwmT5NLW94G4=?#xuLXi%3h1Cd7r^k?6~E+jJ17x;*`6pP7tmC=Mr2Jiw~z*6D2qq$nk&534YFWvEUKG~_qPPyiW9ONVlxe)PB=n|q7^cu|Y6ZNOOm9JDa?FJ0gr;TqID8BFKk%0D#cyW5)Z18F`%7Gm!9j-1bob6sa9&DVLhih$a-%13D<D21oj;CNg~RCURELR2<S`5rY)V<NM#NMj9!TBV8iZJ2|}dxq(y)yItO7L8aq6h2xp6|`%=JBjD*Q%z%VAU(^v-0J#ak3Q%l1L$6H+O>{gohp!Z?-G5MpalgVdHw^*?*wxWCWz1#r2hqub=B|CCkDZoib>OP152g)G|~%_<FTRrX-DXNxJUG6j#rjCBhD+*G{WTtrKX#v17V#Z&~5`%sq5Fhi?Mw|;s^YvTf;!Hh*|t5^}8SRg4fmlApy|p(|&zd=0{)v-qpNldw);nr@z+!l)`{;?i&OmUsGAbp`yDtUI<gorwx-)9dZ4>%i<(Uw?!wHK3`Q<k~ZxFzyn&w04a66?Vd(}dleONGbq(1fIl)#*H+A&_B5HywN&jB6o=@CHsvu3!V!<A(+Shrn$}zsZ2*pO8sr1q*_v>qXQ}Ta2Qaezy~!Y%aMJ?kl&tI4Aaj515a{390wsLP%q=_BQoL7nrqi{(4|qT)LT5NwW70+*rjo7aatAf={4gk?ADr8|ToBUp*wB?Tm93CEdbuF}h$}ssE5>F^%ZEGqY<vOJs4SDY0Fy2X>Xd5X!EEOo0F~PgeLpBGve2+Ruk^vSuy2H)yqmh{J{^Z^1rSAXS$1|#U1016^Og0WZ$b@TYjB`wDnDs5sv3TQ8YI&7q}xRr)~-;40sh_dy#vU>a>2|QVuSdqmwiO9&F=!Rr46DtQy7S=KH#m1!}wiAn^K?L+Yc>8?wUwl<u<t843E5}Tf3umB}&QqCn^+1x<C(@{L?_z$}N4P%|aIuT+G2(KsP9E!kA8)(cPU;GSlm(f;bBtXg`z#fexilN`7i^mzS1Vh&(4fi4xB825^${V30gm`#0(_b*~nhe!%UUk?Te703C-+B&2(zaJIn$g9Tt~Q=%TnlH=Q{%NUB0GAr$#6kqgH0v$V@elY0IxEG^IOlZ_8dQi=JwjF4EX!9vPL<g|*YV3xXD{Sz1+OB;!D<iEo-C)RL>oCt89T=x8ll2Tav&*uF|5{($37q*sgOUK1q63MW*#&$HX?-pzC4-*%mH9)o8i0q=5JJKx-W3e6{OEInl8jy`I~sa@D>76r(%Dq$>Q+)+6U*L0qH}QyQ>tp+&lq-~7`<1bJ)nEqcH;o;8mdnhD~jODN<=AV*3x%n2u^cm4IqO!8*2b770wDTA!a{!T{{Dx4R@*~Fbv(ICS{3-1U1_ff+*+{V<jF!Mvy^=DBD>-9r}aLkY0G8&j6(|9&0U=z=XXJwHa^CWAJz;A%xqe4=@yV9>A!8Hv`BX1}ynlYr-G~63}-l@MUuOfw|#*c?{8kk%KX{l&l5?H7b4Jx)q-7<tWy>65dg>QV2`>i8$N2WRuy;iCO*SWY(r()<YRi8|8@^392Xw*eZ>1W-)i=@tp2MPB&vyhveW#x&dS={=m9WXzQ};r9x&tRge>?s9Uu4@+~xl9G;Xo>4G+(5<ZPW_5eN;#;!_?=>LH6DYdVPVg#FfS1KI-!WMOC%d{E>u$-jbSuXJqbg;>iohDJgX*TFO=p<NAL|N&$E>0**lPPw9XFZmcG+)mgsyr~@7Mrw}K?21*km4FQfRMuobp~8aWw)#Go_KtJCM)^TNux#J{##*Xgl7ia;7|aoAVGDhjUgc$$^!kR*R?ba$Bl}WLwj8RwoOZqnnOE)wWKgv!0*Rrts1CpG~lQn%6S3;zzeQ~KJfqry&f>=Bvs5)kTB_S!>>H|3bnNv?gJxBNOjZ=yZyupaajNZU8$eSRPC+#LrS6>!xHwtLg-}*%($9dM+b3WfY&G7W=#BA23}N3ekfOTmQ4DY>ydTm+SA$yQ(vE;ueH*UB?_?aP_;;#HhpwR35Q1zZ4=}RV2jQ)JsQ>ZJzbj4slu#G#aci0so`NNvJ=$UIk~$>qdWdOkAfR>>Cy1b$m_6)@)EL_*hCTapaNd(rA0GSx#G>Ol=XZ7qZvV5Ha~s`x{N;C+-wCExLJm})AWuyp+ukAt)Tc!2U#J9+4)dnaODQmR?_EzGhe80bSH|BuDe@tK9G^Q0h^=;U#Sk36{^<!pcz0PI??ZPJcCWF52{xn+?IzW*WK$w)g)?rjLpzbrA9}HB^Zy9)`K}ubU=f7^`)7W#=;4JmV+W|s*e>iI&Og3hH@#6+;xTC2*)G4ogTg)hLG>)!91G4($rl~#XE5@MC%+*S|HH3&kK*HHgr=c_zG?#tPvEAJIjI7cHB<gG)^B+7A!t>o4%iLSb_RR*{UMLATM4I-!H|lzE{h$gXM!ZvhL?v>j|_o*v$2$R+Vq0eRvR&>q{WjOU}F|z@Kt-yAPyD_JL2;cbJAX`6tLJ>hb7vQ1G#?kMr22(OFh$n~K>cHzh88>`MPE)3g{|!i5W`M=-MGc^Ze<SnGu#X@xXoVzrj_6HBm_c*AaOz`B7+dkr5}`#Ea;fmKMqFG95J=#j#Xu@K3+1}S&+%`p@lwHpo6^Z+LYH)8JhOr%TG$nMbI8|y9s#IS>&F2Jf1MqAG~Q38V^jLaP;^s+oS4S}hc>BJL9op7#iV~0q2n1|JSDodC%lqzyi+UB}BE)SHPla~(UC83C(N5HfQYtc2JXxhRW138&;0P-MXDJn1k)ux}TPfshlmVH=g3fWr3#rV(1mioM8bXO~_XhmeiV<sdGrHqiO@ki)oTq_S=S!WI+DUb@+a3ZZCcqRk=5N6%yh4-)j@6%`h&!4~e_D^4a`yCS7y0_*33OljwABDDm6xz1X_P1Yt{gao=`|zLNebB>3i~YkNfAgpL=s)OsZ_ob2{I0ne^rj#5!+r)|{8rcg-F#+W{M&aQUY^^3e)IK*-+lYVZ~TXU`}WH({$pN}|NOfzzWVyh-+u64zdT7^G2Ojlx_iZR|BC7Iis|}_>FyQl-7D6+SFHE1STC<wudg^C<Cp*b)$hOj@TYIT{KIeG{^<MizgxBZ|M>OaefY)S+;qKPzV%JN{HMSE@QYu6e)_ZC^B4d8`7i(5kHY8wKM9|6PFop_P~Gm8&+}}3XL@3E+upR#fA_`L->t;YqkH{SSWFd?PAve;cZpwyaeFvj*6ABzRGZ<Ta})3%=LqEBQ-Z)LeUJ?UT4Frlx1pPrfl`A;iR~(vWHx$*x2Uu%uUi(%(L2;005~bG1*XYy5R3+A18ro=t%VMh*TV4h6hb~{3uTy)f>t(4ZtI+j5vB^?(hl&s>oG9X+S*EW8=0mfgb*`e?;yqebIBM~Jc20f<osc*3pwQ<K(?87_RKsuxsBuTjcyw1yWr+7e1QsJ6nRf55%fTY0eY0?%?eu;b)N^iKu1ujOuAIuG$Hv+6m+URqWkhI3|nI)%Kbe+5bjEIdPW8)9`s@jLjufpUnI3=G1`DK6h+*V*KV<{6!<U1mZEE<H*s??b|mc;J(go#L<ffZs28U}J14E>wI~l!E<mgkIunoo8R11bJLc)56nU0MqPq^0oaNY4DNFquSmT4%Vn$rHyllxh_-i@~ogqxShYu_3%>hb0Y%aDWKhkw^pfC>l3N%vBU~N#`v9N^P?}^LF1{@~c+>GqdW`G5O9r#&i7TK7jhF7Tey{HhNa24%V&E4TE6V#mo>pcQBG}FVZB{EA8A=YPm08e0T0IpJt#F1dz_^0imEZigc&ARLHQJJ+fO>y55+SqX;C#zlrr|iIkK*2fUX)`J077&d!O=vBTgqHOINR%wUUm_mxSOnk?@N{v7!DOi^)kahe{rR1&6yu<9u)`GL*4n?35gJW?#LyMIW`}{Am4&2`R**g(SK)nYaxpvZsx`p`(U?UXk*26tCUdzy72@6mF9W)Pbj=X~VL%4ngmbIv7IKSJkB^HeA!zGXJOhA#Qa05Z6kVizXdI5^2W6)ZWZ(w{U^b~$MOCKHSxuwRQ#_FbJTGVjP|702G&hvbZn*%2D8NdFWmB`zs8Lk(>m1wR;5))yMK{pQG!V)mza!isPk}~R!3tnE5rf$oDfc^FlTEk-<e>N0NfY!q8Lzx2+y$%uLeEt^i)pP-Y-&}dSxv4I-n9;O!?oaOL=>|>6ex<jG6@7Dy|x4q`yy4S%>(!ng%GqQUJl|rb^-EQmxGuI`%&qbqZ3-U`dlbG(#YYUU+O+&*l6|)(4!cZ_y&~5tb|Td1ts=CRsk!)tO98>;PY!r4Udgp)2ODXE+aWQji}YxvtzpsSK$v_Zc9d7Ya_>ZM88%LkmQI{lxxuDzCZdYO=4uE)sS^RmYRA2UfAq2(Ei(rW1>t19hPKtM=*ll0a+3v6#~`oi+%`BfYOLeaTIRe75$*_qe)K_1vdBh$37Iwh7o?Wk2k;s_s5|kCkDsskEsi)K&13(5B<O`FF+k4(lrYJ;LA1k1yJ#^C8m3LLaa~I4r!EC-=Q;Zn7@I%4D4?laVwCN(+qtyblvkN==RGA9DrmEhHO9(m<N83_YDd_ma0Owg$Jy+nSD}F5d;UFqj<cWSa|_8@&;swRBMfV55)Y2{tzx9b#sFdv>>bMDB|X|xNu<9QkV@WE3&8p>>_wbEWd$JG~zmEb#(g0k(O|S3jnUvDhnvv>8A#`HQL<gQ4E4ihjE8)eXk28c-(sEvpdTO-*brsaVo$3Iv&J802LcFodG{=#&Lblr6@`Cw3br`1YUKPfSEtgH{ea4(V%CmqL_<=M}5fsNEZuo{NOA5Miv{;Q)Cyw(LT~vm?li`7~NT<$JkxXEAh?_$3(w?4g@79%~maj=W;rCF-Jf{t#WJ}o8%#)_t_1=wQkyml7?JuHD(zy_xsLW=J$suWR;QLQmf;z>V;~GjQ5fr9B{D*WJo)Se%XD*Lz%<ayNL{h*sOdV`>)1Zm-_%XMV%}O3sQ-1^upBTTu4$G0Xk^HO0%y%S#QsA7?%e`I;65XWw|^cq_|F@GBz_SMy4qIDpDvErTmcZAv43)IT)SRuptC7CL%Ydn%U{qWIN5E)<mLl<o6%6I<#E1o9zn<za4OOATl?G3OWyX)~Cq}B^O3Zn9BryeQJI34e6gCy`oz&QoSngLjs}vZZIu3FfD>74B0eMxyw7E^QHL=gKxH>Rl>nXi%R<x>4x_mwPY6bUno-nd+yKLH{>c@9EH(?gMzIEmT^9P*bO>76kBv8^#^%|Ogu*?3$^djRwH|ImIPliz|V&w5fI7KG1!bIv6$wy=p9x7?rb#_RX2zRI1Uv_iNyD8z@+9kHZTA<B5c_4jE$-RBd9Ir{IL_)+H3d)WJ<CY;+Y~4r;`9xi`BrHizn_>4yI*#qMz<yV60yh=LcH+HB5XdRI^0p32K9J?VV8O%$pmzZ^Y~f>xh@tOW`mqf&mraf<#p41Dm6y0I0==rh~Q`JmqG}?~-eb(rW}MW4E+2fxpb&DqLS=K$Ik0WHLb>!1MyxP(e$rDekDUY9WH&uj|tm02Lim+oJ$5pKYE-DGoxH3%l4bnWF^m>X<*+HcV1X7SWn?VX^Xr^xK;div@=<5<K4g9G#w9Om!;tU*>@YEYUz{s)M9kvv=THp~e!672~$3hkP@~IwKzxD;P<`=VIJljc|*=kUI&F86kY|D>Jmx=}=ytI$9_jySWTt9PtD?pc{xL_{ji>g3c?N@XbUHlwE*o!y`ZJh;nb%HOU0-1<-Gwjo1k57*<?%gc}zHYUG$yTcXLNWCB07JS~ruqJq#p5R4m_^@nH|VmkIqYMakMebm92AvX$Pe%;l-9KfSz>%9aAtgV;Qu&*Ca=2-JWjmk$?0d(=B`sLImpoxJZDc!&fx{tzykTg(jVXp8>OSvCMEA$qlmMy-z<~hPLV8|X2Um4pNXeN$c45$@r_NK~u@*)ANLce7M^3TW_MBAC!KL-lw;T434YO3y^C1qMzDsgFTQRqOY&U98e=RvPP5RZ0IMN8o%eMv#mXbQ9XwA5*`2Gev^d{q=>ptPPbufv5G#zl-~^13T}KwzdgMT$iA+y)V3N)|f<Q_y11(713BI-SOe^N2^5JS0)z=frdu1kEu9BlH4KYQeq(Ws1BEG>4w5`#LoF?*2(vVXkE5CGy8^x%Zs_g*o`y7Ex)f8HctC?dfhY#hnzWZbyKyfmK@BO^4{06|#Kvkz)GGJAa7fSIhR~0UzNODfp;`u3|Ot<%$NQ3j*~_CmOJpw(jpYbBfV;<J;G8FkDex(CXHZVy^ejNgx=g3p$o0UBuk9$@=P9$q6?Fgt|zvIppV0p_NK9Sggj2<Ze4J8ZrSr4ruzS29c4QX`j6}(Qwl31z~-jfH2Xp1umXXZOK`Q&VG2v(C2B|rCEYwMgj&2;7uvlW4hzvhHNjA;(h0ji}0_t{3uPz&f&SCOXf4FSmJ8!_Bt#bMav<TO<I6VJkp?GW2xeP*twioc>wvr1mY(HsP-9@HU)%^>tu%0Wew6=P6r5QH0NsHNbN*)*W6!i8y8rp)(TIyJ<W)xzvo!?bVDayror5MdEc?jq{xgc@M85{r!qXj1Zon|)3j+hl8fP;mhosBqrC4_M%1l?&qAuO?IfU~VpoSH)jk_iA+sCuRwUBsUaZb#MswU|OD%x+%G3Fc%?LBV7UK_CShsAL<0GE37Dk4?l2P_eG^@9ku+xgPfQ47k$PB~6omBeGK(j|{cG5t7r0LI-`>=%}0-*ZFMqdrPAAt18Kak~&OHEv@(5I(_a#~$yR<tyA{3|(uGFD5uH7^b7%S4`vnEIJ2pUB3Fxr91h;!Tgg61c(ZGVIjtIl~VC#{#tuFxZY=0D-v8n|9|M>&Z>DXo?Nw!3sb@ZU~wgER1e6`09Rv%A#9gdK~)EG2QYraQ7V%j7s>6;TrXVotmHy*aT>;^oaB*R=KqG1|@S_sncD-2PotoxFB{YjvEybZ38pAT|XUbZ{lb|gk}E+?BV(e=^;4#>H^vw%J*c4HnKvCODP*Yv?W%PKnwjH{>eZQf0G{G>$JjpL&?+<=3yhUX@wfhvM_cXiT&*`ie*r`O=i%ZxI{!IWSlPp>_2DelQwXFMiV5u{fj|eych2OD+8oEq!4{xv*g<hB}{KP<0-Mq)uP?<2TZd{+a6+(IIL5%u-NL_SufGV&xnD5IvC3W#5q+(?v!gRw`m+&By>ZeEtLK+jU)f14THvST`^Sb$y$*IDJYpOHCw0lCYyIyU@%^VoEA;OexH$$L{TY0uZr6y;XP?Cq2g<c7=~+MDy@8<Kp_|%M9U_Lp>Ns<s&{}HkaHuJXh=PsM?2+!%%UJW7bYA8Uf%#c2q+s@Hx3rM=ou~O<(9|WxIzL%hH|X+u%Jk{SyJ+u!t8WF2BcAvAYRr>_`|in0`H;U&4h)GYBD_oAG8$ArM~dyc_w)xpOAAwLdeJ}+PTzLSZ-HnYY+Nyfk7WrX}Gv?qfN^pZ=p66(Kcy7#F7_f3P@CCqaKI*A5Jrg>Uit|po0!xH=S&O0Zxw(NAXmbM^Pt24quv!6i$9LqJovSZbvaNCGI53A<g60dK#4Xng8R9m6N52nbVHsE+Rmmd~OQDbFO)6^1_u^>v?sD7+4-Tr40xlx0He(_Ly4xPpwULWP1OUVT>s9SsXpt4~1IK4mxcu9URfPS8xG;m+?%Q1u^540j3h(Lby=!GE6sky=JZq7t!(A27$<F(2fbmgDUHRB?mnQ=I^P7U1fn*GTf4mi@|bCR3Jqmf`VhS0$!LjLR@cvJ<g2tI+Q~k8LUfzYB_q`>FrTZApag>cwd|FWSNtx&};K_yKRU}E{nQdR)clUmQ_Q#xL~Gf3<uasU(TDdA)m1&9##;JAdYK?Z3>5rUt)~r`V~`wHuDozs5qN;=%|Cakf~PqV$^2WT}t16ajdgZHov&bxPjXp-Sn+8T~(pEg739|InSh|bPJAm-~>B-D9f+~sZNMZ4;tPs(-N5YVQf5IQJsRgq{BG2v97<Xa~5bjuw>uYC?tSG%^_4%I4?sg;8ToBn9<g}RWmHNWV^U?jAU#!aN}wqiz+YZPHT<E$+tC)jW7vRBig^@-Zi3GlT4Wc%=K~GT+9xckyC&%{3;jgP7Wr!%)x=K8(<typ4*SuxkAS}QNh(V!`45Vdojx$)NS9v{u%6K!>o==^edK{1Yns=mRy1hSl@coJUa-38`Q$M*Y{=8R;I3W#H$Oi#sozj$b}pT7*QuZj7i+kA^~l1#>cua8q+0S$>zWiq1`|w#7k}82(SsF{AE(iY!>FYl6#ffX?+mul)?h<U`SMtn05v!w8)1K<aj+aepo3&O^Tfm6MAgtW{5zLL62FtZy+2Q&YFgLT8`rxumXZZ;fA@e_K{Boz}4;SZHIs$3O}d>5h|Y26nZEeZ^?W};BTkH*)wzIx#(*2v;nPh%tfRw2DTo@CYfUfbsQE|uuGC-b8t0)Cc8c=?g8ia3_TCt9IQm*jxX&oEM7xLud)`o)LEPQekd=)iTgG?zE@6fUiT;jx2n8s?qLM005QWYJzn|CZ`lf(Yl+zcI$R}fSnM=ZiV=Y9u;omPS3nzc3bgn2L{4i9rD_Bcj-zc*3x0&aJ4@PodA=(vBuj;sQ0Q~5y+{}$Ho%rB3NfMDwE0g;a;mr8fjW{;rt+epe3f<`wr>I#qzq;0E{yM`9%utZ4Se6#ALeB^X;nt7xW$~5<2)E`2Ge8Fz1FZFbTTP2Xc_0c)&*p;8#+GsX%K3@e=gz)qmAtWx*_=X($Ug7<FrN^5N7K`M}`1rkxgfuJLj5#Ry%YTM*7E6NDP@fTCkiaaN{Qkl=e5WZETtdruAx|O;3y&nj#&;r49apehm5oG*9zKz**m?T+@++!dZpcL%mTl8gp`-U~H3ZVb^=*8sNv^sX_jr8hD$>s4mHX4M~k#^Gdw0jcGoTiXqMglV*9qfWfgZOCD$v_FJet?0^UW-8tb|Mg(n6#sY}!Gj&*|Z3u4zJVe8(C~rW7dm1PxC)3^=q^D;UFJwrOsw;Ddv>66gOUP13LXrt<)jNp!3<~jE*DCnvfbLFxwnS>VW>J#3dga5^ZH55krP^#yQv;9~QkkL!{FN3xnd)3O+4mr|jf)ok-j&)>2j$pFyV7^Xm>MgSxEqjY@efS=aH?Q>GiC@pOAR0!7dRvFIzah%LT)1CHk={RUNBn!4L*Y)jfHjae+LY-n_``u6hQ>kYP-t-l;9@Ugm^l_7)k*Vj!Ksxi6S)mIxV5?wwwh-N-Gk5N*WF~mYGUVL>y69vwBm`=O}3{%1Sqsk=+LGlo)2=$VX+n;gnB(1>|i!2gqx83@dZniXFM|gpx*n4s%Ww-3DpxK|6#nn(eaERG2M&6Ig25s{iQTKzC5QPtWK>fRzGAGA!78X;UM*r=SPg8A-b}OHTLOZquY(Krh!4xccy<q6lM#y{pr1Sa)D2qYOC@Q~KVAp~-$8BTNnC^-e0-#7uiU^G()HM&12<s%VrZQhMLCj<v%uw$XKX>7GGTggi<&9haK3rXfds;=|zV2m+$r-YC)~V!Fb)R<7eZnh$6(;QO{RNtsA5G-;TSV8XbRRbXOY2bCWJ82I)EKyt1dY#s>9FF#C&87JFqj^b}8rDwHjUOv#(P0QglTG04lkyrPe-V37Ps&$2k0EV5##F#@IQtFgz{L9Z|I)ngQ$z-)3-*+fCBo&d$qw;68@~%S}pU?(oHJ3%vbt^+%m~|B9pm3CzGZ}?;lCeVc?UyqdHEWtxus_O1$0(bxiHSnBVsE-hsbq6!D6tQmA5Mic!k&nF;Z02`wmFvY2_&N-F^DxU0ab-YwhoAd$(hQ^r#f5G@xWZ#FdRO|qtq~hE{v=YG>R)_5@^QU87)R&_*m6(G$~;P2*|LB4|e7YPg804_RYiDu}Ew_8|_R3OlVUm>sYpsC-bkX9qSJ~mbpFIK;UYD=l!{Sr;cv+1fuHMJ_kzKwg>Y`%#)%U+6qCc+eykDK{|+-86a$0%hd+H0<Pz9sP4b5da?-0)7h<biRM6Kfy}M<$Xp#c=HghzC660-Fo0XIrvw6T@e(D?JxGmQ5clC@t=U$YKO^Q1Y=2W=Fe3o#W=W^AG3#`H`9RDarbb-*y})NhLEc9ckp0b(f5{Q?*=#^e8Z+Xs)*Ytdshg;f4UZvjOv(_(YVLk>LVp5|!JS*k{lOL>%PJZ8CfW^fc0MvXIV1a>=rU%u7Seji5#9VDjDjf{n;FL`3c@jKbX8lhpUpbFQXdE18h{JQAX25Z&sSehMLtG@1+peZYOAwvLcLBJfU5|KZ5L6)YNxF_ca$z-R?c8H=w;%KjknxI(-3Q3J`wW42<y%X3cNKi3NEL6dpM)fPSDwh?Yc!ncLTSPtOSi1byy#z%zX4wnoHbL@`lXUJG69c`)b?ug9yW@7MM?6KP3+0qC%&wT5`5-nz8W?fr=De#QBGNh7Hh!<^jXcdFsVCE9&114TDP3W+K?)>)mhdI<3nAAB+?Wp7kXJ0`%aSDas)yu`y^H7Dm(2iH*jF+H9%y=mWNe-I5&)ZHrfavgE*$_I4t5(rsy$U9Y5h<;KB7DIDQr#y!RSq`T3{>`i50d?*nBCrledldLo%pdi2;ZwV$tj;r9bM$xYaLKrO18JTe$t}M{<DB%I@i=ElgO)O#UIjevVV3dNMmA#JD6*!Zn{5drHCv>hW^C5RhE52xDm$+QK@6c8l@Y|IEmt~_O*c`Y!)2*0TKItjWNe+55(@}@Hdb^rWKq3GsOmyzcPQ_uJ>EOO=3dX5Uj}>zm>9a%|E1uO4E8Rt9sS#!D7M9R(8q^HdEI5IF=d9+dUDqNAa7YFhUb~gFU3@0}6o85idGboRLyyE*7ZhuEwq!KNs&C=3^tMwjg-$0Jq+xjQoTF6RkCN6>$d+q<SPcoK(}g-hUGx3$W(a5p6{B+UCO-@oX@!Xe^J@?J2PiW@kRBF-;T7+OcpkNq<QuSnPyn*IbGqTb2D(PB6V4Po{2>^9P)jDz3cD%F{V~lz!l+R&(!FgyeI!i`$$;J5HswJ<CbU)CdZPiq9OI(~V*CRm(RNEv=(kmS@{wI%L9I&uG7v#D3P!EVMoGjDzIrBvLd^?HFJVTX&16E!@oY&}kg@3?7vMQ7a#ss#p8AK@M!%FQHjm2F9t{<ob$11ND3v#`Ssdh-jYh>Tn)D<a+*mmI<vCG6C0lcq@TkJhJT*+u>D0%@G7e}eFO5G>jcI(mZ8M#K?sc!tJ|#YYV*%3t9*{NI;Fe6TKKij1@<F+YWsE;FN8JW5VZ_Kl(G_;PON;nyInah&6ot#UZ`-*4NXOK~H23c(H3fxXuNwN3bcyc^DqQ2>S14s-YH-xKY;;Z}7F42&DK3^@>nVtN5c*U{6tqbC3woN4If-yV^gf*cg_IJ>9)Cobyb-46JcMnlpQcdVNJ23wqIb~p)TiF~95*}^sS1Jrt(%tM{;O?uK?0>TkM2Qhqqr$W-~GDyxG-#Xn8%|fvutu_hLp*&uIOImzr1N<LvS~d@N8CO*fniV<PF3akkXE*IG|tpo~{iCAvB5XzG_^f|4ns4o}PO|k}$(EpSB?t<*s?U)+<bCx_R!yx^L^Y4Uav;Ibk8~Mk)7oy{RY|l9*m)6j!pfgJG_CS87XKO!6R40Hj9o?TBMHenGmMS%-E(eDpy)ZXnqP8U_mJaZHce^bE?b+Hnm2L4GhqVLFoxT{xzb;;z6j^w=!-$CKp7K+VN<BhTX~JJ&}lSJJ+!n0oBY8rQh0YpsIlztw&s*z>-l1f5$pnG>&OyGH>%xTTdiWg7qNo<_U~6lYS5<lLD7%rdKV5QeginVg}mYte|aIRN<)v=3;i^l3Km?0_+HDz-{0d3s$x(+q9N{5(X#&T~B)q|Mf|c#w@Hv>{?KP7^OcZNt8NZl8fD2Iif~BiO3|q5VEk>qD!r^_|LzpK(NB%bEqNO@_!lDk!w@VPxuU;&a3O!g3O5<+sOT1vI54CSlQU%*646M`<mw_Sfb-_P~zdVi9y{->b)v@0C`dFl#L{9%oV?-yy;d$%+cX{o1%@At1Vp!v&!_?o`;3D(QZA%DTG5EniHb8rg}F8N}S%u}TZl!Z{T`gwWg>ysMH>?=B$M8v2iGeWJHT=iZ1m7ep{8c$+C-L5v)#4Fign)@NaHOz(5&r`v?F(sW5Q43r#~-cB&<nHSS6aT66)?L2Xd5xtzuM}(sfwc!G@&MuG!=;xsw+SUo2J`_g><_+lmZQ%Rxf84$!6dW6u?ubTeAuSG9N9DJ5w;P||0bjywpCFQ;?M92j={r>gcF6S6n9*LjCR}Agg$S3W<$xFHvC@@7EtXJj#2iScKDZh3GjP^dbPZsJXln#CX_iVEWTT+95yyxx_-XRVimC1G*E8R#f#C1xJs@Phwg<tTWE|FjgbtZD=$aATAUEJa&;MQE8sK~#vTA28q~mk;2&tzdxJ8?UJt!Yp$&*<En(tQt>D%-M;3r<27PD9u{W`%&o)uD*un<Jw1+Hm$4ujjW8P7&BC*q29AbtyEyj@wysIyy<J^rZ3{-YxMkBaO+Dzg8m$o}by><ZRk9;nIO9==y(FXknx>Kq23kMC7vw?~Z~ndnfU8F!3}47Pi?C~%C4HM1T&RQ(sY>J&%36NXLrk%sKkwCtL%7NDk~k?roeCN%-!ZH6)`H;HJZy!5u(#UYKt7<DMRXh;*Sja}e(x=euy9AEI=2#>-hgi4aH@a_TGQ1uO3y<u!F^MFbL@6^i3w+xDNpLq*T!g`6TEZAuFBnAKmvV5JU(>QR8so_MM)2(M_lW@eM;a7xfJx&`M!(&iuI--|Y_r#p26<6)x#Ov%7f%L0Z4J_0%53Qnx%RP(1?WDGD6<L~NSdSGL=??AveM=8N-8hwl&_&DdS$d(FlG0$Pl@0hQfLRYyiU{MvvYXt&ccp8=hu%EX3*pK$g^Zgq>a~66EKbS?brq|u2xUG#Yb%%8+5-8W(piE%!xruHiNPPffjyd&XiUWLRlQ2ES4%I$u_XnKYvEoru%QBU1jpifd5-{}+&Ilbs(8~81=Le1pmT`R=IxGMlc)|%uF~S3j5X?Vtzpa(B3<wdVCxa&IN&WY_H;{ht)i3cWs4{eVP<2u3CJ0uFjjF}lgRI1g|Nsl6+5s~udjv_i3fry7{8tkoS9$)^#b$3SbJm6)w|UMIxVrjR`tL+IaEUcEqSmFf6UBHhf5wZZMwr87gm9Hv$?%5{xK~^WE=2)IM%>7BOu@;8GhRhoT=_PMdaiYC)F&B?sXt&dLwKNtJY+nWOyZrHX!T>uj(V6=q+>5jCZ(~$q|pG$!<pEK5>7!!N*Sd@4~*Sz|}0?VMN#tFIKJPX%Fvutfdkofd&8B$j0k`>Dns{&tkC5>g3ROx9kx4Mx28I_C*}ly<nV3zzFw^E*HMmD7$u$eVYRUwUq*9w-U;a_%_vRHlb&>*y<$!x?ZHOrPoa>3DtQAqiOYE)PMrr(X2Z5euF|fUzVX3tezPdFIuu``P4b9J^0IXw!$ss5H1qE6htzQ$8#6}CgF`1pDj8ULumS25v(jwQ|;Ak%07ai=o!K>MymW00#PsHfMrg^vbqIrY%g%SY=hc<Jiy7O?f^s{y1F5*-E?uLDPU}xSIEX9UU3iDK6vYgwfb>ccBWg%xawKsP+ne?AkZd*6wz=6KKt+-)7n_+0pnsez)j4Z!B*+$LBbFzXJvL2fsodMxP%JO2EtSgP13;&5;`nz3BWKE%^L%|H68~*0+ONJV}^1s+6x1Ot+x(GRzGWEv;V;KasdrF^xJ~<?&O4p<p417eEtH|NaS|Yp=Zq$LnsH!3q7hbZuCA2X!Sv3o`F}r^828y#$a_dOL*^i5K5da6Py@pm$eVN(r=7_U=&s~7G@h5z$Vi#M4XTODAY;Pu9O&#GZ?USs}l-0h%=P^WB53ThZ})ht3FmZ#(7>Cz^vv9CkjSVY8wc|{RuodRLGnYult%ShgVN!^pm1pTy>A`&)0i}M0i86D$)9eS9PO2koTCsoIG*81jC5-izQ&;ex}~mNHY%(7?db%9qU!A97^{905w`r?S|VS2Mu+SFT<-q;+@o3q5TcsQCl@nw;NA_@xNB7l8$oan`+s0tayR1ke~FM^97CB18_@3C9Xak$y8QoEE(y(k|Oq@$YEF~Ww36*yzm+sefogenVv+3sdlR-U2Hp@+D`hLEOxau<ax*XWB+1!Y?c@>?w1+2jk=R<tHOo-Oxc2-bM^QbbKnUm=&0Rby32fgYC{}%3dd;VM<(Ne;n*vr8!A#7PSO(=v9Al$5e*A&^vWuD#ndON19J={!~ns98#rf+d6F}5(?#fGhpPtG$OdQh(U%&>j3f2)K*iB`HcpW$MF|S|VmCqMZCGs(h&_u@;4WLvC_)reyjlYtQRKL;V97_Vi34M*OdAlI6d6+nJRgh~y9{cOnc|jlXs5O=Fqm=!7vL_2xT_;MNeYf-%6x0x`9y1PQ)(0E12pd+px91ffPiB#I-|Yk2v*|6WSsmeAwL1);QP<uh`=BYMrcswwvorT#{nQ#)JfM<6p%NEZ%SmUykW_}*=gC<8Jya;c}RDyst-*0a@D{I%ra4)0ST6l^($-j+nkyydSg#!C@D-p;spO^Xr7lUM8~+TYpaP5%rJD%3V@))k+q^^{@~l}$+ZDyi0A0$PT#+X9;#(@6N9nRAC@1CFg$V!7ZsO*5=Iy%1C2p&+>lO9#Lz;3M3u+-iP0y4c3Ler^9d198{EqEy#zZ4z9RyL2AWRip4E++U%e*+($>l-&1HtoV;=!eQ$w`MQoAYB$JNx3EEs%OvE^Z7N?o3dnF^5JO(-~XTF49VMndQrZG#sj-K)XNX_fk<NGwrjhReyV;u340vX>e&u2Wg2^Gw0LCfAD{<&?%VPB2-=d&8d&B?1GID)w(&EkJw;2Rum#o|}xE)GB2+94IDtjv5(zNia5}hWf+m;Ja!BUa-$a&@1TaeQys2p{`CSL3?mvZFK|10DBqHvvhkWz9^1(Md=^(){mSodWeS&2|WTg#Czir0F{BZNPo2Pc@d9`R@#pw7@S4x8v9ZSYd@>Vu_1cyYr-J54-hp&vom3RZQ9YiM3Enxbk4OCb{6m-;83Mh;9SR)MpJS-flh@~Iz1p~skZRHs}|vD8=4B7-R_9mQg53qmjej0E4^7|xz)T8mbY#q+{kPr*UO|Dl`wz^ld2v!Posh~!T_w|WY&IwBqAMhl=m^R1S!2ehVL~IgLN4g)c{k_MY{oo?mvs04A#G1(TZ^MBB@-(AZsHm<Q5d)nn*^W9y}X-ZEif=g9|<kV~^IbCS}PS8>BaW97wilX~PRytKWmXz~#=U`;Dm(=|O>oY#S95BP`hkWChKrW2!Qq@nFHz1f6*B*LzxzEWoK&Q-|pS)iROQ18@(ZY^DS)Tn%Zh`bt;H7AGU#Jkr?SothuS$9U|*fOrI)P7yu%>}%W4fftWoS08G9obzO8rnwoKLj8n;xLF5mO#Dd%$+PU>UUgxS`5noMvgKH^J`u05n`gxnhry4f_~@Z)SN2SyNoVrD#z8I7?lLHPD0toEd!Tp0b|P$)>x2Y_7vQ$I!;a%vHARdu9uwZL3Pr(J*+xTd8wNB{y;$k-9w(k@0}Kpp58#AtlQ*0jH1tS<_7ZoFLUMIu5D3xzW(rhjI^SGpfcxn^0TyEvamDV?deC)tQf2048=p7Kqlw{67&bD7a6*vMqyxOGLlW%@R7jCt$s55_5bWqLSStqahQG8Yjp~xVh&ls3+4hc}G<70CXr&90Ty5R3s%&An*cpee%~XzNMmr{DK_6&rHo$q&(VhV~kCH5^-OCdbo+a&Con&YVy)I|8uM+;^Y~br~1Q}kBS_8ewrN|{Zd)QzlJcNNA`W6o$c?Ib?`ZK*fct#c5tQo4Em#iD`*^EsPt2*rcik15Fu&gX<r7)mMy_!a$jf+M+J(19t^2NvuLT3d|UJxCK<yJ|Vn%t3<gd}@*@bM$WthR&f$FXYT^3rT#f`Cbb)$@JQoZ%uqVnbHt`Y@3Z3857io>hWbSSLVyJRWefmgRxbUO@$K$mWU`%`(1xPpKQrJT0V2+N_-d=!Gew?1cP8fs5_>RPLv@*4}mF86gDv@MR8lfy*Ozg2r*Uh>u{f+~FTqBmC;@dLjr1ZV)M0vcz-!!DD6eW478T>x~A+9_M+AY$h<vgbh4Awrmj_iM&BxGxKN|1mnj;^LXjaji9*dD`waD=9J}qg&0g;f&3+QZcoWF_8wwE4f3y#mQkL?gAEBbL0Ka^-8c=5Tu7O=awG3Kf2(yVlJjrXr)k<fL(^^W*HIy~59<9f$^2Q{6ZHTN;+tz6wakFkY}#eI3URh-gU@Qu%9z(OcdEwGW-W*&nJa?!{>`As!^~PPDmZv0M_P53k=LGCSMv2DPyx@m*zyN){i#D^HBR~;c8*IIfmo$Q!1@7jG(1#y)_oCH929OC&#uY?N`q7<32pFkB{@UwVz4l~HfuT>5Q73a98GdMqwDTS!UOH#PL0JS-c($b5SfzFSs6PNER8GxN)dUpol7aHPqKON_=vW{Ch7&qtkF`h&B`+Gih6+KZ8(QG_ObTPfN6r@T4y9aTHKtwe7r)}2`I7hpl#TT_mbs|1FbJ<;lo=&R}<wfo<tll^^P%Mb@UGC9O4GJ8{LoQTK_<O1n0^?7I-D9Aase~FElmS{YzL9_9#YZA?MIWU82kDZDdOH)yA8fHR9UI89&$4XxEV(T3?aWgS2TQ`GnL^Vt#~MNnMYmkVHlxI>Fw+EbcX?UW{o$y6f&2#L>6rJ}Q><Q6iFaiqAU~!pz?q{61Kjia6vs=eP$?58^AcGVSXP0w~^^BvT|z>m^tbu+lbuLWtqna@FROhd8@`_tBgaVpuZ-YI0pWz%>fRF!>g`=yhYo)<9IN1QEdPCXHieuR6^p3LwYoNw5~shm}is&icZ88h#Cq&KO`b0y}B#E(8Z1iVtT88_dKRSgrbux<{lm@j;nguc;-Y*VWtWZEqbfh<OMLGgDY8aw0z8umq!^+YEN#CpT0nkOr=6vrnfgpbrzL+lE4pa=RsOsk}GA5%vg(uMWtNG5!x=NRi*dr$MTLe*3obat|Q0_66E-EP9wY>qP_*iV+>mjZJqB)Dl1*bkUWArJIW-DNJH6<4)X#B!yr-U5sH#FO&%;OR8|nz~Z9_Y5mNS@?g2*l1Hb$-#`g~Sc(aKrP#0co+VZ2u*Be_ka}f(Fm=YCbaNHb(z>ETCYV_fgdWS*-GmrB5MEl;pjASBph*#>S%}eU;xW#K!DQzSmTWaF<vtg@S?w?xtf0F}ZyP;L_)pa?@^$2mfd?T+J17CI=w-)QMkSA-%!q9_0J(KKm{wq~fM4OG&Kyjp?lu4`XS@`L2c~Gq!5w7Wm*cnCx&rh^>nrO+3Ii-;5V2td(c62>ctB(@LMzCRJQ~#A`r67aeUifNnRdBT&4_MCMV*oW*)9foZu@62RKtph>Bb*}&30<H1fG!&cD(z%oUPf`=G49;Hx%QGQ}>;Y2;K#puN4EWNyrP&)tx`+p!9p<r7x(H;sAIEy*uy7fM}aGpb;oLuH67?GI*k(O#{Ji$0}6Ts(ok8kg-NFXt#8?e-L=eo5+}rOyt21tT#So_QtwHGlc)b#(U4~EzVX3IBZy!bxHL-3%%k;1NsA^91rl;wngU>kq$~Q#D;r0uSR6-F(yO1Sx0?Xx2#!@4K##aTX)QSe_BPxx#@t`RxWo^uXDIgW)m!@gOt}2Lu*GhsOQM;EX8y%L<u;(H1a>gl$YE6<P%Es8sdTyjFNo8Q>ZYJ%i?E5_aQvwfOaB<0?v89DLSZ43fTfXki31PECu+2JjwnYX(!?dN1g44a75fGxOAKyvqiXZ;L0BtU%y1Oi}?EFB~Rt`xXhsSe$1rt=dgr(-Q<e*+Ur0*5q21Ks5@?TlROOe&|Nc&)LhA;h$3QB!qO#eT#bEEz$<osq|O|3xQAtJnG$uFwT83EaLZ<VE1*=w6gSLt8j+1MmDzYJVPhwN{Ul-!5H?ENq@m+%ZA!CVnUB(e4sNUO649$G1%6s85ortNuyL!(jD>Yehn;0xpBdFaZoz66WODV9EpMO0400=$zJdE8o=;($afwJ935aM(B1-ZF+U@R04il|SgCjaog%)wCh%4vgV5ixq(Pbj(+<{Hb?bmB=*dXd4M+FkCm9;{eAv+Dc0QLdvZn4_|=qM*F)_Q&yJ%oupvgQG{e5*@UMmxNiFhMsmO%Ge8V_Jzsd!qv4RqzmjCZv$^)N{N|DF(9`noj8S>$tu6)3OUlpd%S@FKf3z<}c8m29gzsct-y<9y0hj;BMb?eVhs7Cq#-!3D(m_RJP&~RSjZkw}}&%U+k0s_q^2yVK4GViczEi!iM^xjfW8`w;H{rwMv3wQLfWHiJSX9BE;v@_R<t2m^bVm*w#Hv01*Hf3dsSz!MWkd7$705j-0B4bC`1%#0D)`ht<Hy7jGVC{E2~b0K~OCYRS6~)Na9symLH4=?@-+np@}L+PSPjO>*d|oN=#s81|nwQUF3*($%@ls%h0~vjIrd`m~!$*0iGY+CC*g^h(T8$VL=g63HxkocbH5zZ@QHdT6-gdyB{;N)yZ7#=JA)_5*h-8bhLO4B)5YKSjGYUuh!94|!Q(h`6es=MFFmhbBErfICk;#)>)(PywKp`h*ruMt+eSPEOYAP5y>DfC?V<tg}VW6iTJPi82|7S+<ti99MK>dm`NsTa?v%oJPT|GgN!V0Xv?h`zbF33G$*R=+4;Y;{$hXDB44WT>IGrBuK;hyUAo4gP+mxV%4!M=;~btbD6J!t~o&N=cN~Fv^ouN3f?~9It{A3quMpIPpz=guMlYf-8?NV0V|2!D&G!Z2WDHdAkCwPJfmJTRA{X9v{Py&(x5WT8VhUn{t7$;;#2{Tyw=dPJW50QJFdm-CPM+qmJYN#wd*kcZuMDWL!t7p#xfy|YWf0_M*Z1hab)AFohC&FNe{Hk6$6IpNbw%LOjZZG3?GC-i}^k3hVY8;4I@W`Z?q;hXfva{OP8#UxvXha<EsjwC$q2Ld_$*zrpaO+FCMim?>(SsuYNtFF_vSQXuCVi=PCfQ@~VD|+Z@J52`J9lo7RZkBN_3Tk9DL13xP)z@F_DjryBqcd>C6%dSD50bprr2+ntP8fM08;zDzHNBMu$M<0gUyED{LQfg9v7&G;&!1oWF^1td~mXH$9=N|4?R!>E13R;iFgkoyL2IR5gp*o0`-eqxy%1g^hoN(&=eKiQbc@!*@R8wbOa%;|{BkvLS&!)^4c>!TOw8n)vu50sAO%bw2X_zHID0B+u`M65t@tE%B1MF-xDM&8-c8<p^2tyaL?FF`p?X&mRfhZ56^{HwDfd%NgkZtOL15%1({)vVx6g^*yo9k%x9x4qB!gJvY%9i@W#!L*UqCWaz_lIohvN;-HT%0*bE{WNVmXy#KLL9)j=<2pSK(02g*G|*jbNA|Fj4A3z1R@Mn$FdJ|BqSd}RwuiNJ4oB&H72W<})iSEvyi?PG2_k%1EdvK{)%t|!C2p(bySW-|UHs$=LRqL=Z9>dFfvMT*24HnyUSDqGn8V@&$nb)#zi^7_`qY5}8|hHUtMMVDEYuTOS60YhGd{gA>G8q654U~_Mtsax0bgOH-A^i>4PC|Fh<m|;`8UeDwrH_NJQKx!#mz(}k^oyeWYNt+pl5lTqA<DL)T#w8ld5}k$9MAHkn0HET6bs&k6knQjFSO*M%@H)03q4UoCelrvIsSXTp{n);yTB__yK@oCa0i#o!1_PfST!R6og_q05>exx5lBT6vg8@JMyt#RQz<DbMUCsc{*r7dMUm_>l@j#-T<xLq)-YVO!Yj1AbJJ28`Fibbl8|tIS88R2YK6ihhxh*jEdHgw1K~nGZJ25x|KB)8D&6N7$nrVo0pAj`w2abnn&R#>vkX|_QDdbR`EJeuh!x(58OFDHQ3Fx>Da*QT9s)bFjO6IM_qfw0FpLN(=OGDZ$6^HozV6`AOI_$(<FI9STpq-2Nb2snzIlLJ5Fv%pp3T_!M;ta@4b{WQ&PQvA-D^#^&1xx<{>qMYJov0n!Rx)!%DO0obWUp2=5yohuatpbz%rd-74g(3g+B8q|x3LTO$6vBlTtLgC5afT%jvRMNu_p0U$7FBC!Z@wLOoJF&+bzm5miZvg8iWaYkw(Ud&ju4&z#vs}N^*7)^{n1E;a_=k{##N9|R>yg&m_t?Phj?6A!hiATL1;LJF)@w7Idz7{7WXxLR$a`3P#(+7xOAKe{%Z`{mK3I>|i=);O{S)CMv;!#=Eia^hJgGhHy0AP;Of7dKLp0sP8%T?Kxc-0NLM4|3wK=}}w&!)9#N~j!SvPy3Y)e^F7tpxij_{PVaE?zu(7bXHInVKT{=G28WDn~SZ0uJPHSFh9AM+JqRpl(&ZJt`oG2teXF-)t6j7i|wLce9u7fRZ|6Kgt9))&PZr6wGCo0*sv=Z>M9eJGy4oqQ!)t$FS7FP7a>84ki<TJ*k_clWG#5t%gAVvaC-K5ozHWhKOvd)laLD4Rq*P-B)2F<i&CCwX@UC`W;sr`XmNQg_w7Qke)5P#A2xH+C^zk&T}b4=-PURnlaP~jDU-<_bV=s?{v)ZWUz-ax-Z0qiIIVr-yE2oz+a8ZFri4$_ZZv7n<>ggR#>|l^C5i`@vbdn8HS&OF)ls6a;xtm?~E*VwMBQnWPgmnERv-7ltx%bsKZ{P*kv?y+{^9E2`C^rv4_BT?aknLg9I0j2jE+lq=|w(6nglIvSC>g(?P`@pfQF%%!3Ner_VXKvEb3Muv2y1c)1{CIk08My`-1C@rQy<<;BhXy-aE?>H+wSp@7-b6{*E0&I7hjaG|(C=i?Yr4EHC|Za?67^<%{qP6v2ldax0l!s`(U{tgi!z4v^@>6my3U9bS=TNmLcVhAIUGD$?#uR65W)X$UBe?UwFE?J#fPTf#A&Q))uq5ug*a|e&#)jC0mo{_9IecH|S0LPxl$bFbYdoDh(BLV?q14lC96<zcKOtsh+=RaM1l{U-%5k9jJLy+!^d7W$#$dzU2dJ}W)4KV~Ko;EG#fNIx`=WGJcfd20R4r{~f#w(jf4(h}qeoDn#J^Dpa3>V_1JqFIiXi3lxWCXP7R9_ZiuyebI4de{*h6O7YDd@8bL8bPz5M2%=w;<v76zjCl@ojUjw&1;}j~^}*5so?MO!!WfRYM4593$n79TQ#TC&Ro@rUDigjbgum1)-GtdyOJ5eQh3MLji<clo|%sJJY|6HKES_>1w+mi`d8#>L9T-uP>M$LnRg=QQaqD9STUHFyWT8<AT_l*3JNH5bPfq7p<eG&SkX0x$+K?X9q_kf#lo;<{CHJ<v^*UMHj~wtB+GFN1x?-a1R1ycW%>L`n`}S6$A-xI^G;<n9-wnO$+R->rbqS6o~egO)uzMJZV9kliQ+{J<bj33K|Ntu86E%-n2j<KjGwRJ*|+|M60u=o82+ovjVcbmFdz4f<l%d>hN5BC{3i7DiNGZV!60XU`~WdFqraz+uw_Q6&XZy`<nqGaGz778vP{GG-=7ST?s&`+oxj)rpC+jy`c?&ga?u_bwd@(20gUuref~P(IDDh;H*&L#_?#b4e+KFg>|4F*g#+9ty%F})0WE^W8=$Wu>kyKE1bsiL-W6T0HKxKb%ZpwF>;c-1n|^A2CoK7Rj)fJ<1K8C$|Zy%T+dZOmf0N)cS994Fbi`xD!LowiSCTuL7*MhcBw`pdKAsdT?yPk!jn2eyoUe__l?8(t{8EBij2TPTY8|Vc~hQ2DivuwMnMqFPEzc!*#L_%s7Cc`Q~80OfK-4`U9X#VF320+jRD_SZVm|gZd^b=nxg$TyR(!{L%_1*p&<jNH4-8fPRmtW|25<>EjFE%wlh=AH3GE*-la3wp~Eb{M`<NZ&fp?#?B*kS29WVkVhWc$=S^rm{V25lqtN<~LhC;Yt^X*r{=Y$Jz2TS<jjVK1dndHsRClAai`EpX1m7#PKH0m2>IqS?U|FwrmRbkG9?+;oT1qwPJM^xhj{}VdzN9mMc~Tx8=2`?20DS0cv}$Wpk}3tb!Pq#S#D?$q%;<=Kl0e_l#Gm<{v0W+5(~u0!R>%zbsW}n3P(@?5LIoKCCHBTUjE1xFMO1&0<XRTawOA#YDjW01H82GCD|$l3hJddwasi+zf^X){UaKGm%ZK|D2}R~*vH=pJDH|9aD;U6TP|TjaKy+c`2()G&Da=Y#har{4KJM%G)TkEp?36}VsksYq_T#GzUYK%Dm$ppq-leKeD}T;IRORH&B0~`a_%==V);HoXxC~MZS&jl6#deVuoD3q8%vj;2ykBKVV1<FTp{g_$^ApAuNHxjznDbm)kOOgKhA8&lT65q*@uK}kr2rarsffcA1|4@-Q){6vim77Qe1*OL-X)hw`VnZPP|9ncW@bSHqMCh`C&vf#ak>T20MWyLSaHZER20S81gUNsqTpOWUFuEH^%x)13rW$I#3>_7>r(t)!x~&TI7>5u*|`zV_KUHZwVx{t94(Mimf1AQ-A>&Zer+_)F~G+7JCs~O58PBw!Oa840L2zg&StYYPjo@FiN_sZT7)2FkdIHM#$Cu#(BiRqhP9wl_qfR)n8c*zLdTg7#7W4XlBA>mUlGi~fFRAWBI+r&BS!k>2p4}xEQJGrfs!2wmpCgX{7g+i5F;qF?3i2erqiuJ5Amf{fQcfC1{`Vq(b|lqppVFK*!mgE_wR5Uv52G%d#pDL%2Lc^Xp<7gHa*K0uy@9nEce*{@<@l0lnL<K|BUorl&DzE3DP|F!!@3z`;U&Q5sXQQ@g=MkB`O6U#cyJ)vZnne4-&GK{IqiWCDfhhF9Cc&W5ftLX_EVgxi5^#^eV^6)9fZ`QjiH8Osex{&{_k8(gf@ZH{5l6qNj+r0Viu|FaFIPu{TR3!w{V|%P08+tnjiGL!qgz?*VkX!$xqP3Cw{B{S=riAQ@?^ofNxnM12(FDo_tr@(oG~0TcYW?zx`lgJM^rZO+IUr^;H_v}T4k%`WU<>^4HD#+frn%{X<(kMl;M`N5ZD%8OR^NxItb)o#Q*9`&~fZITX6s|IeS-!~zrY{LOCtJtwqr*6IV3O%349+)-J?m*c{$#BnzDaHWyw&9E4W3<uLRw@JVyE6T%8?zK^Z^L8Mt8Cyhcxe)t;52{)of1dMJYZOKrf^-QlUikC5O`^`tZA$|ei4_!3$Z3^C)Mdm6td~$7(2#?rHRAifR&?MWwdqsh=#4Q9i)iLzz=n$Zw!_<gY(avnc>Ab59dsJG0YtB=sfcSm=rhK`~$(gW24RB=Jo8eMq`#X5N*tg2J3+ozx3}BkHcdVdLBNpqh2A}nB4%UFU*Qx#+UR=NpC6%W)GK^I9#p+6b&A(JxskDqEfO%D+=@Zv=Tuf6!5U486b0Go}%qFY-a-a+UxL5HVSeVM<PW470TN41*C`p0{{-!q^tt9R}aiYsWEPWL&rL1@CYg>wjc4L9g@M~kUvuEjit~vq*=u;$S#TK@dB$+#2l6gHYUGZxXTXbWTZ)pWdk=&&D?aoG=#JD=hFHk)kq9ztJao<2#VF`S-{19l;Z)NU62Q+i%KmL*Rw{OJ5<I-6my$3SRuP8?AjBmr}~%k=%GylB}BO!wCi|ZJY+(L-6yeDfwY2y8oU_r0YVpqX0O6G9R?kl(d(T|G2C=qX!>JYfOf$_A#|bE7s^9skcFYlj<bSiu9B3)y8X-Laya#4h(-54Yy}M8l#kix7@t6w!jO7iFOMc*q~#O`n&CMyM1mHw0qExdN@eX8q61U;8yr{<N;e{c1vNGNn(!`KvT5NEqeq3(B6bz;3x{Cc5FFN1w7SkZ97ZJbT_K}USa+aY&i=}=Kvh(>YU=L_ha}u&I5ipo^a4`I*3HA?n@sE!3{`)?`X}wj8-9(2I4fE!@hXIfS}amLxq%rw7#z+?m>mws-5zNXcu6za@5SpuTZ*Y6Gf}*3>SYpxs6oa~Zw%{6+=jaze=El5!9Yg4*y1X$oX)t~U7Ro*B?Dw6BFgcMq1HGlfM*OsLh*cJSsw%nlLDNZ!hZvUsV1*A(q)E|Yt=ct1A*Wugzy|*^XlBnm8z##!|VywJ*I>k85`zx5Lp@592??30Xl(LjCR3jpO6#+hxe!wm~o3Y4LR5F#yw#}bcY1v5LO-+%#=fo`lW+l1}hpf$=L4mP@1mO0H-uK3F{JU0AVOXT&or%$Tt~}28|rp2pQ#dr7=_vSQA^N87Gw6^z-!31%Rl~MrRQ@A55RtCy|mhT+IQ6l(qB|GgcFtX%TE7X;?yl0B33A1YK@jICu{naik{os^+hwvNWq7gQDgv1-}U!D#MM$>$!zTDfMWlzlhu-eBR}p8~QJ)53#@IwFH}jDzNSpfGc8Hz7ukwN85sp@wTR7?<kBJife7cKY+bnZiR6L0!kg&;60X$oH~avr@K$1v}VU86Uw32!?76aJ~R0q^a9GXxxjWUKtvw_!o)#X32oZ}Y(S}X<0_p%jN4X?=1i>~z08m+-yB4&PXI^}8RE3&86c_7eMP4uw6*35iRS30*AuE<=qol=!kGq9C-@>4eWWs`76yvlq^)Z%Ha$_oXqc<|rp^kUs#N0z6lfpRS%GXMWCb#l<hpVBfDaFG9<2#5%Aat+Vs~Czu-nY>v2x>HEOU714qw8Ui(SF-);-BU!)>)yOqH>bsWvYnT*H1v0ebs|0f6zP(#}E*#CvR2{gID?EmWmul7O3nI106Fy`iM~^3s$+^#?T;g#=}~o8<!=qTB2Y=dfe#5(=Ud6q1kK@!AAYL<3e0IFRp15AvA0>dtdU6KN$fNWTyFLx5J<w1O9opWX<44<KSVk6ruG9h(Ij##8~h=A9I#X_DHH1sSvrLYtNVJVdI2qwdt@4)b&^OvJe9Q*ym#Q%uAc>15s^Qm@J0$-so@j|T`<+z$Dg?m?{B-m(VKhRM*A=iw8ejKk%CfRpMOc|!{it~rOWjndYPje8mZ+Q}7CWWh8i-8e5`#DHZ&(M0a}N)YYf9We+3Q9jlLQ8d{*B28dz!=`41g^CCgZV~-hZk++ilcG2y<q@X{o)VZ5ntOt7z+Je?bjpCpmC0jVA2HE!7rH)}nz}P)!pk-y69OnV=Zy|B96}_N><_Y|vjEy7EGKA)TR!M}MC3YLN*Kd9^5&zyulOCfm@v9c5V;4nzoJ{V7w-{qq#fy8b70h#W<wrvz?j$da=tgLP{gJ3<8;vKK_q!oFrR(I+#wFM77z57H|qthjJY$8v7{b?Y=x|YQ$m=Bf{rtVA}8Axs8vwE=+{)7aS&?*@U~8@7^>1|L`?>@mCcDyW!0f<L8e_b0(}vPDQf4Tt9Coe5PL~zWaCH*>*uUhV{uTNn>j+(*z3S43stLYGtm^^j6}$Z6A(v)wRW|Kwfb~!Q)*)Z+wHA-7Vxq@16W_!n#-a9ogWAVz$byqGOx=F>@J9Gy8hEys`;+On*q^mHZk<CDCR%qmpwk|qK)P)#}jn!x-s&(pN@bdWL9I&9X3|Uxm{1wqOzj@QPa7y4feCv(SFQ^Sy{G4@NM&1j)qg-%&S4O<HKp}`O#kbG9B?FZ9PgPD2>++v?mdiJj|N%8XJfO2@U!VL*-bKI&s&8D~FD!jrOKjTD7taP;gM7^<fl(LI5KH6a;eKsDEh7!TWBwSeP@qJ`o5Q)(-}QkUuV4?G*kb;W~^XF35{T0F~3EKoNmy0g}iRd)HwwdM~<qY$&zs)=3oPY`n3wL{U83$N&>jcu-(i;fq0mc<%6j8*+089E)^`X;jP296NNyHa@Z_Kqf=^>Du+QN$;<y18_A86^uX`4J^$U4A=(6pE#Lx^iM}BW|%rU>9C;ze(5y>rX9#v7Ax^DXL0Ci)9teHVV<W?^C~rF7mbf{b<at(S&*ayw?AGjYH?s!eL3u6rYH5#d<IQo=P9V;C@Zgv4dw0V;TEoYrHNx41ZrvYq4Z?J__&d5)#squPA5rE@+#CtYh~aB2T~}k1Lk!p5+n*L2WhND218_0jeb^V%K92F&zvZH0&Vk)3AruF*WvP705f$#gpJDjHC!GX$4qwl^%DDF3&PY7he^Qe3UZM7xLPsKq3pui`N*x{>ER5ZGO-a_#VAbcpY)f|x9QOUG1oy)XNo?JZuvatpjjX=hVOfPfW*W?$%CNobn;rK8zj`wU<$3Wyd2;|anPZHa6b~^8#P!OV{kiwZ^!;g^1<NJXviUgYV95ylOr*L<Cpf5wYg5pNZ7*ApdrrCj9IqXPBV|}n@28#<|XNli)R3ZUVi*Ait_g(kHZqr0T)3%@l9LSIy8v<lURl|{sVjFO1D+dJmk27pG13fG=pYPiYYfvS%D6SGiR|k>t)d)O`_Yx{0<|Om5K^3GSybqP-dtUr=#d}>?ZoC+V1f|F%x7GVF$)h4od+<I@-f>zvx@d6Xg5PUwBq<jzE!wHI^ycSONjS!w$t80-qTiXuFd6#ZQ_30*mA%PSBs=Hr-6jy<v@Y>zJ3`iTJZq@#o;vVxV)>yc<iMb^L3j>IjGP>b4dPo%A~77qsckK3?2?b~0VKfZP@p<Ib(*u7hMB8D^D~sTOle=T_i^n}NQv@*c~+uD#in_cX{u=w6Il{|edC0WAfQ>om^l3rbQm%>v}MU}XUb3ub*PC=bgxJ10L8l!GOX&`75LGSV8ZfI?Nm4*>X5SZ9>9wCK;bVO`vvATXt)R#XF=G5Ss#ZgAq;86FZ+{U|FG#Tgn5DcK78T691ggL-Vf{aCU>5%a4!gwX`R`_XOehFKHF#mEz;7B5Vv1J#er*hEJnGuzErKA*U~(AzScL2`2x$8YeW3g*Y)ArkFAPvX15N3NDJ(_4Y|OA|a7z;)uV!6+7l;ic<RY3=~aX*QkibxF@R#rm*r9!F+MQ^SP8A;{K2$2MK!BF_$gZzNO!1m*Q)?nZtGScx3jdi;Q(9B>pgOg9K*gd>PSs27ZUthbCJBrPkz98enbQ?@(>_%l^6D18&cuZ?MXbNU+UY`w<K85HblL^+}?u<vE8x0MLqqS%gScK}CyUnPPzB)Vg`(T}yu00_hAgVE5(jVmS=ZD7uI7tk1cUnydrcARCZG1D87m}s*2O|JZXg$TXX4E48n)IQ3(5UB`7>-HQt|7dHi#|$U=YFrG^_yQ<`^l7-AO_2Gfc(L|bKig>|tW*u&j_8v$>=jmR(~B60)j&NNux!E_7OO&~(&qzhg}UrUF{INv#dHEcwzNrt&@{CUR(mK5f6xHfYP*())V@de=*EEW@Vm2hmXS)lazW`=G}bHleei@MPsgufcmXiAN^AETBs*?dNS$;2^s#UCB&7ulRu8IJA*tQ9X|R==<%(`^e(}?U<BV)gw--UXu;!U`DNzBX6c_`nrL0g|#jc4Zp@qNPE%cYC4)j!CDfc=`Cqgn4QHDNX$7n6JHR*$;h(I<2VUE0+#*mDMd|2gGr^SPc^?{;Ph`6>QT5-e;TXm4EQ<JcT*FY<}Fo(a|fO4%32;sBB&gf>YZ@Q`EmH>9y6MfWAD2D-pgPLWY2>E9XQ#ubtn5Cgt4dNFwxR*f+V1U5X8S$NV?ng7!Gc6`H%YUSG;e8&^C4dXS8j{r?m-6JM<fu$T8G>Oze$@;?A6ADy9_PnZGlXtpM?4Wud0l(Z=BcFLfN|M?Z$h$>r!JV3b_6(%b~%!@x~NVQQ?jG2aWJ5@XlEo+)H?Fo+P&L@g+~)fMQ+yaxtl&ioi}oPm>nZHhFucidPacDJQ5w!X4hMioek}tLkbU<1nVj6TvwocXdM<ht)+iLd0g%9LQtU=3H6=vkSM4#E<yJ~mF1n`5RAL_giY7eyP_faAi}HQ5Dsi}(nPxI^rO4k0PtSbgmL>C@DHq@IpR7PY9VT=fW=6_|JSzY6?O82x*=W?ZBBrIr~AGzn&h*e&352nAdC&7RSOc~Wk^w&_)$$_Ur-j)W7H^{%`uStS)*`LaM4R65fSVSvK6JF!z_Dn(93v-1x9m_MXJB7+q^WAO0=<Y9d$EyhRK0r9y);iYUKRGiWTk_B4h+BhE_`n8)yg&;}9*5_?5WbfV?y@!**Wj>~LbY5j+|T;y~fn0YWpbFmE-*t=z$)y@V>vvupu7%c89Osc{n2r;j`lBm%)EKO=~Q&}By42wAR^!%09?#4<aWY_8oB^~TViaGE9Yj(G#PMlle>fzF_H-5j}&Mh+Cj3C#nz;<6f4E=!3D;Q27KYCUc{MG>2{H=wR29q0f|)4b|1e4xxZ?$NGOI{0mYHo%k$-;_U*ELtB2ZfDs!ih|n&!ser;UOP%ZXi&$*5BXrmHw}HN<uXJs8#hpdX-oiGPU=!bKA#pOYBTYL8*+B>=td>HC4e3GKezc24!SAfpxtDt8F$i=8$V}&z}YJ$7KQ?2+0!YOh(@V3aVW$m6ziU2G@0t<*NfR*KtvGrc63PMT3KtjT^rE5hd$Fc6lWAS>4Q?ls|M@#{KVhvf(Sgg{b=@KdJFdT<$KvXsn1^@A%TPyq&yrQpro#28vl1n$cSr$VSpO~84WbiO1jHsT&vbfoIIJ2%J(zoLjw)~DYx))0(X3rfJ&iwGF}8MoAEEhnIbk~@qUR6RI)gsNmk=4ON$OHN_r>|A-;I>j)2ru5h<o*W&Sxuz#p+I=VY)_-QqGfc*g6&11Ci1p3|^9)}pSU9xKu^!=ln-cGb(9!?Znd&alA)+gNPjXpRJx`D<!wu~0Tj&__JhY$iygCZ$?s`2}REb*&1md&b4)ycQwFYE-l-!MVky2of(1%WiloO2?H~c_xX4O2<HmhRj2s8tyYL(XHA*c-`5DI-_it>INSF21P*@V?kYdl-U1$N@0Qp5{w^=+Yn2#`Z8*d)GIH)UXe054q=-#Ff3;}WeafyM)b}?oWF*XdNr)$fJq{iJ$+sf(3SBf9eJGBFz_m8x)LQRkZawP=~lK%+L*IqzDV~{hwwyJgN#FM6AbNf^Bucqt#z$4FvtLb)}aGBWjFW>kk&>L3~GPpzycpMOf6Sl@QgE^wh<kZXnBJ31UXviiD8jKC`{0Gt&7MZnUOAXA+bF>Z5W@@(Z#YNy)@1NwSoyIq9zC?mvh+Ony5+O^;OcwK`eM+f^2$mWwsfcG&)UqyP;|y)80?wvEIEb#Y%>b>=M9LYLlg?!(}NBP-m7cqZJ?f9K>N{1HcYYmUi+5w1s3kI0f1}R6-k&|7m&$hO!&aGx%rC!F9tHI9}-SHB3*>UYeo*AA9$jCbzLA>3TxieBf6A!{|Zu{HM_VE<}<6gu9p$`=_evsO!|0#LNi5eO=5xJ1oTC^wiGqkpC49T@(0M{UwxI^pExKxQP4l7%E0Tr4Kv0_H%B#L_<#OBuU=OD$o-UD{qoyf)mkJ;X$H|9eL6xrij=qX)zEBIqv3*8aeJ%67M7CSk?;9kg+q+)yQ2(TksJ=PC07tQ3!3}dYb--8@nS7+jeE<{QG(kCCt8~wAqj=7O;%IUXJ4xTeT8y9V%<$E~IA~;`z+-u3wPceOg|N#mjT)V!L<R3T_JdfSVlt2^XGG?l}AtHJcrEzY!Qs$<?dUFoIb6QaqR{TL16b-u<1a07t`4m;xjybN6dCv-^^2aP>I)p9>T(#umIAr)}Tnidg!u;Nz22F6PJM?nF9lq~s=&tMEf-KTzpG2|C}`1i#Z-tEA<0hV_M+Pf@mTWHq$_$VUga*z&*kisWEqj~A)I032snySFIw8tLEo%(wk`tWD6eeZCg{<E)!+D@_8&{V5S38=}mu4n8X>$Qopr@VR8*k+X<4FfM7XZG-Z;TR3R_T!eUtC906=&T+rf6^mI>A}wR_?vS#Hf{~g-v?QF&a~i`=wMV-0iD_A1VTY!SMjuW&S(E*PDeNpT3@))oY<Xo8ugFMb+hn-&DsJ?zikcphmNZSHVX7Rr6>VtdZ4K|#J}xf*q_}C+?(|&W3I1TW8fWcZT5GFUgd%y5nCrbSHLT^O+e2JeV1x?pV@5Mh=!oGyxUsjh&N;*3Gu{F=A#i#ncqlhM3urY_DU~Ww=rtaMC@ACzJmC9&8xKa>vg#@BqT_2-GOj`c!w8@#?J*sUX!$+BKG&Hw9~BFZq~wt(x=p8pGJsN!r3_zazBaDlH>VsRd%DVee)kQ7CR|T92+*8yqE%Ce;VAXA<@x5?Wa`X}T;BE9zSmXMj%(s2qvE-_D>2>(_B#{oVzH^lHR7NMHnYC|<<5Ttr=7grnfeiE0v<};Y=A+1Jx`8yLKzhn!D;I}lW%k@<7^xs)K*9(f+w@`IlXy&b1}>{fAOA;KV{zG+#|ZdfzaD`8A@TqzlMm7`z^_N8Sh|z3=u6p)gDH*rp;4f)@iA+#S1#_sPl4A)f$rQ;F(kY-@6rOpK(_sv|BKNzUI?MG)is$H;vy}y-SHR4%T|km)v${His4xh$wRc!hMD#*)hCBK(U;l=S3bqBJ$JDUCQD<Q5ky8(U?wC@Od9pym2Rx5H4Gu|7Hpd$`(MTMUr%NN%AFm!k+lMPsXrp6{ca2+%sdMs~rN}N2%IgjA4%1(GD7oDJmWj6BNM+w1gFQB0nQ0`YrZAy0hps9_alGrZ6te@h=`%Ld2{d`vaz6+e)?7j4rlCREW_s5Cs2&l(eY|EEYpd<8i~he#Wqng1?`^wtukJD}<CBp^$p6(%6&Z*?ow?XHqiNfn6RAbcIk5#8^2;w%ce`;Q&pQJ}AQeBbsSmSJ}Dqu~9hBIeNu%*ZBfS<lrG+ELT&C{Ut;*Mt%L4e4vluiP2_@5%%Gj^e)UVr@LN`;rJuUmj7U69dY#PD5RjRPUG&P+A?GW0^7vat$Gw`awclbN)}Py=~1eb!d`n=X+&*(uS=<ch_A63>`_VnXaXgo!f+5rjO6)7gGs>ch2oWt^JTxgviuZR9Bxm_jHs0H!8Am!?W~JnI(g^g+SmRrl1;Ppi5B1^pY-+>KPv+{BJT*y`P80sM22A#DdH(M`ne}W+2kN-@jm8-b7i;g*Fg73G+%L2dH^F?{m8MW{Z7O6F)t*TT`>k1YTmc~nmmUnS@t-M_m{eLJULVVDZ<$Eg|&POqDx1Fj=*dk0u$%Evzx}+*vV8?Fiq@H|JsA0=R#1;tJ1ggcwE9YGU~$!U1BdV{Zz@p+o%;zqu%-a&%QuJT7>P^wjk6{#-?x#9t#V33g;Pz_pZV|%ePi{T9G5gw<%J4Z}Ylaa6yaK=EQNiRAT`fEq1husVDP|U)rW)G%vEULQedn>`@S;AQCtnKTIYq$demQ`YDNZ^^Ea6h6pIPZ86yNQJh;WL>as50<d2H1FZiCSpN^O{vTldKfwB*1J;i%#JyXvrBw)TfOQ^B4l(%|qo~W@2CP>BxW*#;C{>RK`Z^Rl5|%0g%-^7|f9hcPrArSCr-jMFN^8Rkr=urMqsm*Li6cfeg=)qX`O=YD5uDL_gKRu3_HH<<$R6v^In+Ei_A-0qBOqH}oE+4~Ykc`j*O5b_68|Gn{L(ds%s~lxU8GOnUyCTd?mljzCYvE2LUSp3_zJc8g2M^CO2K*ML+DTM3y_0}2J*7y`TXNOQ;O{0Vn2}T9KY@>^1&+pStkGLuiW%5c^$t2Dd5>A@yz9jf!xIKtdf|ql{a*=(_X6n-8`MOrdYsOUms{r>79?62#Nj1$bF;Ix!6lB=G=Qgp8QGohcMY4q-dRb?^6?rSWwfJ(fRwUtg~G;duaZEn=Aj{GYHodUwk6<#koLkpt@6b695?X&XqM88*<;nO5%HDiu*yexQ|BouqQ2c2k%`TT8c$(=7QMMPopz8hC;BPBCW4c`p-h2ESA7GW=ic9(B+fn4va9s@i}}1q}34S?Xl}$G+&i`42y*yB&B(VJ+^otkqa4GRH<mQ<Ro;8#G_9H-Q~C1Nl1**SMCDl@N+zfBC!`Riz0~3VJToQmEY`i{^lGc-aZ=JjWOQQzjF>Ip~nO!=Ftm=V+AGx;_~e*9+XV72H)0T1J4(pz0f*|sqMP@JDq*>n%Z$%K}pE{HIz*!Zs8tbil+NF7a$lEL;UCmt;o)w=&<b>#H>#lAN*;*KaSv;pkZ^el#{G`H!Lp4HCPbyJYMhWesG(dx4}XV?zmm6{OA<$MVo|81ZS?n8Ex(9Ni7jb7P-%RtxGbJ*EzPmq41c_UTs-3^T!ql=!F#!PA~D2utTnZr{}c-81Ke@{EovU6A`-$h&O*YU$`Vl_5;gqF&8W0B0rhQ^PmGRPXaMvkz`3=hU2_OQ5}<i<Ie^@$n6n|+pbO5xMOp06Q;|qWRhGM{>D=|7lX7Lqg6irxZ*+pZOiKs{}I_3tR+`)THBv?gX&t++?Ehv&JORrUSm8qJ$~VQ-6PJ6h`-2qQg1t);5%-y0CQ~z)OZe=<~7JBnB$9+ny?tcCO9$?w&Nw6zqlo%ZJaTshGD%{gEoatCNx3uXM^73&E~^|B2H671UzcMO~E>9$_r2gC0JJxmekh>;`rQ<1w<x}|HlB~cKsS!jpGoUCGi~eze;RgfWRqjLWJ1E1f70LtZN7lSs$t33^Y23eJsw+ea^?z2mcbV?I81>(^Y>0?mxGfeAm7*S(xQHbau<{wqVrMaI6M3rCTO{>+TJngj#`v6=-jD`QFS{hTSLUMUZ#q2|E!yLT7mds^2oHqbyk^ic8@=e6DKf<e>H)j;Gl5S4N5?4>KtsMUt?`swTx=Jcr33OkDH3HL{V%FBx<AGF^8jYCTk>ar!E@=KHK(J^o@&3vc)z9E7Y#Oynpkz;v(WbQoP4&}*Q&KJ2J4Jw(CSdiylvgA*;nJ+E4*enE-}$fU6B{2l#1I4?HUd%*Bg2sVD=@em08bI8TFxaJClj>mM^mhEYAD&LPnOdlcFIfblk%G_^QtRT2~{3aKbDg67lDo`ynZqM2SNP5;UIR%Iq?^2Ig>vuIpaK6Szn*-{I9K6~`jsLLIc7}mw3J>9JInm?F8A+~FIV>M*517`tS{E74g>=HX4^>+h?2Rx0oE0>$)bc0KoFXcSq<*R`AFsUyKjA@*KTgf@3Eep)A)u3_a9DJWV|t<2zXKp@NJx>R$Hh2qi)kS7;W((8O9IDSuC-o@<}H!3jDO4V;V@`?^tQd^iM1~9tepi62cu7;<56I9kXKx3$g;1UJ$Pp1NgY^k_fT+y>(B%?XU_KGj56ioP&e9-apXN)58mQ11*)9#+-!rA6e-pxYtlB)GL<TUMHY@X5C31*XFo`-yuK*kqb)g}?MDrIN_<I&DEdYB5s_(N9!!77;%{<M)hc<T<Q0eMb&d%P2#_dAJ|_GlC)~B4Y>pW=_Sy51Z0#(wV3EgVTUNOFJ8zw-Nw`-pk;VR60alt;aC?{joxd6B(e64_R2a4w3|TC;UT?G<JNJ3JF=yFxz!&HP4U#VJ!>9m9Goa$bA9=DMa=7#zY=@?M4vZc@3))G$;Gc_5%M`*U10q&1#T5HL9!Fq%$-?8zYjeJwwJ588Z;?PNjVk{bH8}84aFn)|K9b4Q3k>Di2x%Vl#!<`&4nQ%!KMmL(9Dq?@N}8%whIIPKCJTzae0Bv_nNv!Ub0W>$hCMIU-QPJ9JC~dJ&mLOtW7&_q0cOVcc#b0zBax}*<qQtB2x#&_SlAy53aj<*q}W7q@A;+N88>co+Ss;!*#CTXdW}jCo%`Gmu#?Kt-eqw3sh7E2MT4zvQ@OXRA^<%Vx)Q}xKHg=H<G$U(s@}p@nH_X|5in<?JR9$B!3n+}kNO{nQ~c1*kV^+wLwCYPG0KASIhn};>EhuXkJ3CVoa{un`5~wz&m*}2R6=DFxs)rLC}bZphV%xLoJCB%zzXU;1J&FYc>sEJO_)*gzVH9KBPlcyrjI@Za-?qz1aWO6e5``XopX@qc(-vdtMn-qQT^UTFr-bA!-avQG>_2=4BRM^gc{~KA~7*W#NV;w7DZqD`?e%IRkbsj`tST!SAyT{s6)>0pOA)^7R<ms0A>UoXTZEM9s#!CKLjB>hcRYCvJN)6XoN>I0j4}c19FmffX**&ZjfsmKbY?Rc`d8L(XBz@Dopy~Axq&5N9Gxy<RW~7c&kbX$ILtb_Fir=@ndToPc56@`zb|1YAhW^(Rf^6t+9f@!Bs+MblxAt2&b~SQ2pfjXWxQe?9lMyMdnZW!GllL$(pvkf_UBpsv89<%Pw2me8Po@qrve5Gh*yhHlxd@7^R7JXs^gauDEzRQ0?SF?l&j#NtHKVZ>PM2^-3KJu9s`+M6s>u$s=w^G^}Cp`sW-g5wVNj_eN2AfiPmaHmdwyBbTu}*f_?~#GCO(jy~1tEt_I|MggXSI@&)Jwx+Nuwv78SeTn%i03scP<9}WFtu|IXvOluuEpLkm74a#f3QovI+@SUEWMm&*;=MS;`YbYM0$1MV261<3Gqs_7N8O5Eh6RaQw~#jXc27jXYZyOS#BiWC%q{Jmk<s%v-jQ|zKgX5xqrDHM0}MPK`OJSnP#*wdg(jV}M@oX=_+IWY6_Ji12&5Thjw<TP_3QoGEedF891ic}X%CB(R}h}U1GBJ}Y{6Gk@-ku1S{}`^&@IHnU|77oohtQUwFkTB`S6iF_wY%vH1^kIG8MT~5-Rla_4)WEj;P|H-2lZGL7y&uVbpnCHf@sj^M#~{P`1${*jUb0WP6m0<74vuZtK9t`H1DiXjKAiXw;RalVd6&UTTJVFoOKWU&N9owUo<&KX6kxap(#?p|cDFc9@|W6b+O;jJmDqo3Y>u*R-}8&sucZ;o}_FjYCsjsFCs$!sG}cO!loF3(a+}aViAwqkg7_z5Fp}gc4-VrctP-S5QQ<W0p@Y^Kn!*`F<NWa@7<iTM2;pwC%W5mG-J75L4Hk5P&^saL~t#k#UpM8V0&V;(Xqx=2NCZEnN|}b?7|nm2sO~dl7wYr1G())5$P0rRX;o>d2hQs=K~VZr+(!?nN~TGnHnr{J~M!ys|NGAIBVX&-5(hAPSMYWJ0pN?;M6aPN&I}McQ0eu#IndqrltDMAOAQn;wRZ)c*wezkCbFwbVN#2IvCmFz*Yx2&L=3%QIhbuGbEd!*RnVx&C@L`uSC$7h%%^2o#6Ws2TT~!-N@T@%x%295jK$G~GWIGVn-0WKQL}TR@99kE<UrxHaRux>BOM#Gx)Iw0@b$Zb*n4(V2;D89ZQa`@=x&ARgjt7f)XmgFq)M>iL|zcDQAbFL@iwzC=QNqZlMp?Pdc^>t*|1F^FfI!_y?7Z(0j7zK`eh)I_7+exn#X2-Ho#?C57h{s`U~#cN@?K6Rg4npT4;CIJO%RkGB#ios_3WQqXLIDXo1)q*ic3yC<+@iZf{nPG%Az)^j)Z`Fe158cfqTzS~m0S04c3utyQNm_jtgP@(Z!P=7o%{>PtlE(miZfOZ6!CNz6*Ni8FrB$$s%%U@%gr(`ZUL@ff`5Ps)?`AoV12A#&TZ4(5oTu1z6YR5HgA{?B(;3b!rzg<k?qL^DKP8JzPvb{xoCwxTi)ga)tiU%^wmVMZMkuRa^pzGN;IO5n+o|7O&mvbw>2m3+6+++03uVAi#YD2_YX+r|Qj?&+v+dt5<}H?TV*9YSaj5z{qdiA9`p#;$Ep!7?o;#nwDX(tkWxjBDSvZ5=Vmu0ETew?@-(a@8l=5SrFP0x;LcZcaYwY46+afAR?K=M5kc8t5$-g1S9(SP@A}!7{n{o-MMgU_A;d_ukH7Bh<HgqLMOR}1i(tQe{$tBFKzK+IY8!Cc`D>0i8sS{~w_q;Omy^_Mz$XYp%*fc9>p-|gvnrjfHQk{mk;$DGbT9o;XQE!}Z9ENAU_aIFYX_Bb41u}X*Nalb<hD2f8wy!R~;TImEw;W%>2XKz7%kI|>8_a6Two$RSz^{+O?Ps<9L6p5sc8hsU0cK7uAh2ItTnNWQ7<CO_&y$GbO_lm(y^vWErtioZl8+F(nT4$g+B;~&E}%E(+W%lojhrpHz68mC@88+niRF>oq9uhn=uVYv6+%NP+VG_RdT#D2WmY0ytN}froN=W@*af!2_+pL=;k3oKR5+(WKt<5sbgbhFSBv6#>~&jgUz1AqwDak)VwnBuiLsw$u-AwpoA0-e+kTsG`#LC4pV}7?$C9H37sQ0NJb*YxkX8&h^?RD~MRXchKWDlipyOgX#giF3<X|U!kUDE*4vr5vdfT}ofiD`IFE~iY0zIo7+L`Xgt5NGJR2O<X{C4BS-j`PA=?3(XT#Hp5&<xi{E7x<VUnYgIx}iRJJcmsjykf=_6_@EnpgGPkN3wZe)bsm;*vxyOK+<)&PXi_F`_)3@WgX>zf6>G&7dO*eQ6_bNH{ZWDd!uq2_ohUp^IRYmFtJ996!Ax8j!W2L%Z#2I38f(jOEI$<ML0n6b|qN;R4&8;Y$WGi+GRjq&Z}gjXz>k+X1TjRp2ZS`D(@9L@wQmwHpVa6$(9Ex@6*d?oWdqAS}Z~KQFZF|9TnFAxIcL~0ks=Nid6->>S7v;)q6yqh=KKjkf@UH6wtYqTL0iov|(i6?de*Qz2LuXzhcC%Y+hQrTb@M(f^PCiy%VA3I>a_aps>5@{0Orc&w=iYp_E2uT54?eh~s_Fu_q|Ar^Oy2#yx&!V)QT33R&9;9TL*pdu1rF1-(%O!+0u=`QC89B^8W<c-(mhMJxDujXOSv_7Wqngw5?qgb;7SyhzGA3XMLOKaJ0fdSn-cceeQ~j^O2_kLU#Db1B34=_7Y#{40Be;|4^<WF>OW<v`Emgau@Od``0GwgvFr0D-=U^BGcamH8L_momv7Zz(AJ&XA@CaIQkMHUYzP8cAerXNM|E)}>-)iHK*42b+lMKBAGr#6rODn&<5_b&b#J%19Y!QMvl`J(lFo>cbs<S5yl>X|beDP9mrLv^M(Xd5(DiGH{6nn<s0(&Mi{q6j{5{BcI~x5^M&bJmaCZD3p3Au&)QbOo6ahy1atpEYPu2ecGc{#tYz<)kPsPhW>!v6&bDyeJLOJGNXlUxCdNgGY^kC1S5=}SXOCo=b}TRe;kJ#Sxs4OO$uEz7N0@e@@9@XlMoL<AfrD}qrNxFS2_px4oTkT#F{@W-FYDqo>D;F`quiq(~3E^S?Nn?%<~10p16b_#C8E@s7^rNd(TsrLggdMVhz22h2^@@DTlhd1_1vKE8ZP6iqUaQ#Gx>!3vq;i2U54~bB2iQ7DWZHc)v2Ulg{U`k5(m_uby`ffjhSuBBraKTLjG9A3YllkKQ;=W$ull;0o_jA$$O1QMwsxER4qWkQUH9efb_Dt!*LVE=)?|5Q_Erg3@^ybhY3T=_OaoV*YGWD&C9zn&AF*&jq}Yuy$6?P-o9qpoy0rLTS9P<NJ6F2<gD_x5Y2zg-Z@FW^^?4*iNzQ#XTY=P<+_vTf<d;BR|L(a__f@s**eYQ*U%eti2uDIG!Ky2P;b?A-o+=_e(Aox(In$aS+zW7LUHC88cEFjMGg6a=GKJgw#nWZ{^WMi_at<7dLF%HXrd4lxi;{tYnJN$dD(&kQ1~(aPWd-v)iXkmnDJf;j`m&2;5U9ZEZa-M6026kc;koJmy+OX-=|Qf;qXb!T~}jF106K_qj!7Q#1h}VMi?`G~XH&Lb7XwEe?)JM%}B89#2pWtZRtdE~ax!AF)#4GUF*cskRVLE~zI9f!v2?^x4x#U`5RMPYTIart5#hUAxwuI{CPg8~b==yh%~?$R&6$0AHGKvQT}mOQ*cn4q$LL7HpYYZV%cB?gmKEDD$h%WD3VbWYGNvQ83E>{fc9vWzAfCz*o<ajSOch#v1p&p!nGxX&E9vMnXcb$DDOYUKEV3S|)&?>*5z8S|zaY!pK34<`H3~L6p}RI<*f77}&!Wb~<>pdCOwe(6N`P$JX?bZ`FV_K32~_t!?r2`Hv47t>gHWXZ?*eT@Aegm)RESQqya_+O<kyMR%`txux@qjw=>KWs8l&?<ETo@;b<unU3%JwFQbmOcU!u3h<CD$l6u<LqKi|Pex4!7g}+O=IPr)dn(Qlx&=`Fdy0kN=9|zOzwOAB-%%`hP6WK4{;_eCq?N(35fNKhQU}b7k#R8Y0EK5LocB5V631ygPw@MY%zq-LM#Qs~j2`xAQ&)vqr4;wbIy*N)j%iVOZ$K<wBA&XEsLb^;(VD{Gp25g-6us0CTZEzom9RcK5WzatzqYV{=PyGgOcSo!xTq1~?vJ8Ds$uK+55~E%kCPzB<a&F#JTnE_14&$C(#aY;>W4PJ&yu-w=6cawe12covJP~xMGD$xm$uTPKLmt(gkK-UN=At>-?B$AYxe)3LznCGV=*qKtY;+gJV!FVwj8O}<6SHZ{ID@l*t=V3e;1RkBgnb>p)jVez?@gZI$m5GemQ>o=a@Qj{^~}#9$~51es#Bb46G<g&@)jg_lQ%<p>y@oj#qmBL5MN_Kf`_O|NHt*tp_Asv*X8!H-798dD=xOf3d%7`dHvOekIe5FC7todPU=SSr3CW(1~7SQLLxT#+j@m?zn7I`EhbavahW9aozpzTIxxF9W|W=O0Cal)Au|6q@C%x&gsMEZD-6%#+z7Yn!?zi#o}f>1sDaTUYcXiD+ZphxvX<}ifPCVG@lgYCCzWh@o4#ok<iR77X=~YLfT{LSkkK1rEtr_N^HMYMq^8Ll273&DgRMDn58ed)sBcTna*SaIe}Zt%c=CbCe!;UN+XFdv4lQX$K)S15a$BWEe#_oW86^Vl<64gNU%2{*JxT|UtxylX^-AB{|LjmU4XIREkNpeR)yzQ!jiKsNMDhE2#6qs{@fQSJy+40X`G1_djFP?%N7_J!jbN#oj!Uj$nyEf!4r?NEh|QyNRshf%8sn5e8T9QOc&J~WW7!wEZ1WdnSFAhe7f<jb}TU=+Uks-LyG4jsO7Oh-mQ1la^uy8gP%VA8kECCZ&c<V?%TJc@zSX4mNmaMVQt=b$s%lsXN{OQyzKa#5-DaV0$+c9Vzf;$kI>b2aQCT><PcKG21$FxmR4SI^S}nyz|zjsBg3LaeJ11mGzd=%S=1;Qx;C@2A<y^sSa}v2JDH&A&K!zys}QODwH@v_LGW{7fEXbseW;^G?e_9rUnmBnp7S-Z$!{1yjLPs>m?DI!#nTvZv~o#ZgdY#1mb!+gR}R-ahD@ijg|UpbqfZO*Y8cxk9~htsa6GSuor%U>oOea~r<egVG60BB^m9013c+~hLl6{vd`HVr-xp<+JrR87L9XA`GGGfBWgWTA-%(+@;0BTu%PbG%e;1x*yq-aw9{=n3zKlP9)VIu?ORv)2#eN=36R*fgH#z?r`tm2xL0EYokE=Ln2cwk5N+H{N1${;?{VC#$ll9TBnEpY4Vm$4AMN-(ruyr&K4aA-o71#I|(QlakmAOBjU*RA)<PfH4ohOPs2Zh{K$#kd*dz*KdVN?M;5x?X~_6Wu_%L1FtR>aQ(fHV#(`T>C#qm?czQi%Sx#0cK(;_q|lt0dO0XfSPk?(IY#L!jy)+tHR<hV$J^<S6TV%oE0UxG%K~Z>Y|KJzA(*xcd{gMM#117A|OvYVnb%5;jnZ*9{aqEuIF7?GT`F<+SOTu0+6;3gigQ;Zh~>coz4_ZXnqRGr;s*HiFBc_Gtlgoz=05u}x_jsapA`ST$Stq%g-mTjwpX@vzDKnXbLR_H?BIe?fs<=Eu_yYOOCJnh>|=b0O^@wJ2uzq>A$~w+0W`#CfnU)C|(bP9$3<vS$tdb|+KN2|-HaH>X&J{rMo`rX29=Ednul9FHHPmqnIub^Kol+a95#8L(ES`hLdnw|)ypV+-4I2;mfsQ<+l$o=q6X6YFaJ3IM8-vCk{SW_Q2dWHt72BqD;?Tw`+~cdZfkIVvR+;Qo`k{D`)2h707-Mnu-pbU<`p97pTgw<}(#*QwLLg^)!vD-<rhSkAFK2^EB=^ht(uA9Y_vw0eDkP%wJnGfsGFrm}MkeX?=(5jB?Ac_!cJ0UE(`L`5zH7IC_7fg^$i?|;;xV1A8Hlt_3S{^wNNKmMH9O9X|Vz~?(13cw&SV3Whw`ga->^NV)%0=CihTOEog598g+WgOp&_uhSJt<0+xddKMl+JN20)##QL74)qRrS0KM88@4aR-a$DkxW4rn`nYy0Yhsbb5@5U<>EY!kM@{=5Q%ww8n|Ec);G)M3^ab&DDu=HTDFLi%J2&a<lk#h)W#=fbkM*S`c^<?ldBvan#D;NdH`{~wDE9EXa773ArJuIqRjavN>%>JVFzmqB3yeH7!qVqEfJw@FC8EgvxtT*av_cnG>Dm&p@PL>bPV&DyK!nKzhT?bHud?0M|Imnw?h6tCl~wzFvLUV*apj}XMp18iVCkux^&*Bo9YVR-jDEwhcjjT-=6_L=35w+J`bz&zi5Ddv?N_&{Qn;nrRZaqLJgJKwFq$gJTQFYlNm1t{2XQG?9(78Vxfqen5(*8@tuGZ#K<v=ep;S-D65X31^K<^b+4_dNn6d4@v>4ov|wbOY<NnTm69QRK}=NirSKNpeh;x2_Xv%~_&AthMtStwc6EsWIA-8^&$zt|Oe5XIBo6o|sE{Vh8lPej9l2KbOIfRqJrWY)Iwk+**b$k-?mfuwuf84Eyr7|6e?8vdApg50s#_pHg2>t0D^%l71Bu33fCc}--p<7<9!oY2JjDD|8v{bZ9v)XbnQzyCGtyV|vGMi8)Zg`l1b=b}&mv7=JRj3b(WlPbL^QCsx!$Trl3zKv&kez+GXinQEYAcb><XUHA0aRyiaJ9$_i+N&SosD07h7XKyBDw{EvhRUAIgX?YJ2}b=|5`wf7JH>sO|qz+yA4s|2egt?gt-OatlN3JGGq)R$ilv#hT=|)b^N=Qk(859jyTYyjKKKXI`oW15E$!*OaL$2f|!7{;6_2YXayZaMu<ZgkxSFzKb3qjex2++6s?L=(>^t_Yr@VE#-bo;C->tH6k=q0yJkrn|_unh-~~45*@#aYXpy9|NSTrQc;+kqnz@~*J;97STP&#gMoK$^C)Ux(;k{|+LUr(<Fs2nCaeM@*^=)CLSis9O$2^uEBlF3xkS2a#NbZ<9#PWqBjAGU$JCVIPmt#oG?V<rqplfAq?6LJOy1{~5RONLre$LOMOG>Tg3m}UrR4Qh#~y}tf+rq^llAe;_ri31yd1!!7#WP^wWi+*C*pn3;q?c*czh@|a7v?{qwBl8O7iE}WjqaA7+>Cuouki^*Cv;%GbsJl^R;76@Bj7Go*5Z)MP(u1N16iqt8k(55r_Ht{3>Nf75+YjzjsXb<W?rf-f}>gW<~N*{q~!5tMQJu7t>kpp@iD-yzl4DmCr{M%lQ3ZRVfR+5A`e)RkvPRj29wLJ+ndaaP7y6Z=7Nxa`16($F%V?Lz4C-$=5jPwbnZV6xs5b<rJPDRq7TBM?;E0LbSfn-H!I<uoeoUZ~oVhq4zcw>mUQjmcR8B`lWcbY4FFtpnm5uv<leE==;afwtw#-OoWv|Y}z%xvw@bVNKb|h`e_!EUsm}3_Fv`p5MDx%7HAbrrl~$h=2VMeh&W>Sy-0DRH~95G<&K6RmP(NyWiZuN&;<gB*g^|LT}6@Or7?b+ny;4i3{>%M=k4SUo6d?3EG<S1lRHe*?>&U1nk;}C#WO9`#k`UGm33X$N8vKVqQ2oT_Y@~v8f{(rg{<3+L3&}X82@uV0t6&hpC(pkFy}vi#64WZJiCSS^63Bfe{;pl_#?;Pf?3Y%L?`{NAQdTz$_CizMbu*3Baw2PXyd;;ps_OQaV8s`LBQAjVYmw83n2e^3J!s@m(|3!d5csGyYR>ClGa)@o$-#+=2*dhb0h(f?45b8>^m#%9o=!dSjdrl2VFP5zsL{XUkuMTdo-ydYrWs}%-8K2NRXY&x^ri`Q=j%|6KC_8@rZ37Y@45RB^s9;-21&OH)ux<M}}Q$OZ%S$@b1=6qdLRR#~hj;qj!j>+0&?DcUGWrhF|+|Bgsm?VHI<34=wHiewlgJ*z~9KdRh`V3Zf&q37mHc^MtSdRE~yy@{v|v1odnIW+wKX!n?RXkY<g6Ol#%`@?BwumP5XYfPl9$RgWZ*2CyU6&h6#ePt~NY@^RGTd=It=6oHE#Ou7S+oO}CXLR%c!N0l&o=MSL;R-(n{cnx!~+vYsOQ_7FmI}%jqkP6<mkpD`eTzE~bL3V()AW9$eSBzP}6f8+L$>(Zvc{v3*g0rhA*f__-6C;8-$C>1rGS2-<Dj8(~nc^O`^!-V+XU_3hJMt*BuPG^n%xS-HhEb-xOCwlNxG>Q~>7QP9c0e6Y_woEHmu`FQ2#>W(gDIM)zlW-Ar}Y`HlcV91Zx$$v6thC6+5XJ82!c6<V2h3Ow7z#N?;<cF`Xs$b-<bY}hDw2sTXVaf<$vwo;3IJEd9hWF>=sjAdE4^^Ox9O&YEx!&6kop>!7vn&=;Lge_rx6AM-`J_Tic^8$a@%HiM)K2yNe=KY>qv2jgZh%=H^-mT+3+AsU_$AJN>eBhT!us^BNj|$uh>*HyY?zc-8%*VdmUpH73K1M=nG<f`lrn4a_YU_N`0|dVAzPp~;TF?Q+V%^VbjriU&84zcJ;#`mFP#UJlG-?9fR#aNlh#oJaR%BUw*2UKmf17>c&IFvmUY!=d{?iklsI@Of6|TjY6pQLY8gc(d8|_fW(?Fk*J%9l~#C@abvpeLf`6f(J{p>S@Jv-Dp#5F!j>{Kj8BomzMj0g<$r&Qpn~l<T9}w_)gPoL~bA3BeH!J_(QA6;}ns+v?70SHv@HYlq0a};$FlEFF(eszwYU|SKPyow98}GCjJ%1!i24U1P_<w@TsuqtbQoGgph5zEznE?<a8W2Vuz{g#EBbc@A&i3q^`m!k^{$c!Q2P=a0`T%le|Shx@|6@$yH3HU>ly+Y<`o+^}Gc(cw9XPYk*Dfe8j`dX^Sy#vbL}gh{f3=ngy$*zdV5&{v7yWg?V~9qzg?3QN-wj0DHm&?wjI|*-X{?RzGxTycR`%w5>W<=A6dese*a1jo=ooyUS=i6WVT!-$gV*W7cC?a_5%%C-<`vUD#kCZcHa%Bq2fWnRS!I=5albpOR%7RyD=36W-VW%2<5yNYfcU9E4qYf``~7&$RUAweok5W}q0S9O*5HAO>}`6x5BJ$nNONVIRW(O)s%;K`MKjS@L}|56VJA%)IQ$5r5@t4?uA5&m00(gF@96J44EbLC5V9CPP?(#ZhLQ5b^-&0c9#rwr7-tM*L+jK7OZ$t>dHfj9A+}Z8IkwrYt!%)5_e!-$gs#HA#Kz3nUg_%Vn->izbUb$Uz7C3P&*y2kgF1u-9YM0`(u>&fCp}2l?%>H!ScF2KP_=0<Ara{ZXE_>GLv*t7p?ficdo<Q_U$z5%L-xgfO0Z{EVo)c;tS;Qaz%EBLYrYb4F?OgJv$0tHwjp1F&>&qnT9zZ=&9rD_)$%qwjEngO;?=LOd+0I5+Mi(gJ$$>3)|$Q#g#|$-FOmNp)*iGlYk`^l1pfxa{gBb2^RdUMFOX%*G!t+7Mat-X(YDDG4C_l?2c!eI<sBf2_1?x&O?2>=(sS=pNDj^i&^r?9PlhN+gz;1#b3aL6SPwak|r=^vE{o9I93*DO5QVg2vsL<*DhRuQ>rPmP5n08F|(AGpmlzC?xwK)Af9r?{Cm{dpHE%@>f)k!7Su(+{vRZeNUG3dDM`sjW7S%G<!Zzmt%?Jdn(@86+1XgIXb)Z@{b0q1%MyI@Z2A_vVtB=BT@&CIS3~ZOf3M`qAjL#nehskgPb)u%Poa1qBSK%iCsXq3wfsDQZ#w}*t(AeUehrePM7WoO=UIn-f`$7InAhNY50%iOE+v?SanBp=a6?UWqjSgyMUj)$R@IJT$3BrRYZ+m{edTiLobLj^+60%q9wTrf|?tdGJX-3BpyR7^?>=xo52PGIk+CDEgVVoWmHyM)Ev6`a-8>;cwDyPeMTKdQGP7uR8?l!c%$i$7K2>?`0*5=bQ@mu`IOH12EB$5bF{$idM%Huoe8HjoBCZ`8|3XU>ogXic^g27F4i!Jl4ZZf2VK83esr-%$HV=1QSRYu_jtt9%E&wpN{2mY1S-z_k5}}v5pLnsAK%IUvVWB7EEH1YJs<Y`NEczcvy7e0BfdawVtEqn|DJ36gX2%#ujRu2@3=mfK0MS<9;h1N*!%eh99e9sFvC+E6j>C>?mj&tRd(AS##GMN@yT;^TD6sH6j^AL$UNn-Zow`|@9OBl@}^*Si%$NM>K~AWc4!e=b&DbuEEnMX*jI;&F2cyR@HL=G@5j;a%e;2RFi?siD`r}N*~KbJ&gH`fLyJYq6}~wR)9bGf9WKDq<|!@~OpCyr9S+1&?=W%Mr&T9BN9_T)$6M=*Ow367&Q9rFwDNpH*aE+48%3DDpp?MHSf9rtd)|r%KE}^9zVZCbj{Zl{-v+Gs;yw0+<MI5)+QfWP5{j1~9qpK_r%PyetMDa`P)~RL;RGnb8FaMN2UMF|5iZ3PjH_Xh{EZ?S>DujB0A-=b5sF1$8JjP#7I!XKgZCj>^olLOz`i}m?Xw6~>GArFUJ!F8izNV{c<`FWWdeoYLLSd~ctHYMM6v}TiX1Y1hAsnI@8MPCt(i92<GEy|AzG#=%~!5zWOu00f_BnBkaeSi6zK-4D)wwz<oeuzl$DI5|C>9py^~OwP`bEMe{>j*7h*iAL1v*&{l-~nMP)k@X-9x^(`)<|dKP|vo-MI^=2U;#IU2N$-?kZ4sf5zqm@1-jJUWNvgSp8HY!JDa<In_ls^<d5-ErjuQZ*WbnC<?s9=au+sf<O*TNN1zo-b0ceL7t<aqXzRj|bts!(~K7AivL)`8S>_1mQC>W2=&6$qswBy}(FS>GI+u^0vq*YooCU9`Y43Iwvt6SE&>Mn@3soPDBHMQ$eg-$b8g5O81QlyZ*s!T4vGsr0og}LRUlP$80*qbr4b#0)tvE4(1jHiDK`PfUVy2T;aRWXIBQ&@rIt~e799!u(?+Z@n~;KeO*9#zr4)YatB?T1z>s@u)^ma^HyM$w3uR@k<{)ns8_)BtgB#&5DQQ6X0J9|FoF_CF}~Xyzq$&We<l{|xB85|4V_+(3&x1>Sbzk&NL(eX?{1ZOmq!(&hM+dtr!O7P<u&Uey%T8jjj6P~dc+-A7%Z$;DO}%NX8hDoF!!6qV6>M%VtmehO1D7||6V)sc5nhmHj!8d|4jJ-2f!_l{5WdF$4olluev4c%PqfL?!qqG1slHPg!P>sz&d2Qt8Y3N3yZ3083ze{Vfl2qU7=wNSk6!*v7BPZ0-DGWp<vho)cx**?vcW%Lq}%V`r>tY%%erJxMq5Do0pX5vt8lo42Sd|eXk4KND99U2Llq&K4->r+91FwU()$=)P5>j;3SdK9y6KCZ>94u2Ar20)e~kkhZ;_)Q~M{_ozAi9_RvcAIoQ2gA!hV<j<TaJc7E<U3oN6Q{09YL#tY6`R$v0%(|0ODgdOW)3svlvX-Sw_HH8|+;<bDgn*=uMk-`K9srb-vRcz*f-f^+c?UZis&PvISbJThGBU1RKynv+1eWB2~BN8Pi?ZG^A3(T#8)CxiG8;?PS?_EfA&fC3H;{2A`d&*Eb`a+}gC=AsOBGXWxjO!N1VhKLi`1|DGO|e4SaNy~{t4ljth;-g`U7=vGn~o1~JZjsyT0vv1h=DX`d4^&9v(m6$DGMcZX0F`}pJr<!mCrCvfJl8%wXJ)`cLoXQ?|S`1rsa@GURlD(`|()q%?*i1nNnAN+tDd;Kyt?g_<wdKnvS%vVTrUDJ;60VOwlE#OILHGXBaaQ?r~6VRY5jsdYd(+XrST`Y2$Md`K=cYSC<}w!fv1AuWkNv37KRpKnS~vwTOK8Vhk`kxnP7oO{q1ar4R2XyvsCVQV$-uH&t?b0p7tv#|Ms*U+h61G%;@}k-|9FWE8I0?R%u5K<`<dAB)nw!mj5N3hZ3RUVNiiycW8&JEMXbKjIm__5Pzh%ELraMA<7YEfmP(tcycv^E@)1C1&f#6Ud$?XnSXXOmlWp_E?XSyvD{bQkvr2(B2BymK}8fecWn7;bx;$Eqv`v%5%9ffr2Tzjds`yOo}2Av4A0iMLx42&ln_mw)9lfe68zbFJVT|SzlXSGO5#aG&1gvrw`TLm}3Sdgli#%9fwzsS3K<CvKQvD6;|};3s|4#Rbm&b%h@o#w(-+`uSkT@b>9TU<xG85CW`9vdm<{OKN%Xz_^$RD<kpA!B<6B@;o_0untg<WUtt{vfXTr=&d*C_F9cnt%-3HZoiYs=st4b3vJfq!TlryF1g}LVKmN4G04K=r@PK-mg_MrFcL(gNTD&QzB<ca>a#k&muS@O!<7Q6Z<Y(QQW>Vx)MDDcj7fteYOC&+Ec6K0+{n0Z^KHVebR4jcx=35hRaBg(Kp0v6r?>)28_z@wYIUeBo<7<(K;zWln*|M&(01Y9u2sMI978H^c=zhBMvWi`y%}YRZ6f5NqgbQr$46f9<VJTVAJ8xwo&X@zcTGM}``(7g&ICsnb@pZ=hYChMw$+rm91F|GD=Xlw9`;TBg7C26srRSS`>slg_6onL^aB8eh7>8{Vnxt)SZ62l2p&~OHyu$i5R_ZasgCeb_(GP=u;HZxrf%jtk^0k1etOcxUYB*f$kANy9v2oXj`Q<p~Nn_<wZ3Kj#a%j4M=I5flYN9a&x?iIYgE0#ZwCVjQ&zrevAW7CG#P9o}0_A~=6oE5{9rKZRNa8v^TH)*7|89))q0qWzLyn82o?emh61k`PT%mQRiS^4A7$4H8+vj3-3So<Nq;zNLi{B-!V6@UN%;xb-9>8iZP=nyHWuFgFA&iWH#B{V{UP_|NH?i3VMl+f9yp(*bjOl}7cthW_^=VWQ)ve|7j#jnRR~|(dl!#8k_F^9P$RCjIHy&43ebpi*<rS04%k#@I^XyxKk~?1R{Rlb8oSSGWG~Q#BsJ--kC3JfR*GniGXK?`&9#!#TX)@lM9upSk&2ze4XdWyZ_-fYhWcPeR#qR3WC%^<ZNiZHFEd2jBhT5dpj)K4(=-a-t;4`S)t+95R`MfCH>wSK?8z1R>M>El7xQDXKkra~c&^s}kyk~IWmZ6PMRr|zWGn~#V71z4L<SFec(ZJ_G<{if|Pk(N~B95l2hI48znm&Ub5`!G4;~WO{1e%O9M&iloDX9x=O|*4~^rEcYUj*WgH)-?EYr>|>!Y+(Re84!N_l3G2u-McXnSXC9dm!a6GXpnB-jBbXEJij!T)5-!c2OVi;3YSlTN>ANTMicAk40!Gy?YceWgatEfcr8QtOLHc`2g_OB%ADuvIwM%;jGui0PwD<iRCOWjs73Acsl-zp(&Jl_cg9uw|oR%3a?g5i#(R`zKr^X7A{{=FkO-8b12=)Gd-p_0_F;bd5)Xl=aB{bsXYJ$&7Zat86QwS<Diu{nHMuleuGiEc)#26iJ!Ypaf`elUbg6?;%6S;xB#$z#sD&XXs&T?TaMVVC0br&%NC&`(%sI#H;5ionU;61qkNxk1HME9egVy4$7afaU-KIp%_HXa#1V%@RS>f9z4)MLBhL%L{Wh8sFG1eMJYH6jG?Xo<?W|Mh6s>;U-lEJ>$p1MPu0LKn1Q83cR%775=MqGK;)ZbzkV_-<Dgymr3{63;c}Nb?)^Nf?^|sBQ?_32F?$(Azyz^+r8g53i)|1F)KHMI6dlCkbLWA?de4^zY?il~<ejjefR6r*xXBcFmy^Ja(>i}!ksE3u{bGW^Q0;9%~gq3??Q{4-NMR9$T6;4myM2{DV;J&&Kq|QH)y0X0S8;n!Dwb0Tnw|(!NfB#2R+E5SKgub+jbZ9#vWDz{v@32q%7nSWb=^_A&dCI8cC{l9pT}ykgJ~^)dX2(OUdR}B5W1`vF?U4aK1suAn>|xcI5cyyAux>84^&C=9{yS;%;Vkng^lgFH)iSdwYgm{5qJ}G;BWtBheb*{u?H~yh-21oWuQ4(N*W(f>+xdI>>(yt+vfl*|A-r>W`RHVJTeI+OFZk1$eqFMP7z(Z9;!(U3*<&3~0Su=Wrjc7nMmNV3a5s*teU_whrE(bFCeG9ltxO;C@<>|@E=Z&tDWltk!6Rvoi_ErCF@6`l3So;B@g8xY<%I+>JbEJ{?~e=G#S@`%O-xBT=ijvd)M72is2Gi*%3z2bHFm4s%G<dZ#a4!hqi+mH<;txg{Tyi|$*f!%;hTJ2X39~OO@BZ!n4|V|Kp)6we;pywdAjdBuT+`DPkEkY8V^Ne3`rOiqxTvYZHixVP<8TAj^|#b5*2O{Spx807SXz?1sR$YI6uR%zA?bL`9VzkuY|^f0O=d^n?jUU=`=Ot$2`-nIL)Ppj?2)w(=8|vId`26)GVvoeSCu|BU@F9)fOV;nS1m;zVVDO?9s|e2U|$|%HfseTP0GMePwR3Gct`@xS8h3laIOK8PEi!o4LX?6}meBcX$4{UYWCB)>|1^D$&D9l%Ipcs&(J2Dx6mf^@~ww4?jv6-=|xb@e4JlC{@mQM_z%6#}Rv@23`sU`zeD}okL%v6w(>Z(X=7FQgpIcAOC)ALyr~8xp67KG9-UHw$aYS;W<7a6rJhV2Ess4MH$t_xCHlaj%~6x!Za`=Cry9(oMVmLiQmRsaOA1$KDltznhe$=mA^B#@v?3}%Pp3HxzE$afsmZy6j}B7-q^;ah9}Qg!@)F4=km%dZp1|6z7IoNdk${eMVcb~<qDj4=A%TjM-bnlsIC{$39`Y&e+zYd>K}uf9z~*ptf@$r(uSCQALFg4bMw7Tn~T}HUO4tYYnR`JI2&z!p<)g?)v8^74-?m;HFKao{;?vE>;(!I6EUtFHp(a&AN=jTgo=86F@4|WCli~|IsO7dKdzIPTn}PO`8AH=wqIW5H(PS#7a|sy@r-W^mqopdb{5SunC~SG=C)F}*HCfo7say>3y<cXfXH?K;Mc@d%aU!6UF5<hr!M3x>=%1}E~-F;vctcUll!z8e_BBW!7Gf#FzwU9MUHm5w;DE1JG<{R%%N(L+Ldyf8uG5<Fr1emJt%emlRaNJi1>#iBtvxLHx_;Sd2JHtA_2j_x#$x*?Yt#ONw2GSPt;nc*?_9)-lSBIC0wgqy0-X|bLdly4$L6WsT0#zs3Avk^++s`c(;u+yoaR6%u&C%(e10pQM5C_95Owx&;XyPH|OiGPel$ZL^ygV#K%#Zri!|!P}?o9(qm@aR+3gdOOW`3ATp00J+3=)cYvR1MK!iH=Xj&b%&U?&7B@AbE6Oq%BU&dJ95K&8z3Dm1#QH8+4&@h~JygW#{-d;v+GzXv*L#)NDQ}Do**1=aK{D}KA2xZ04|7bQo6^i~+;lP+h~y(cR|rq!vDbi`-6JKPE^G$6D*w3yJaFTL;@hR%8E0~I>hEfDTezJ%c^~IiUUonGFX%~xO*x>ASbO|+f35IBoZ%FtNF?XHd#Hd{q8C9*DSaMAt7mi=$v24%>KS7!hU?~GJKjmV{`e?|qtiP1F!D24(xzF|!L<k87s^^;Fyg5hUej#eea#5R#dpNER%CizxY58`#`AzV@G<g!24p<;Bad?tV298?S==2VQtCfq7CoMbaa5&RCIK0*=GmstjTj@#pr(_$dSLTor*d7fNRA9E{k3VpG#jtNs5r-cc%Gjtm8NJj&!R8fmn)U@-W#70i;(CP@_7ZIOvd65yL`Jml)Ts5r|c;n0%t3nHNgOsTvRfo&{pBv|6|XOu4a6^h(iU(&#YiC^B~;__1VK$RThp=SIW3Ox}1|mwn_;mjO+UB;VGP-WyQyL$icJ-?5osf<ph!Xxh)pbc=V_RK8(6fPFsizf1Qf4xv#M#B%G%mITq@|+p$Q*>r515lkz&$=+w4HB_h3LD%_0LlFKe8qF=?fpqk9sx&v9=sSJ(*hzVQJ9qQ$(g^iGm36JpKq({tsGwwLcrI%i0->7Xj3AQq(#*y1s^K@HRh8+vh{2IH$<yk*gqvf8irX{}_InPn2@@tK|heMJP@khGCJq{eI?n-(p62~Pu&Tv!Nlf9tLySO7Nj@X?L6V2NiD-sh*67-BFyHG5DaN@)IN{t}FYkuFSbcJ^rxtVnJ1t>oM2a5j>6#pM6{y$Lsf1vpP51{xxRz!xD*emr0ikIOQ5|u(%_j^!$_|WU<HFpA~QiF(j>z~Yha@baklK@Mun57=OR8_Iy%cuH+Wg=<XAr{g;g|#To)qjaha4w`Q5`mfLBF3#AuT4Gt4%6UK8PWb~x4QQ<=GrbVZX_XH5YiO8n;7dzp}U*-?RQHDeed|sbMudA=Q=7W5@8^!%lU}(p`y0H6Z-S0N0klAi^d86Nrie5!$y-euKapsy#jNTA5`~tvl|xFhc;K3UZlelRrN&%xmMf`ik=g4VY*Rox%!hck9Rnlz=~1?H*ccW#z)^iRO1Y%HSk7;c;|vqFL_;3lMJ%9ohxPJR{-gGM4}#XLVIMO+jJxQjCPPgSMKf#zW7F?HR;@9bbW$pyr>IxzbB;L?F+l$-i&92Q<0}3S+QXqkH85on$K4@@aR#Hw-TBG_HVwkCBpv-yIu%pWo;6W0Hg`<BR+!~f7)rR-bZs}pl@O@XMYnTkDnz(Td!#Ka5eZ<Mu!=&mS>wJ18zJ!rXNz^=JjO(w?5hUB_18~9E4GX24TlaQJPUTeDl9WbCklt|FMU(nDP1QW)9Szm3C<S(c^V?jFhrWOCVJT=r=T35k(7o&v*%?V69W#zVRp)t_~aT>|c3&>q$&Tlb*yx3U$^6X!wz&h3id#iGQ7In!Di-YQG~%d`#Q%!bt%Iha@Ma7WV@Z`U`n8Qo^gE{TlXP*g2<}ukI;<tRj*F(pk4MeGa?VT_mNB@;G0J6ES+*ubk7Htt%NVna!c6pYy1&(N)ljq_CBrf8|StX9W4{zdqWh6zprmkrLySsp2lfT|o78O#a0~)4+EV%A3*V!kUFR<}>96X^VVS+TU0PV)EwR|Fsg$Imjj?Z^AG?I8M?~E?13X+j{TbxS!+V>Os1eI6n1=$ni@T>n_<r^u_gdx663#sG14D0ZFG4{ZWxrLzK+-x9`^p)kB2i`HQs3e0N%(G*Vs5jPUaktfP8v;WDW{p}XEf3^`95{JALHg@&@wq3o9in5=d&H$2#4h`AF&^Rzgzgf)vb=8rt>#m$+%ZqADh2(;6E3)Vm{mUVYj6Hb*q$gWSj0*U|_0j<(SotclB60}ne#_L`eyT}f~Mr<6Y*1Vb_tqQ~Z&aoLszkMxm%elxD02Q}jua`)){(^&&ddqxlJ@z>_luCqfaQgEJ*E%1o*4y-(Z#uixp!LQRvdG%JMG6WyjQfY|aXjhAHGH<NYR$%7;CFu!pWbHQ0Q^yo_}cp%@>4?XYU2wvHBA;LVkmfA1f@qiUkSH|rRX@7GSTGt@ZK|oUZ7FgoKa-=J_XSCK+4dj?Lv^!wMNS<fQH7S+VyXE4%G<@$Fmz5Q~6ko%j4RkAhcQQWdXO7*C8K(9<(gZ#74Ov7@`*E+21HIqTZGE;=x4-xJxj`4H<0K5<3$@AX7FfM?8HW7d7Bbog2~Y!7it7Kw-Mjc0?=4=v*G@L!O&=Sgy!<{JgKe=vQ6XkPCt3G%x5^m`O+kCY1Z!fSp9k_8Nn@@!c#6#``u$R7GI(+>5>b)N+?yq$boieZzw^W^@M{pLp+9+b(I@43C!cik<06AHpvORNySHh3`eu<&8LvS)Xdi{i=N!GTSAqy7F#o3TeS1479iXc_bdW^3t*I1W;>ArVavCmX0kbVC!Wyo)7C1Aaq>{f%+@S!+=;<(-a}+{X`sR{`hsrWqWyq=7Z#5P=*MUiTXS)b=eWw^&UkFH?iqA=nl#jn=(3=W9*9ydE@Lbs7J_%g?qxPy=aYkbj=-iyAtuHK})f>K9CYA75B0rr`vD9rEu8ysroebm9$|8xpQBMiuOpW@Tj?lueC#VA&wszT)zbV`n=_;_@WO!YY6zSb_>)ORK)Trzmm>>T?on~mQ$P18jh>@0&_$GkTh9Z){l6CEvf=w#=uE!(+Jn(@f*ir4<ANdm=Bn*&WNnF#q0~BXx_v2E1gI7`9CcT-!iP^33sw=R~pD*SQJ{=6O=M;1JS>43FVkBg1(tbLaQ~euYYO6uN!sr%~Ekf-dwIU7JW9E^!SBGu~_N@3YviT#kAN5E?h;lJh71LSB<wXj4~yVm=SNWEiftL5{tJe1bFES;$Q4rN1Y3^lj0D314b6Ni=cKbL!uQ@LjLGt-Fd4>*?WFapvEUf7|ap0uR_W!j8J=Nb8YAsW+@sep?{r0VESuaib+x@s^b&|*LVznOm;VWh~s6z6}c}9DvzIRR0AH)aj&k%GhagDcNd+*O)9|YydtZL1ZtalhAIr;{fr0g*D=3S(u_l%9i_hne>=EJyz_9V`SzTRU%?770k<(vywI))j|5}zi90OU?KvY!i|B@Zi*A4Vo6{rdP=V<&krr_c0SDAQjt?8SWuamv9v{`m87Uk4+zvjTc$T|^OwO+DQgeX2j^?-=(RUpmYR44iHy3Uq7bw^6kky&%qnP;Q<HMFEAAm*vGDJ@m-bsX$)IJ(5R@e*TH*p;R1zXNLwc7#)UnF^sN}A0V-(~^xF+N4aG#mTJlfd^R^MGy#0MO3-_bDvFvMGU!CM+exn+{2C2`m{gqR>5$?=6p~_gh(gqh_IN9t8j!Tb?qD3pIC-)YWk`*W-KB7d!4OvY|zJI_)MnfBn-StvH_ay03mg@zBsAHgK({5c~*Wx))gowa_Q%LB~0UyDeX6A?`0FsHNj#rp8;1LXd7cU#F#gUnKS&5g%kcAcFN`&man*+QBAA#j-yq(-{<dCw`Ojy1>K5ohP?0MEj-xdofSrqKOQsJ!H3E0{PukgmevStUn${u=mk=03;#n13d`$AtWGV2;fzD>pWf}g>g<BOk)zvsUtN)#MJ$i4E6X$DPj|>SWZ0Lx3M$?uji0=U>w`4YV>_L69p!c<93A0bX>0~Zps{D8O<~=-cuJ|#KK|o=#J*r<M9NKH%J>$IQiz4mp}cCFjw}|MdjtjRZ<m?cAKXu`1UtkHi(DguN)&L#s#0#iKSrV{6x=oXH8sZ68XyXNJRS*W>>rj<9S@=S7B`ki{Nc;>EHLi`N{)=px`2_?K=%{i(N;J(yWaO$n_Edv$hjK!Y)#-?vG))SaAJNu$H;FYImnaqD3Fi>SAarT9dDAeCb`=GVK-G%ZZAxX-af;z#<82zdD*0yv17w%%y`|R-!CBztsWfAnOrp9uW+^&;SMtt6I3xrcSNQ3<wvp#J@%r`THK2R5-Gs_Sh@#-)w=Mp6)el)zMB(pG5gJE!J5fBw8g-mw-l$`>RLt%n~p5`*m?(PS2NT^SA=Xe!DN$qC1Hb1#&&-XG05MAP&-Y%wOrz92~xQZ^$Y9`XzacI0xvYxEf;w_)9R|pos0!1I}KrX*#aNc+A!0XUu1A+hP<*0n0?H<HB4RTn%DXSrWm|xxqDw%((dZ4$hw{xXko+WsldVqRd>a0$4>Ol&=Tuu(vj6x9`m9V_l5j33tQCdGPYiTPs>Fy&XqmnQn{Y7R=*e8-M)a$9yfT<w~mW8#_mPUdo}Q9RF^nIw4q#OBvIEA1EfL`|sM3_ibW@RgBAJ_Xy9m1V$YV%2e@N>KC|JW5Qi%9Tw-^yARa_Y1}0Ydc~SOv;;vX=P9Y<sp=`cIRW*@`p855P2!tg6K{qS9~?UyG|b)b(zl3nvl&p-&p#j<h`<9lLTaDB0+v9dF$eswqnd~z`Dj24L&AdNs^6cx;D-E3C@BznMUgrfLaO)B#$!6$fy{Js_mBm?EV~;kG`u>nwrrW(#O2c2@(b1@7HH*|-UW_SyQ$#DL9ednMh{P_dUZ4$M?AI1wpjO|8<6mFFz5CM<she%p?|yf2S2+Lw7A{XVnWlO6!<Mg-vSwwM^ASBL7O98TwIC;Z+oh{xxfXi#*VzblriU}1P58VDBSO5r{R#@FC4$vmK2d|T0s^Gx`YEj>DC5~>tlQ)#z`HSCSQ(=iZcpScQ}X6ev9q1${nBd9^T=gD80b%<;pQaLOh?YLHY*p2wE9b^1Mi&IP_&TuEWJKvguWWNXPfu79BuifY<ttw^|*v5N@O4ZsGD!jHKzY30c7;=wH~%LJAW<j<~rKv|_P2sCf?^P9EoETC=#X1Ts==_f}{u_)6YAFX*}&XkrD^yw@2te%oMNawXaSgk|8@Cr9BddORYna++Iw!i_qb1^v@3{Wy+V@v|gN{9Np5o=ro^*v;8or*w%Dew~^p!T~eP$(wdL&IPt_0r@r5Y5mrQR7oTvx+w(4CH~rRy{eM-(j6R+2Q8WLQ)`bh0jhQ$I0{4K(n1PObINur7O0uhuA3OYOb>R3GL2MGl8v5LD}YZNL^Z^AEMzY&){#{xWdFo`y%s$zAvxxS^<vA8TV*l}B)|$G&lwQmyn^Hh8`6wUG;;m-Tj3JnD0U<A#nN0#cX+2f5qxYs#5q_KO~^ICEwlGSm?d+djqapq*Xmr1WS4=cU~J@`YA-7`jS`}SH>E!_&&1Miahi{+aSm7D#v7$4LDV=ZNC$pqP`Aik;P$%$?B9e!yIp;cus)2w`a)QQU<<M+T;p3*qi^w{y#=l(Ry_eI3vy^eKzskM=TaEZKvr<03gwQPZG}hc)(AO334*7lpUNOCr^PTaOnNMZBPq4C$a-KuS&Z&C(Z3iwj=^Jb=!%{}<x=pPAuaS=Ld7iD{j_yoF`LS(CPF{mOMtA)e%wLu;|7g<Xkxxdg1tcS<Bb`u#EIn#KiNJ&@GNxW=d<VTiwy&-;|2@^V%xuBA#>2uw<ve|@c`pgx18iI?8$A#9XDA|5J83*t<ND}$#k)3{5A(!eVOLaH%d(Yn=bVJJZgiwZ{O!MZnN`CA@TIqzO6+f?_&>9SD;SDVf@Pe84ts#=o_P$HP`cT+-sCHRY6qBw4-ydhZ-he;Nwm>r&ed;S<8Wl_G~Nt$fGr`4iMV|9>&$)H;QR0NVw#DE&(lN_f4coBRc=!X}mT`VWc}oh4Qk3R#MD8zI49qD<R|O9VgMXgeQ8u4*6P1A*UEp@Rkc-x}TF)DpyLO-ek_ch#Cp~n7o))t}GwL$di|$3e>ZB6-M93rK(p>`MfZCMB4ng0D;yt``xB|g)?Oke#uk25n>8Qxe<*87yjqNb6O)b3uL2ca;9+k6bmJg9+`AJr`Nr_tN!;hK%6~&Y)zVpfw^VUtIQGHQgZOgkJu{LK6mDmpk{vfbR{|g4v4UppFOUD@%tY6*`-*rFk_A5TlCNZ6u+rjN3kljw*O6e*g|)?9k_kWk^(<Iv#O9aeP_pZ0kzYYG}P+w_19-$kS%fr7(6!H;yQ2s?@{(_q1mz)S}>vvwcRX^<L@^85FT-lY&Lv6BGD;AozB>Noj-a+4h2s_NXLDSLrCL14o(hV{9Jx|pW}>QA)fw<jc_h|03qa};wqlQyeRG=Av@W?w|RKCy-oaRN8rR3ZAr922zbzDX*%RTq_0}#gjw{szV8y5Awl&bru{iAeAhI}u#1|bo|KF85zw{=mvndD)y0vRSSe-22pRvAZdteO@Gu=!)-5{UhZkB(0D|fUaDXQ@?S0E5j!biPc%-PQOI>uo_l~)=vrs}P#+_qRXGVKtl|~-4vyCQ_4ro4sym?f^Mj)4kF<S!LJhaoNB=r-PYMZA_k|au~*aJOGymn~;t@m5ZicdP3x2rlJLtO93I<{3Sg3TTw+Q;QM%_}PGd3w_XDy=ks)zJcpUg2NnZ&T25Q{X0YJyt3A3R7&=N^Y>U<4-qhPka+?2Uv25vc58GQV++#_*^_LksaRN&UrvutFa!Alvj~{Q_WZ&Jp}!NRA9-~mAUNmU*6Yi(?c?_f+vnkG8pCz>YqHJOAR#sVE}{{@~HEIH-%V<R$-64w?`6&d=Vu9zm6fxe8_%W)H^!S4B>RqG|6mBjsnyq@2pSAEIl>V<90-x&ZTwD*Tm~kPWun`kBeDWret46XNCEE$zgKbBaDT3U<wn+;t!;w%R*Eam;nDUb|6ufS(1<E+?pV%6aMgfmj#|J?Lj9-*@v%6<#&VYw~{dA0>*3MAx}s2t5?uXx+1kNA<a9Q#A7cycr?PzvU1k1ZlX?T#Sn0=SdXjqi2ySzZ&PUR-z_FGkFI-jLQ=-&)fQ|E?Seg;4}KnBDvn?e(%$$t?)jKE;`^@=P>eJpU+#>+CC}&=$H%FvW;P}+$0H@zKcW#46m{k_pNcmWbFkcQjCZ^qS*AR|>~ch^PW^cJ#^<*ChIVV=(iiaxitvqlP+@;=Q>J3KFCPz*$L)B1&nL|Xv7UW)-9K`wxF@sWEAh{G)fcC(-LL!_!49>o)+Y0{)_rmV{1iDv+M;bbc7jQ{)KjWpnGDgA*cnsM$`_A1>~Zqda&0z)$oQ!+epLf<QDOo`?3%usof<Kj9w(}{8xn$Rb3EmTB%`3FTu&K+0WN}5v_GXZSsNfaj>NsDc^%XxW9<Q9Zrhyf!;*n7W9KN`YhO_^&zpQnf{mY+&Ke8)wVrMgi*ke@8nb_%gZV&b8^@64y3c-EhZa~UR5Jpw`5uh>W&C1p0K_^p<O>K<V%8cKFM8^yuEq~-;f^1CE^1}NN>2!}cv(k_FFTaCf=y2mLLR=VpuVp<l=sF#>U0Xvq94VYXwjkkD%mW3`w>xztzCEdyg_*rT5H&dKwQ954?WN0GyTz?+UngjE2Ag|j%NWQjwJeeMx8QOU&%$h7K(N#D<GZ;FBx7W)65%G0TLw)lkS(^mfgei@gtBpRkg<<7G(NU2AbIgL!oli>CG@2t!AZiKwFK&_yyx;x>lj$_l}<?e=t2wLxKEQq)VFr`I~0rh~SWDIrl#p)@1H2fjE)JQ@%5+u^sI#k|Nsp@7EtA3E12ehv~}Zy`79v{K%5pH7_|$D`FHbE|BnQpXaJ59G^~QmDB{xX=Dh12b6u1QGTw+hHr0T4ofsvV<qq-6k5#<@2W!8B(xY?!Z{o6>6i5rB{Z<TuV#A>x@=^&_y@+LSQkagm7~Gma}aCIpT$bTU>c4YJ|5hiFtk};ks&k(ySRquMg^A|HrxnSQL>=Idz8n0dc?GDCGLuB6oP2sYh_eLkxzIR0yk^Cm}XVqZG1mJ2s&C1=?bga`F0S7CzWkgHZk%v#^uEgjf5fvXZ(YAbCU!S_#+wb2&B^%)8rwzpXciZ7=`7yagmteQIGtQP{magk8bbN@=Rs!vsVN&u%4?~`VFo<zAjJ9DJv`Iv|8&6-vf^53i-JVuux3M$Qp$Yk&GK7Q*32H17}u<AN#{x0+z?@a~v3jo6*K)&=}1MCTosI^XV<AgbJaLy>h|kr+A!Sf&({x>XpCFvDIy*#0Qpn*b6c#tc672HGSb5EpiPtd7-M4Km45zS@B9R!uoF4)4$mwkD|cTPY#Os_<ga1-eZsDFg_P+B!+u=3{2qL>^!`Jsb0nxD1u`ym%S}fG+jAa3mN2Y%*?Zp#d~<^ap{FR%Joswl#vg$e2jB%yjGZ>KU3}5YD#Dsdpn<x;W%TBj%>|Ekp9$K1isIXN5p~E^iy#Yu5D|LSmiGi-v@tTgxnK+E`YIh3yPj_&IpoRSYTr1l_Kx0m*vdxTc;r*XTiXh;yZq`C|^fO>hr6S#uCA|`Aw4I*JX`1Vu(Y1RdwG?cca$E2XFKp=G`x){`eOWO^@Ra^K5JP(oorn=dI}uBJ}tb&o+Lyo8F5TYm4Y{Gd0@rdA>b@@c1Mu;L5Q`R-ur!WmZ**W1gM`{4z#Lrf#1@>=!yV#{eh8_oyDP&vkUo`$gb4K5n-s(C_PO=iv;dt0cWw1oVNt06ZD;st=nT>W@D#k(JF1g)d2<iIi9?KUAI<ed;$MtYK@PE6ZIkLD(*5tfiJ*;~2lR*wc2wa<J$3$O|K;@vkYoPptNHa{Jk$@PmYj4t}0PdlxuZz%yu6mrvfOCChdl51SM6h-qc)@YxW~2<b>NUdlUAHtNSlv`iI9Ao{vsv5cZEqNfX!`<orkdLe|;anl1*E_4X{ZQGN=M3O>{Spi(H`=th%C2L(8I`MO{XEtD+>7^=*?OO{K`*^ilp5z=}bu!B9X#@%WG-q=69Ls&SVY2A@ngzLd<WKcIRNf!5{{ku%W7h*^V;%*0Y2^@^mMT{nt|2!yBiQo!{b8ZrNQBrCdc24fnDH;)Taprz+ry1z#c^Eu2|B++fZ_N(fIc5r@c7C-p{G?f((T-;u^B=rtuQ=lTa89-!*&5-M@;G#ZcYD^QALbvcs$$rTeCumPg}^}4zA8`jS4psT;=Uy-847rHAmSV=07&Ag-G}boY9<(+hn|vIku^D^a!I>F+>SE_dN5Vl`w5WJ&!tM`{tx@R2_gy#IT|z7VDX2Jx|2poA3XAP{_1Ykd~78?$5~IFI*bVM2-8J=IHv0pxMY02=q`no{<7F#Zzp{;)9w8y<2DPVa6yh4*d(NEf1!Mo*&12+n<M^>}0b|A&%wv>d(ch@ExE;x9AjaJ7U>95kMHDjpLl}L@Z5f5dH1v%1heeENEBmrF?|D)GKz@;}<2{Vj=xGy?i|P4`I!C3dg$w^l$&$roIBULg6Rbt;tnB{<9<f_~3mMg23@aZUzTEua`|nxO_!ZN8;8r{BoRmow)#iW$|ws6~d@JDBRh%mL`+0S=yuU>ryFQEtRDrs4FRct9ya~(=Lgt!vU<|wfN{;ST=e`8{Z?e{@u@v4YQlhA0ZcNU*$l%g`jt?5_*-(;5Y@ZTpFuA9FFxxvxp!X^4{~}_160am>|Hap@n>5&XbAYW*;yL(|+uE>2b(=*rux^`V00u+9lmu0Kx0{w9eaMTB#a2)+E>V7x-!4A{14RLmm3bC?21u6f^f(UtJUMbq)*tT1zuKW-L&O+zC{XcnKE|&lU-(WTSao(6|MAoP5@jb<Sm#7avO7g0<bQ@Ul>`-n0o>Aa?`Z;}d0@oPU%Li42di%`E_qSnk*3CqPNCCkvRE;oAtB%S*&}k8ozc+-nfVqmDvE*D{WR_bAdFv#Bb+hcoI}1!X+5NSj3of_21I<$01V!AtP?Rb2~_GA-6&oNVye=W9TvB^jj#d!r4w`qMq={Su65`Ad7o-Li@W(a><~oR37K(Sr%&Io{hm-<9R5Bq>jY{`o5PNK#y}j)TgJ_e|Q`O-}s93@>kUD+2E2<)rW;ETlsg$VN}&4`Yh%ze!WsiJsh1j{nE=IQn}ipiN;ZxT~&UQNM;T|BKkV_!31o%Ff*{c1k|uUzC_Bu2|>yLEsj;JOPbxBj>`c^|Ij0irGsqQz;%|OGP6=8%$T(^rIt<9tI``L+N;CEgOXcDjczen?eEk6$_OV*_O8{Y+3TaB5vN`W<T$&L1~Us>=g(?-=}NyT}TS`11eq1uj(&&C&F|3_|MYuNgE`ZkQ@;%rgBb`h++_mDmo4b&-QEU=F0KC`J8G%`X52{O@f1w;HIHkjJjHgVa^camSy<|g+eJIsjNOqt6!}4@*k`HKUVvHtoHv{?f<db|39$WnW@y&qa}cYc|)~FM3?OY4)Umue~W6rFt4B%^k4AbDG+<VY=652ob5SsQhBYU>MIR5H>ihq&tC+mwJ?PS;wR0+k}dviFeNHSAjrJ+7&W7iL%V|NlBMM>IsluAb`ss?biCE0S3XmurWh@&-sc-S0Ydxk$Bd<Jy$~glajDaVvfQ7v5s{Txv4%OiuW8qg7>#7cKrG?yRpXaP$2^6jo(k|gi!Q4VWA$~^AR%5<iop98oTo@$E}ssAi0zakA1wH3ULhShl?CsUcHl+Ih29y>Y2)b5H9u+u$@bZXOCHR=a%g3tf@V4`!kiX00(q{MFZS=L*T0()O&-PkE?8!C0=5%}y-*3F?VZR{8spJ;&L5d_Q%uq~pFtx!D1R?I(r8wZ!uJTN^MAcliuo=K=1wc<ZN^}`rW1xq5XqyGnu}la_%{^Y#Hizx{^eWGBJmV3St%{=^C!_v!n4?o=j`hPH>I<AJbjGKwoVl)gNomt;D^5d{l7n-zR?&GjY>2xf^VnJ0xS4Yrjo~H?)AM0xgLKah&#L>m(+)`U{s&uU#T5SHVo5#$ub18P|k7Q_m$PchGaJ&r|?Ms@acQYtl(lk<KaRgIKOcchCk5!10$j?u&o;uJNXZep`UhvA>ku3i{<%9=*EkqFuiMGV$5)iUnT?nUuj&D&gr;YF!DcorCiNkK>R5r)7&po<;vqF+Q%FVirj+;p#kF-4a-YE=4!7_aUC!-T**1IQ0qBv2C<y%TW$WnJonS4rlikkWfOex*E^HZ=qn#cVC?6I_j6P(4)N^q)Ec)eQ`u{LOM#nP4w5cky8+fXnnydk#ctsJxC$<0c5y+ca<GRCA7)o8m|7%3-<CGr;=W^-<*?qpXh28I75&af%pTucc6oOUHty;cR^vGtf&O5#w=sNQkoxj?-(~*FQ=JGfUW4oL=S04n8yRLKWP}w%$^JXMpZ!8J-Eu8=q6xa!9uH4i(8iA2Os#A+e1cH@Y=M8d0)u7%nR;Bds{R}z3Al$?D;z#RI@5_^B@*f^lbc|JS?A7*jLjME*pXf$k@0IVx`^2G1wPSCWJNTHX1d1$l06Q?Ev#Ol4A~b<J$QNkK=Y7e4JY}=m5jPa#+Ub4$K|=ZgS%du+;~MDEicZ>mB7;@2qA?~;(a(}h~!Hst}ck+#fewnH_Q>Y7Z&EgYwoWj?*z^w0RlUf*?G75)gxkq9hPKc{i?pk`2(hXh#bo088vBrmm;jr7;O=VF0l|;fHgHwwX>ZY5&pIpn}k?xC&rc(`}mA}chm<VHeIuIvaeC~r8XO8#-^_do9<!?=Q%x=P|j~p-l#mwu^3K0_SRSI1Xze4eu1kqA0&1j|6Z@y3gPLs<xG)9y5wa4{!AQ&Gigm|K+20#`MWc5vqNT61B^S*@0^LWY&IGO+1tvqHl7z=nLU11MaKdth;1kkJS4WCfTov|j2@Gh=>m=R@1Bax=YEe}u~0*x9^mc+Vydu~+BoI+W6{UxXt=bI2GQ*$PjX1*&_Q*~h7V9gvDQsnysC_x^KG8Z4bjwiduOc4h`$)Wk6_)6hN-ugq-s2*Kx#Xqqk8hAT-><>{IVi2bDLA^a#n@{aF6S~FS0y#P3!o3&Imz2R+n^t*&F1Vk51PDX*`zqN0K1IeAqn-?04<|ID4o|ZIlUi`r9*kxpiqh_t0nAAil~>W;D6cwS-FJ;e-hmUnpitq|dpIBwecmB~x1X0U{rOYQKCs3BQbuA)vBUa423F9tAjGMJ44wYr8uD>1{#E_%6~S(i#v#u&f^f{rXy4k6R&ygtSJc=;v)57)o*81=?<|eSqsvp`Z*+UcbZ-<|8H$<IquVJf&m~I7<xRORKBt&m7!$0^?Eni_g7?$9<A}dbz~-#YUgFAmyo>g^GYf^$+#l1Kk;Q@)?xXd_^+c(48QDDWaYTx!a2)6n@~K6oJTwwzk~Ux0_c@KKeHMo-WcpeuHEY;dkZrf+~<ZHbhpHpZjCUU4%H>P<l&RpDT-FMnSh%V=Fyn!PPU|lO`7B=aj@QE(0o)29@?`lzFB>`t~y<Zc}(Nib4R{Ws;2te-FOGCdW7!3!KLf&sC&AXBIuo^72wB1_T~waD$WIK5PceFsJN7LxVG=MHotg4<V#GuZwB=B8m%>0UeK3RIk2b@M)n5>@?|oHY#$$$OUA&2Z(ik1cJad+Dk~AmEonc;vW~{B3p6o<q>M;q_FZDPpK*2YMcC6F0#SMU1=c>DKF77)3&s0QFx`M<FQ?=R~#U5Ol^H%obA;f@6?FeQcu^rvfp=cP7qjoy52Sc*(YKO*F+}IeXJKxZcnt$z(md79D!4bi3w41{En|x-5G&8+Ywpc<xXu1Sqb_>2SGZ%YT1JZ!!p%dcpeYuy_-!xDxxR6x|5%U{(C?Do)E9)3mp%tU=Zd+$@P=jgtrlqLMWBzJi9q;X@|;~?mVrO+x$+hSdy=@!pBCa8Rq#GHtpYu8sA8DgzvFxMwL5+ddD3q7W)vl6aK8*s74$pK(h;{({#_@OoA4!ax(1|%+xI?#9-VWc*ObIj^jgZ*Oak%$RaiB-NWf-@9`OrAD)KoGDI;|`sn$<B%3}N?qJgqm3GRGnI3O(cLs8Y%jk7bRG=w=DK);Ydanb=aaU-}m@|~muZAt=AYgraP}7b_TQW`q^J}+ec-$AoaR^SsFbdkWpl1f;R&7gypW9psLO(k$=mO-aK@@ZPqv{Iz(Ovju%O5eLqi=G9G*F(^_IsRx4E*T#Ob@H6;R~(1ZP#;(=F;&7-eh3uL|7-q3$t-Oe%b_#PW_Pa=#|GY$n<;!7yqQA>(@WEg$cto%CejKc~^TEj3z`=LZe<5M97?DjOZX54|<u#e|m+~be*!NyzCI;;E5iLZeOhIUDUYgHCO`h!^XulAK60M1ka>1&(CYjQDAuNnDP$y>{k<?Lf~mc0|>Z3n~?F)sdZW$-L1^6=8BvBWx>FNc?}h!?52JipRN_fJzx(Jl1nr~P4X%;<IyBj&K`JJ#H8m;z8F^$Gui>DD5WN?@<5s+A)SB%rImj_uBpVgw0@_!q`nfKvg?ZS9Dm^6zp%Ih@3v4_5%3(3aZRE^%aFf@d=A}(H>>{i(1iC-)!VN+DwL;T{yXEc*IY5dKd4LuV7qy%nQR)*S(vziKF8l%3<6SQ5Z<0neKx?qk$Ch1iyT8k1Xdr0n{yt*H*R{uUV@vmol{QAc))!aN5;l*Ea$LlC?HJd>XoJNVM0|n9!5Ug;boE6Gk&`L07l$>a51Z@KVr1T(r)%p&(DAXkRG9#*BETxe{8-A-+huMv533{f$qW4LN{rDt3IO%#An~(efpz3+`_;fiHD+W&ezv?i&LuSEm_Jr8MJoK#~$%q;j09S2%kluP1`N<r#a+|+i`^UxFezqxA;8Ga5b{|c*=4CSBdjEMWs?rUtUVFn24BRF7O3OX;(n&aXk7y=iQ|qPWX)V#y<8%x8(~;6yzdBuJZ8LL&n?A*ETv7L;5coiyh(-=v5xg{ZSz9`O=iP++#qsc*yjLdJwws(!X@7f(khGi}UE=MZNsVT$?501p$+%Q_*x>fZOnvoq1)oM(j|^g9$D+DoF&n#J3hG$A5ZBzu91zsvuN}a1-|B;>LSK4A|<%;$i%*MgX(B6q15P6E6$?CVJKwEaXuMA3;%nHq2Wri!Hi?!#rPq?$qV6o{!dI?o5&{A1Yy1l5r+|H4*;pd!#;kIiF3l7sf)@iK$VYU!^rl=?FAE0rlc#lo%x6DA=BRz2^+@A4>s<s2pYVHFH(srpOc>pHQox*~?o1q%Ij|D=E)`2HO#H0Fm9J*quiJVKpic*)B@3sxoiB0^l^p0Hpk&9Sd2nK}Zo6ya=pHS-x*JF$iw&_km40eAiYsVc~m$i*avwx>G=|>I2whp=Lf0A6n;12rSp#$o3dd2b0A0=m9N5HIDygIemsN2Tp$co)Vu;9p^6aIDD}EJ)R4k>?i^vzCD5zkA2w(-N+D>O_lvp9p`Mje1+paRR2T<0pZ2N3@vJ?#q`taZSHX-IXFm@GgP?<1=b-bE)52aLd>%sPhOELBwRs7n)bO7lu4Uj)(|k|bHOOV6vAqUCMAOSR<n|~K%)291l2_>NM~b|36%m+y7K>ZAjBXn5jqEgW_wx`6rsVwGz%Pc?+d&d=seuS%>4hs@a&1>2S~L!RL=gDy2hL~dPaLZU**l#X(CrfcZu>4kdhZdrK2X~S6pU);Ev(vfDpI{Kj~FpQVFStDLUy~@)txsvEhxvqShezKO5;xW}OJ8l`Yfpqt_@!VPem4EE6Elx4DAB`#xSnx6U!Mm|jLuRBDz3vW#u<H3PsL)ZQuLGNyTLGH(x44w{?oyp&8`xP~pKi<w99SsvQ;OQ^Cdj6uYd<5?pcVtfIeA@*1?6eCm0A%cI>{@_yfAVoWdz3Y(sPUoDi98r`Q1cAMMvvW4T1a%qx$Tov2#V_Zwz2dL4o$h>&eVma>jy$;a`BIOQe=~-IZ-W~7-mRP!@Vj(p-k13~XAQ4ENP(5Fua_#)6KbUWo{>TLxR;ZDo13?UvHY6U+U3c&dj0h?7838PWOxr*b#0%6HAn<^`(+1jPt(&8S!sL+c5le{?J^akyHqb+3CH+n1Q4p&ILfxjJUSQOn&MCrG>1nn&*0L3*0Z2ru<Lpa{W4!hz!O=d2G}~naNa=?4lKWV7}2Swz6Rm=f4@H7_NGaUXN231%X8d3jEAqdjR0khYJs<JeE9d{QUBe{3pgfW0v3u)(+msU@%Xi=8>U4}Y4}f6*w<J8!=D*mXv%}pu02vP?1iK~o(%c3khUv^B6?IRj8xD00Eon9d}S6XZ9MH?4lkXJOFC#{pVSBjCfF&<$Q>Vkl+8z^I|AGD$@QmM)pU)#RSDn?S%7LKKo~^m6}Psa<c%^+KpPucIu^$~o!E6c0%9)D#_71_`5=0%PSoI@L$gBo^aK93hI!rlUml@AilZ7t_2wLTc`}8$kch;@1uyv)R%N#j`$tcsGW&T}(GcWFEwg5Pi>rz~KH%2)niwHfsDFvM;Q&|Tf@}Em_q%XgRVI^f8=qi%PPyI&vrPJiZXw&5-P3ytLe0*MIO?sJv}=4b=H!vC=A*gOA_Bb!DnH&SAnP(mIF1)UC+M2vL!0ZZsRA|!0teN3!8G^-d-(i)l&wCW#3Sg$V!lpu^ac3<Z=?hXj*)TkjOj&lMBAigrfNs60j0Q@=zpKg;@h$wJ;EG+Pv%QO9`5mth{d?<kW!1Q0b<<4IiPlTd2cYG93qDB(}ggqYEzd(ksf7!+X=Iwu8s9u`BHAB$ckqoHb>vz@SetpisjbFK_7;`@d&*V?XmPg3%f+2<1yT}H;gPi!}FDYagU+>2_j(1d`u}Wu@KNZY1_w-`#RgQ`6L^5y}YY$nB&d0eHb(cXb86=lu9~#MqXWoqWm#VOfb1XkU5m#OTr%)HNw~^oYJ1B5wJPz5)tY$zL54;y<+cA*2q2FsI*8Qe8n7O)+3&sEg$n>Pb80B8Wtz}e*QgCEbwT+T1>}rIp4}Em<uz467~$@z#pSL;FPTq541hmp8Uw59&+pwYSO}|{%fKbLu*4+nKPQG@nm9~{b<id`qJx+GqO4G<~i3@9qA-V;3HF)r$H<Hiy+E!W#GzGJt8~I<S~}Pcaq(~pIbDSky*UZ8L&IB2!v>8TLc7-*K5}mSo%$9qZbxD=4Adwy9LjSc{bkdowP!4G`hTxd{PSof*esW*BtRj{Y(oFi^Hgoq8EU2o8P`yFmGqqs9RnH_$E}$3?0&rw*7$-rR)U9*b9*XF>gb!;*@ZKoO1sHitHiLRj9b;>QnV<)EmU08f?rLz=O_{d^(0!A$om#iUkLt&_vS1DE`W&8AF^TSIkyh0DJF%+LL<Og42s#s4y;K(RdqTo@{93+kOZgPz_Cf1<UruBhBhTvO6k3r{%(xky%G}zKGGzP6>|V$5yz3ta*g~+LfSNphI*NL|6NyC$SueG+!;_)RWRswK2$IYBKK8{bk|j;3p`H^8Q1At;L9VoZ7<mF@LEJa=(zoV?7@WPgFR=j0M_xE`tVMJu<Tdx&hLEuJ;zXsk#I75c2;1y}30#!T4R2nDCL)M0t7_5x@x|uqB^9p&!KL^$Fy2Ymc#Y_Mf%*-W-f`p;xmA8Pznf(RtK)6jl^UW+y$4@-OWW;MYcCMT7udc<(^?-48TfYqn44;p@ncI8r47Z8rfz%zy<HACW6XYEj=EQkU+rhCEE{HPl*UpsJvJyyMWbu*@I9eDyMj<(LGV(-Owzs&!>6?9n+y8fFW$nz@Y^diz{26QHX^>Ak#4^V|I}-V{K}JTU({{670--l)&;?ccD&N?_7i6jcJ{3L3!X3jdu+`|+4tk7t8%C`aP_B(Cf=tM&bJ(m2=%^2RaPendBjMp#BMQO?J+M`t?<9x8gGnYkX{eN&;TSOgZ1Q?sZ|C@6{5`Ms(2rZ_Cl8$0gtg?wjfEs%y@gXcvQ+PuJx2gugbknZ?`<3if%KY~m7iP0H<o@q*F00{EOd@!?TA%cuBzWoKs)-5f41G@GaT1Ns`ig_T(b^RDxA26F$(IU(`EzZCq0jY=X%8|L6%8XCBYB$FvV7OvC`oYy<%L2GEbF7;nkg1#Jk@+L;wbclQDyNcfrS`k4tsA2Y=9{XnZhZyIDgld<DYn&@%tTW1C@aTPF`BBQ-Es#2G!EJ?xF!tq3-{%#kK8$|m-K)<HCH%=zsdG^vFb{;HfnWhX@;o2P~FHcWb1=ggL=AJsZiA)Sb*_mJ~cNcbb)YJcAs+$Ery+>O?wQ%Ta`B>jo){a=Kk>z_3A6%I^s(MCY~q@nRgG(Z6<6m)RE|2yC|0Ff(C9~u!14*jI(%^B;yF-hoRZnj`QEjUR7{fB?v>_)Z<&a*KwE|hr!X0A28u~eoyxrf~FL-)=$3nSNLU*csbRvVs=(+Ib{M@ZY6*8FG(mr8Q@+qFv=Ir^Cz2ryuRbb5%S6VJy)mRFKAS<7+>tp*>=o2<W55Cs5^R$aG=|CS9cl1MuLOy=@6;4PER;XO1HK+MhDm;_A-lKHTp3&Ew2!vu;j=QBA-0#-E(pwg+vXEqb{hf%S5SIZJE;bx**u8r3GG&Yu+=}`@f#XXcDA%1E+TxnBSbnkn9s7lmA0&&+CLvrejvUpJnAz?z@yQfr6F~x|dKpU=tVZYv^gpBc@rG%Kw1^t0A7gW4A}IXkIULUt=dKuXk*}3Pyo#2R-a_LOmKl!!c~Omijc$)=H*(h|ydD(&pmmyYh7pDYFDglf!&2GJP->C3{5Z)G9wznn;yzpqrlVO2Wf4UapAqB@PMif#oBteAK{s5-~6iIKt$}rs4!@3k5grk9ex$$XfL#(XL+*&vz#!1(1X$_HmJUuTKx9-qdSUEI9;)Z#F!I06+oTRTzm^p0md-ytV5y2q}4A6nw;TW&?bXdzv-`XmfTEvi!CeXr1;dMRDyX!)APhJle~PR4l>xUTEdmKstCt4*2{&omCU%d0MY5qbn=|>?CFynQ5xrX$=COME3Xzl78#DsJm)VU)PjnN1LRrjCy7qS$GRAZ?l%Wo79v<nC*<|mk}oNw3{eH5Bb9m>XbbtQqYE7qQFHsta5(G84Wy5Stz>Bh}Q^eWL>iDzO^7>OxFWP641Ct=7r>)^XZ_sTT(E@K{>A@9~%-z%mX%1Dy86wUvI~KBzOVEcbSOBdDACC2n3Xi69OxD@$Ek6GCqpREFzg>Dh+_;OXnUTHdTi2m3_nnN^EAVvvXnJ<O>8d0JIcXr7gzZvNO?c9bOC~(~KbgaLY4?`5TJjzC?QJ30W5RgHRFEv8U<qPm0eGk)S+ui-`+QV>0bkdzm*cWQPI1U_EW+IXC@hvVZnzRSKTr_}soXmmzz~;fXG0JyYl(tEX1iIxER5jsfBLa;PoTO#vRgt>e^*C5Lu^6OpX;x|hdK6HNA4Dy4gz0IrZhj?p9W?5b$aZ03gy-7+VC8X(c#2M*<Id9m`fsz?$_wlEJY6cHbh;GTKsVGIB0TnATNy*Nt3o_;oCztQ}AmZUeIfb~}3wY&s!G_(YjTwA4oOsq@v#`U~h!D*h)6+EPI7=ozmD{2N!S$BW2Rn;Y?VYM4M-d#yR;^Vv5<($nXe7+pnZys{N6Rb{V|B`#ZvmDW`#;AI{N0Hh$-HvFv3GMNZr$(_W@BlnWSwQSCpEi%07S+VaXnZxR28fgqHfM{)d!1Ta+2TFx^iMhe%(fIc(6G(PeV;+M=)qpY(<CO<`3%R-Sx>l=z_5yZQ%$W9G=J%+Oh?XjdR=&qIsRhVJid(bl1`!Q(CcX{J~wkHH&;G!j6)YZ{*+=>D#;Ce_zxB)C6blItc~Awn}dC#nFlmR(Y5;h=E{VOsz)do6<=wqmC1fberWoPPkZDno>8Z=25lj7qjY@4P8lG|jDSG*=`9>?-Rhls$k?z<dtAivpxP;nu{lCz$;%7rQ1};ndJt>8bf*-7vjzyGT-s@Tl0Yi(A}}RCk4OS}b`>!mVlt-ZQNDcga-Hmo(%cnxC=N+xWXGhJVZ$_QG!0*W{aBl5NYgmFPb$~C2v(w3N!KEpCTC&bRnx_^8>=1=W5wbQ|8^sVY(aG!bwqt;LHeGkF2vz51CxZZ=!_QW3^Y&KKXk6<xb9d8CZvS%cyy3uzxS>H0fBf#)w^0p#btBR!Zme?YE+E8I!CDb-Y;xBfzC)FHAi+q`AW?h|0Z!Ed(`OZuAVs}c;lqbH3(eLn#N-?+MLl^NL)SgJkBIYSC}!_NoLuhk8m1=I6QNOKVmTcUwikKB)O3tVR%DS8v=+Mv=?nc@3VKscaYhgKt_;F@s&2RHW`OgT~!H0oQwPKyJ06co1sKqBzIiuQCOQuT2G5{NRuZFCSt-pALs?tnhtXhHvU5D-^f%8g`3K=T+t>z_C1WB*m7SaF9?jFh>YKRt_#h?s79T&DbhyI2iNTx{L@8WSE5a8!AJ0qS;-Ng%25%XZBCFDgr;>mHD+fRwx<QmP0^~&%K?-^DOv=RY_aTO$BjIS{B8;yZZcaUVxoLHmEG{yziW^gLZo&TljEht#}AXA%evmO0|oZUzD<F+`Z*V{+q0EHdoTN4#4vs@AP=%H?V8UOrrPap@<W2UO}7{>XX{QL7#+wvrn?}@*pUbf|K6g|J1FCLX9&*wB2TM^GEsBp6rR=W@DmY)HGZ)<!qakuB{BELA|AJ@ec#gCg<j2^j-#5IYtlw#U2u`0Qgdy8522JlcF9bMqm_y=jFJGd;RlRUHm~jD;AxL_9^r=&<?%-7*xTZ4cd_i~@QGq(zIO{QUnJJj?H@19QGP{K0u7$^$e-~m*Oe^3;Xv*`B0IpVQGZbBc{(W!#=G%Hy+@=7O5*A8MGe|sWk!KU>X4?=;GT)49?@}!fzFq(Y+Zp@<EbVzi|IbmK)(lGQPJ8RCqeZd;l6*(vLh05{9<gwDLCfG;!ca(4f#ks7xGB<CS2D&+$t+c4<S1ZKXlRPQWj~|XGls&;>#=z^7={uaG5iO#UU;5@A+T+`@i`2fAR1C;@|(pzyEXmd!=+Kk?&bTN&d-yZ#MGqG^dft{~Q1QNkZdx%E3v5vsg?xx~z9(*NE_Y)u()syYzWMXh*xJV==L91nNNr{7KyI@EzEyqr+>@@i~lmu##EK^FCc3tMKXt82%M{^fdL{ld?`w+!*1YZM7BC(IiImv+a@kH^<6rj|kvKQPLV$Mhm$PLM^7mm8AC^VoEBsR0W(%`@ZM_B4VgWuBK^!C)AF<b5s}to$O5>L(D>;B8M)G+82A~O6oCoIwM#n1q<a1{>~7C1hH9GESjM4yj;nHJ0?p@tNeJzTqSY}80Bh&`Tn<0s|2Fopi|%UX8fQ&)}FGIKSJn!O~A%4ry0<Vmb%;-pJq)h+}>iPF%klPpJHPJo<^m%-$fPR(Bu11S^9?3v;(DC5uI3b(A<^{Z$Ml23njYGt#AIG4EtYmRKY87%6*qTx+r8UmZOvw${SNdOh&Z7IzH^Ts}8rYMNa}i@Tf*RpDFn!+0VI6$Mxf1;JU-eWC=)DwSIU&BZe|>k@<F4d?$@Z^uvv4HJ}IS$EcjgyU}8KmA_?<ht%fL<eL1Yd8KNSJURzzNm`@DE;goH9s!A!rT>Evf*#XQ{5^KzIq+EAf@isy?WULW-eVhTW^RkGg|-#BiO)`<Ubd;OY<$v{mgx*X7U0A+gJaY`e!T{FVOb!CPD;LNXrYHIvt-NLp=jqaeqZAo;Ztl2N{17(`N$o5c^<W4QU?~mmS>;w#~$OPG+E}vJ}?-W9_xMX!OnpfI)QZw{i2bM`{(C>%HzR{5YDX&nj9Tpzh=FmptRtLb@xwC^ygNSvTX}DdOcg6k`QDI&|t|HT_zBO0JlJGpC&PX`v~kGcB{w{>#U>{-<Oika<j&gp#d#^u5rc>@BG~<b~vIV`XP=|(*Jw}3G1wPWRAID%MpS~F!NqPi)NKbO23;QzI^)UBXSBuFg110iFp?0f^o-+-xkYcmV|?%9anrIlNk?H3%`2IUP_<CPrCWPTSNW>M^Na9Eh94hP|UK=yA%50+b-yw=o2YjERINiJZkv1-+ATf^D+oQR;12s+hX?0kZI&kYDPRZ2Ox_SwOH$9vGyb_68Yd>$8Q6cHL~5mMn&>8;QbEiwR>GnVvdkW2P0?{1?^8C#Z)8Gb{rVKbFttztywnF1Eja{+au!kdlr6UEP~}?FhzXd{6KLRN-0p6P-Dywl)^AI4%c%};qO}@u^+P{Mcz?^^K#LmUT_4Xt0sX3g{dD;Foffe`FH$e=TzFT2aPUyr#xii@4O~MA>8!*)j-zYCqoSyeiRWH_-e6t;7?IDDuTxw{X8GZu1SwXfGXZ*o17pfoAX0#kN<BD5rZx-l#4}f1Hs+#BZLuj{E@2Z`Fb+MOxw;Ht`Q#i1;jYiHisj+EZ|O~ut*VynKp~<e{vUNxw3D^gl#UMCu`wLbGt?ylV7y7N`5vrgsA^Moc9uKY+lLEB7gg0$$Q$0$i>#E>+Z)N^jM1XXdEmHXRg>7t1SwrI_spa9bY<P#|2+f(z`E$+hjEHw}<WJb0E)|Iewa*@i|{5@FkEM_d0@PB{<ri2^g}Qq@6d|IhEZ0QofEW(t>S#Q5w>-Ke5|(h0H&+90u?6)o~4X3N;5X-~46-=014^&@T6F>OEzS+(-o=Z7GMAhtu7JFlyg%l=|d}RLUa$SoA>;5Qjx^`!lg)`Gm{{hERl&4S}za|HvtzkXah8S5;m0AZ(BC2<R%vUjjfDY^9B}a}Q7K)Q_tm$@pzx3MD|8QQ;mAV#D7Pq5YB4JATb4Nuhgx^lj5M#ilktq;ye<jPr53mf{Is>HX(t(m>$N)ODSIKE7-~7eadnY~e&M^?vk?(zo{D^VC>EUN}w6lr8k<)c)l;BUf~k<|!S&_ckT`b35AGs%t51k9i+G8V_1fAdq&x1rtX^-CA+_^O&f5VrwGxD72URoMB$92>9>&I6Tf3*Vrc!X4$-Sy}Y7MRP39siT1MGN<mv_K$DX}iWKQ3fe!W>q1*Lmermnjam_IL4%2&1UpWA<SZ>O#y-FZk#)R(4MUcYz_p8Q)HaK}TD}&Yea4u8{<#r^RmEaaUW21e4Jvg36q?AnS>zd+AZh?JTq<C{&5$ofK*2ShX3G|3?m~b*lI*G{)bU_b+ktn4v?L@k=!FA^g)aQm;14nrTMWi_gE<k_12z~it^?ZqY;-^Q!lZ$YiQyBSC&RA`A83*SZ@oud<-YWosGe0-j-l-^|{7Q~<L6pTy47IwtC9iJaYgi(~#$J#p1#~~%FCR~fC*q92!16i)YQ%w$-^d9?_2Ig|d{@lLTZD1r;aoK~Omz{_QFGAZ@@IC)C?@%j5EIfI?YoDoFok|L9Fr{^nvvf}N`@klAJ1STZLPlOXynd)rnj`R6!^{UP2<qt{t#&5P8VHNaQDcIN@SOF5D;g0i#OHR-k+*>r`woruE|S75e<j@W{Jyzfpi%ENFx0A;u;xCDh4_Cb}o{{t^Ys_Y{5z2W~FVI^DOTpQtFL6vg>ts!ckyxJ)c3Z>!=drgOp>km>;5m`^vuFbGGvrm#;;ra=S{X96#*u+`dv+Fkc0Oj>>2b!5ytMfr4Fq&uw~zoQQph>mn~&|Gn#XH`N|h*myI?qnM_{4ZstX+9=ozg#7@2eF3uyAexaND;*j+Xv2BM96v*#3l4IR7V!G}K#zC^+jRxQg8>+c&^eCh1&k*VRBk+rV_K~7_CojoGL8=Hl{A|4{N9$))a3dVD=<z2iUX*K@vE!zEGehIWrFd*zK|E~gt{CYS=9P|E(|vG94drdBOUfH%=aKzFtjT2jY9pF8!8$MhfoSo{{@Y$`RcF$_V*{)J$@I-XuTE_=_{z}M9ZUNlo*;H18L9M;kxFGTg*+`HY(!Ne1ckIKCKG$5xg^k8A8MSri`qf;Lc;l{iLs-(ACBAX&jZuV;mhXRiUu1`5QR$Za4zGSutbBpX2#HytU(J-_j+!a?;-CG0w)0Z(~<9{+2fg!1(=_aiM;>T?9)s)hsyNyhRzsp0rJ}$&}}&*aPy$5Er$0JpI1m0<y(@BPnP6o{q0sOdEG%Qt^cKZ*HgCB68NMP8>q*$3GC)GMa+@jNj6ndP`0?&S5{wxrK`7!f`1Z_n_?K8+;9<Lw&tb2Q!YI(|9H0N=}vwpOEtlJ+hb3J(`b-9{U_ekJ{ezN7LjC-!CQlm3~@nEV%ma!{~m5opgut<Jq1Mx4b|{FwFTm+q?`saNaCTn(;(><xF|Gv>jDF^c6FO%?nmhq}fb88Bi_JVKLtvFDCnVkE<Aq(PobecE1g!uaO;syTMaC*r2cJWGAE%%Sx-2(^nr-eLp7xiWH7Aw_NOEe7A6ffY+6&JC>;~VE8S>g6(e>fuFX&aiiJKh;3y=e+4sbk<1jiWdWVPcOotXjG$<rR}Zcg8lAc!J62hJk@Q&;uRyos93R{>Z%V3{pi>Ewbt=i*ZG#90!|kJ?ycFQHvFNUPLk67NbC@G2nvdK?xKf9P3LEzUy7FAj3>)jsCg-h(X>L(j-9o1<cy<mREzCG(UiLI|J9VT|GHu@+Fm%iUxMI9?<TMZF5c(y6?Wp@|k29_{F`1(yJ^5FEEpoo{&JtyU*iU8kaV~OFRp$*KuoEnlKb=NPLN_c88zYa|Z5S;CyM^2y^5`ue#9lCKcI#pF-^bBgOiITk?QE=j+1s2?Mt#~0N{>lo*2}#_PbmJx{1>3@uP4%%D{E)Qk|5SwOf|06@A#fH{_j6qXlXx~94ywv&EoGk`Suu~)L4}selCKCCp>mzOtJ)&L^B_UL3#tlpn9LVOy8TB!i^8WoWyYO4F+|3^M9%_zNt*STc%!+OFd1^r&pu~IIV5@MLHRW=z;N1;u-F(r&M8cydEwfahq+i{N;}Xb>R>TQq2PMd4@lhgEBq4w!fLOA}w0W1Xfz>;!^g#n@4S?l;Z=7LW}Gj@H-wJ2(4$%in*;dK$ELh-#$*_*YeRP+~?CVN8lR_?_f`h;41u9)P_dZaizuQTkDa72=?iiWl*SLn3RWl1<3Bf?ivrV?siuVKBNnq^=-yp2>|ZA?M{K=j3qS3!K-AE;5|O=aY0^5^^b6i(kW3%c)hKCK}bezgHN)U?$Z+B$s%!joKSnCxh%HtbIiz&@)T;|DJ%YZ4~51M-H)3*9}A<4;?S&;D-A2@?+$3TPpi{$1|JRrd-Pz7`Aqv1>uYXpO^=XPuWIglxyaU?TbT8o1jqE+^T8SOc*d}tUJ{=8=h-_In2CC~w(tZQrg6A&@Xgn&Va&2!P7vPHb2<xa9G6!LdYygnbe!@a!;+RWu(Aw|*63Wg03`ZYDhmUtQ->iKm)uc)wsDOuhbeb5tXH4`lvg~tJb!m(7H*MmJ6;tz9LuYjK|Eym-q%*<fd(=-BW8YloVchfgUkDPwPE99fKu76cj|6rR0MWNXK8X%E~*q&oR%a)Y`nm$2K*)>JX(|@&dPDN9U^w)4UcA&^(TAA^OIA@R3cTThud$eor;s7M>;b~bZv{~{=O{Ugqj5w%ZbsqG%qP!4x;5cH{Sw8Mgrq54Jo6aZPA85L(o`v&eNTA>}`r;LN~cq$lk>~Z^G|7LPEC4%eArgj9v+7$^~&)lCCDH0s@bEFz!vp>l_a+42XuH#prI4%B<mTR@+B}aQu^A*)~$6O1$OVSz&A>T4W>blV$RE`sKrDZ!h6C9FO^Y{p1DZ(i6a83-Ooja%M-gjE#7x2-I;`6LC~38gjJr@ffCHUFEPWyUgct&#FsmGwkU-uWb2_o*rR&H7H1NS#EJR$ICfhrU$MVtRb@tR?@?8UM}(NpHpkgpe-O})ERBsGjNl}DhFs&+dO4i?T(pDRcmdv=*A!CBC@#XUTUo}W#+~l#XggU81yjxt$neCHaXVBBBZ0gwJ{bf=I9)4I_>Y=yF1$a0P<VcwLX9AsgAl$TLF_E-+3UM37&B$F-G;{UsLM>FE~CJX`QW1Z?%)kDpQHW1r$<>{RhnX9(&7Z(*J0`K+Pm+CLY)oe7TZ%&VWna$s=bJb3ry8E#16hITWo(d!%ZMFthN7;ed}j!3BT3Bp?tzn{e-BnlM?=F@TP9B9d9j4X1KMd;su7^UwBX@toaJxoaDJcI~N6Fn(93)F2iw#KR`toy@HSjcM5(9}$7wL&JbR(*g-{n>5K^hPE+QY9iNOX29wsME**VQTUNrk$Myd@(?|@{RPwB7!n1{_+R!jF5{oW3Dw*9Y0dYJ{n`VzA7?d>mytf6v#ow8`Y&zHI7*V8UF-8WT_N0!<y}#wy?<$2iV>ch6dI5a_BN=ASq7XU=*Y3Jf<ZK!0YnO*=t}2qmjGTvMVQLo79wtPCU=GCi}Ew9;|wVrq+|M-Sn+F<)DZ}FGno<x<%@iE>4c9!l?pj}KAM?lHj%a$Z`kzRKovEzv1Om=z}|y0X_xHjP0V?%b57`KY!JbZr7nY*SG~vw8zf>GJV7Y1e(f&|jWPN77RJjSTZfO0Nm!I4%f3h41-4plmjs=VvAHjbedpKkx{Gg*SW-RR^xzyVkfEi~g4Fbdy1?$=CLX3_Dgi*~<o>n4F=`53yL%ZPNYt7*fcw@Ca`&il`Hsis^8cqFM+gG;5Kw}h-<NipeQ!D83>jm2g#z!FQCiQ)Fr4yzXt;+QQ-HYm3-r$t;*v|@&s<CK)h6y|=c1Hw>9yN@i8B61`#tBAnrq?Fu95=PBAYzrImC(3u9&>S-n12-iD;pRNHX`M{?oPu6_lsP{BM4{`P*_hMcAVi-LHUJ&3TV_YD||uj(cE(F)Z$zT02L8vRM{vll~Y#B3&AqU#f`2;T;*?CPqHRtKdgNU?kvsp;-L7p&j}Oz13a2&u4b_?B;ux{mR*^w@ML>bZn6_be6k>p&v(3@lXaSq38Fnj|1pP5FoI`9I$u7)Zutp2E1^E<IItZgtrmeo3H23#m8EpLV;$Tegos;&_Hhi?<v!LJs?@$uSj|%&d@0XKq#o-EbTa-BAQO-YMx~TwXXyW_SJ;+XMOUw|Ed-Y&pHIYl-8sDRw-!XQ^<C4B<8Y9=sJD{x?<3tDNZ70XV$=c;6)w!ny{aW7!p_f)zltOT8<^ru?6urPnBb%C{B9_o`jl87`kErYm1+^Yf6s&{+tnULM@`<EAAIDFTz<zbqNvUVO*^3KHkA2l8g_xSCOC|av+~qx+cM_>-j0<PZn`RF@?SASme&i{_-WH#&Yb>rId0j1Wu2l2r1}tYDkYUS|6V;+5FdYr+T1B9ml}FtVaY$V;+ZidHLWi*CwCY^cs5!AU>~g%Nn2rE@S*?;?@t5=ly{N8;<~#qlT~sYTbD9$K67*`>BshN{(Cd-Z&rNA8w?whr;xc9{{b!aaawqj(NadiO`cxXX$TQly<mTUEe^WwXet-B-@*mXW4fPI&if}WjiA0Kd;XbDUrd`@U$9=KhgqDLY@xJ9?O*DCowP*QH@~qq4il00zCM#5kzZz?W*w)X`iXbBjx8l9^B&+5(B+cmL6>t`9{cigxWH%lJX)$6eiJ;-seZ|G42lv4|vR4ms{iCX-h=rWl1U##IUy&#P=?sse!v@&(z1p)mnK%<Pe9K*xmU{KXd(D<FjkAWZWgN&WHDWvLGVHYAKbe^oz40A^-r0-m~;Au<Gilu2ufn);WeE$soox<F7xbTF2Xg*n|kn1wm6<xKGD_E%KYkTOwaQ=k}-2$0tm*(F5%9-6n@1rpM*)I=`-6i(86>aVVH{O$RL9Y?GX4yxK-Je&QeI3+gQaX`>eSTGWY4HxcczKwLmN$6LJzksp6+p08Ph$}3oiJum+mBKCWi_F%*wc(#T6z(nFbjMH`PkaJm<&Sx{iMsD?LP3diYJ+aP!k0sfo71<S9;|e&jM{}8H2wP1!h!dFUR_0u;@raW6(D#l9N~F@{8mu>$$7p`soukMQBNg_`7g*CAl_`d>xwH@T(lr3>@Hs*4r;?hz3?blvU-DMzaPoEu#furS(V<HHv7y7lLFVI~Xnhe4LCcs!mCZ(SOv@Nk8;@HJ^w{WJFQ-2NctXSS55FElDIA7b%rtgA3s);wy^E7@cmeq%*(S@oTz}h2MOe$vJ<L6^0<Cf!kJ9t_;p&Cfv>XwV$QToI?t5C<I9*6OrPgGc^w&<p$7HK(qTBYz(^s8%yC*y`gv}Egw(!7ZnJsdI-ww7@tLc8(`xSQj$%hS6tJ#2YR-VCX|LfZ91;vglLu}ehm;qYImJey@Ho8B3j#onor#!sU9HGkYltMRQ*D-D1bVf!@9RxZvDTejgEVG5$QZDXx-jYOPfZcI`BOX-x(WUS;;2X6nqiq0qzs52_0_}3#TM4cDJOCBl{R}MSc(K|N_5`Qh3|1E}iM^mZfM+`7;fqHw7~Y}<3t6lTXLhJ`gA|Ipq4vZ+*jO>bBuoz^<7E7n?4utKBOJ6$k&sJY;SlYIL{i>@Gf7I`Zv(;*8)vaMrBl5B5zsB_D}RsJ+;+6*rp{;A%r(YGJzIYIFsmiUM!kH72|F8A3aztJDItRHkNF_STa7Gs_RPFG2pD;)<5;V>aCgfM8$V5EYTC=((}h<egP2~p&x4!yBN%++1q|%{nJ*xvK{27ZhC$!+98%ld_`Qj~ouAXm*xPR+tmW4EauFC%MYI`yDIvZ_)JHfV6{4|}T38tD#}c>tp{m^f|5|F>{}|~7>McI7Ydda`YmAy{y0ytS5ur2%Np*o@@LQffAk>+i-_}gD!~j65n5nP)%$n|F>FDc4T5ab%4&z!$!m5OW5PITR?9aw=VB{l^BNXDlqop>Hbp2^z`*+Ov8#>S1VKz#ptFoL!ckVggCvlhyMxi{uXSdrA5i%X0!SFJ;oDT(I1tU0%3$N7LS1Cj1#ds%c9#{Vy9HIt}mI$@7<V#Q;j=Bq<XlnayZkH3w_a|Jhmp%`!DC3ts9)=t`rlqGTz>^{^Eq8&#naH0z;_*$&LU+)g`-1V2L$(S_9*CFm=v^~^G@i<OtAakBDj9{1%v%KD%6~Auk2{)sFoecuq6obx0FLHPq1G)eZj0i`P?sP_>=R)xmoFtnqA}lRCPmwy$pMkGV6UAxaOcfN3qRATo-?YR9x`UB*2toIdEPE1BO{vk?EU8>$^wVgQi0tVz~5iL<0C%hgX5tz#5s6OMFY+R8xeVCutp|Oe-e^N_w|xFK#_a@5>%VQCAGP&eLoi=_JMqL*wsKwEua*}x}(@ZfjXDo&hb1&VV)vA<r9)!vt*yc)hbST&d64lLjd?@D-P9_%otHa##V?>{ac%0`x}`T<1*Q&PB%@LC*BP$>^!~VKa9H6s#=#GaHU_BgKeN0?D!z-MH-)04tEx;P2^6blYA!Q2gtEL)LE$q35TCev8Ol@_UmTr0yZTIJ)%~0&^gV|3BwBsltMNlF?x1N@gi^H?0LQ7L<)~WxK%TMbh5^{Q)YCH%vO~LL5sYr>9ZuqBgfRLN@n^}$;cc#<EhFaNuICZc8+OPQ)}mu%0gP0dURefb~{(M@nXty&kLw=WnrM~5%2bnBjYo{Re@vO%0oD411=NGt*rEVABj<W?vXkka?j66q0wZIJV7h}$iIvgx_e?=VbreU7x!2k+xSD<3mDd1ELf<yhwK_tb=mBtvWG5W^QbQ1Z)%oqQpJGPx49440a2}{@QFr2H60Dzn_))rK<f&l6|y=nAzHXZM3wF}&4)M-x#~E|{FRisr|M{06(LTcx5j?H*7*?UX)dPvA?wJB-bMG$_fWma5h_~$&SHc-h|-bdviNkb)H6%Z?L!oQrx4T2kJBmcYwNQ`-sDNj;ekmZMVRhJ!j~`U*I6v1_cxa#1~YOr3_9cCpC(L{D<-9dg1+XzR>}m?+P1JKv)@eVfBbO3kN3Ni$&(M>bTc+Y4HH1zLSNwalhbC@1>-E_!CeWZ1+3}uFondI+EGI`($`rxcKK+J*c3aylX%&RiNJRbD0`&o)gYWyHSM^47OLp2g%Cy)6(F3|D}8`FA;yKjcqN>f?s4zl_6>;((#hbSd3dqMy}8?S3}qwq+zT5+ob5-{7akp;C=qzK&KQ)4kSdln+R+8e;ju2E3!}^!b!gtx9O)4xkrR8}OLFnj%oeuu*Z)0g!d-^jl{&AxTeP%d3nMFHJe!LRDQSr_s|0X=+7M8I9|A9Ppp$f`zqK9KY(p55;_kEH%XnV+u{W*x5d!n+ZoCH%QK+~~kaynifkOf>WJ33oF7xXkG?=mi0UIUbStUD0^J#6`!F2vS&rE9H5p|je?2%WI0ngn3hfVvrzoW_Q3{@o5?~2|#<A-cdEJ)awG<mOx+tI9Lv7kA`kmuLT5OZV{V#otqo05vWS=v*C{-~O-0cH}I+w~GT$Oq--6AZU2ODw+T_#f2sZKIapbV?c3x!tn%_~>N6=$vw1!~p0Zq=MTr2nMb5<gCWBw1wtpJRQE}@*{SRj#z<ydw(W71}eSN_|>B<A}d_Y>Vx<Q&e^{emwl)Ou}o?|7jJ`hPrntCm22cQI`tnD8UGoIHM$=n=QOv?Cm#X{DRbacLij)b`Ok&>{$G^gi#-0{CH$_MZOaTI`v3eNB9{Zg'
_PQS_MODELS = None
_PQS_LIVE_HISTORY = {}

def _pqs_models():
    global _PQS_MODELS
    if _PQS_MODELS is None:
        import base64,zlib
        _PQS_MODELS=json.loads(zlib.decompress(base64.b85decode(_PQS_MODEL_BLOB)).decode())
    return _PQS_MODELS

def _pqs_quarter(day):
    return day[:4]+'Q'+str((int(day[5:7])-1)//3+1)

def _pqs_context_from_tasks(tasks):
    # Only completed previous full sessions. Full current session is NOT used
    # for current features, even when present in historical CSV.
    hist=[];ranges=[];out={}
    for day,g,_ in sorted(tasks,key=lambda x:x[0]):
        out[day]=(float(np.median(hist[-20:])) if hist else float('nan'),
                  float(np.median(ranges[-20:])) if ranges else float('nan'))
        h=g.high.to_numpy();l=g.low.to_numpy()
        hist.append(float(np.mean(h-l)));ranges.append(float(max(h)-min(l)))
    return out

def _pqs_live_context(day):
    if day<'2025':return (float('nan'),float('nan'))
    if day not in _PQS_LIVE_HISTORY:
        from sync_monthly_data import sync_yearly_masters
        sync_yearly_masters(ROOT/'data')
        paths=[ROOT/'data'/f'NIFTY_{y}_1min.csv' for y in (int(day[:4])-1,int(day[:4]))]
        paths=[p for p in paths if p.is_file()]
        if not paths:raise ValueError('PQS V3 requires existing NIFTY yearly CSV history in data/')
        tasks,_=sessions(paths)
        prior=[x for x in tasks if x[0]<day]
        if len(prior)<20 or (pd.Timestamp(day)-pd.Timestamp(prior[-1][0])).days>4:
            raise ValueError('PQS V3 needs up-to-date history of at least 20 completed market sessions in data/')
        v=[float(np.mean(g.high.to_numpy()-g.low.to_numpy())) for _,g,_ in prior[-20:]]
        z=[float(g.high.max()-g.low.min()) for _,g,_ in prior[-20:]]
        _PQS_LIVE_HISTORY[day]=(float(np.median(v)),float(np.median(z)))
    return _PQS_LIVE_HISTORY[day]

def _pqs_features(d,row,prior,context,adaptive):
    o,h,l,c,ts,ix=d
    tt,side,setup=row[:3];j=ix[tt];i=j-1
    if j<1:raise ValueError('PQS needs a completed signal candle')
    s=1 if side=='CE' else -1
    H,L,O,C=(h,l,o,c) if s==1 else (-l,-h,-o,-c)
    a=max(.01,np.mean(H[max(0,j-10):j]-L[max(0,j-10):j]));e=O[j]
    rng=max(.01,H[i]-L[i])
    f={'setup_'+setup:1.,'side_'+side:1.,'minute':j,'A':a,'signal_body':(C[i]-O[i])/rng,'closepos':(C[i]-L[i])/rng,'gap':(e-C[i])/a,'risk_proxy':(e-L[i])/a,'daypos':(C[i]-min(L[:j]))/max(.01,max(H[:j])-min(L[:j])),'opening_move':(C[i]-O[0])/a}
    for w in (5,10,15,30,60):
        k=max(0,j-w);hh=H[k:j];ll=L[k:j];cc=C[k:j];oo=O[k:j]
        f.update({f'mom{w}':(cc[-1]-oo[0])/a,f'pos{w}':(cc[-1]-min(ll))/max(.01,max(hh)-min(ll)),f'room{w}':(max(hh)-e)/a,f'range{w}':(max(hh)-min(ll))/a,f'eff{w}':(cc[-1]-oo[0])/max(.01,abs(np.diff(np.r_[oo[0],cc])).sum()),f'up{w}':np.mean(cc>oo),f'wick{w}':sum(hh-np.maximum(oo,cc))/max(.01,sum(hh-ll)),f'overlap{w}':np.mean(np.maximum(0,np.minimum(hh[:-1],hh[1:])-np.maximum(ll[:-1],ll[1:]))/np.maximum(.01,np.minimum(hh[:-1]-ll[:-1],hh[1:]-ll[1:]))) if len(hh)>1 else 0})
    for w in (5,15):
        z=j//w
        if z>=2:
            hh=H[:z*w].reshape(z,w).max(axis=1);ll=L[:z*w].reshape(z,w).min(axis=1);cc=C[w-1:z*w:w];oo=O[:z*w:w]
            f.update({f'htfbody{w}':(cc[-1]-oo[-1])/max(.01,hh[-1]-ll[-1]),f'htfmom{w}':(cc[-1]-oo[max(0,z-3)])/a,f'htfbos{w}':float(cc[-1]>max(hh[max(0,z-4):z-1]))})
        else:f.update({f'htfbody{w}':0,f'htfmom{w}':0,f'htfbos{w}':0})
    old=[x for x in prior if x[5]<tt]
    f.update(prior_count=len(old),prior_pnl=sum(x[3] for x in old)/100,prior_losses=sum(x[3]<0 for x in old))
    if adaptive:
        pv,pdr=context
        if not np.isfinite(pv) or not np.isfinite(pdr):raise ValueError('PQS V3 prior-session volatility is unavailable')
        f['relA']=a/max(.01,pv);f['range_vs_day']=(max(H[:j])-min(L[:j]))/max(.01,pdr)
        f['A_pct']=a/abs(O[j])*10000;f['day_eff']=(C[i]-O[0])/max(.01,np.abs(np.diff(np.r_[O[0],C[:j]])).sum());f['open_range_pos']=(C[i]-min(L[:min(j,15)]))/max(.01,max(H[:min(j,15)])-min(L[:min(j,15)]))
        for w in (10,30,60):
            k=max(0,j-w);hh=H[k:j];ll=L[k:j];cc=C[k:j];oo=O[k:j]
            f[f'mom_rel{w}']=(cc[-1]-oo[0])/max(.01,pv)
            f[f'adverse{w}']=np.mean(cc<oo);f[f'abs_eff{w}']=abs(f[f'eff{w}'])
            f[f'vol_frac{w}']=np.mean(hh-ll)/max(.01,pv)
            f[f'break_count{w}']=sum(cc[1:]>hh[:-1])/max(1,len(cc)-1)
            f[f'failed_break{w}']=sum((hh[1:]>hh[:-1])&(cc[1:]<hh[:-1]))/max(1,len(cc)-1)
        f['regime_trend']=float(f['mom30']>2 and f['htfmom15']>0 and f['eff30']>.2)
        f['regime_range']=float(f['range30']<6 and f['overlap30']>.5)
        f.pop('A',None)
    return f

def _pqs_predict(z,f):
    row=[float(f.get(c,0.)) for c in z['columns']]
    score=z['bias']
    for tree in z['trees']:
        i=0
        while not tree[i][0]:
            n=tree[i];x=row[n[2]]
            i=n[4] if (n[6] if math.isnan(x) else x<=n[3]) else n[5]
        score+=tree[i][1]
    return float(1/(1+np.exp(-score)))


_PQS_ROLLOVER_ATTEMPTED=set()
_PQS_ROLLOVER_LOADED={}
def _pqs_rollover_path(q):
    return Path(__file__).parent/'pqs_quarterly'/f'{q}.json'

_PQS_ACTIVE_LOGGED=set()

def _pqs_select_legacy(day):
    versions=_pqs_models()
    if day<'2025':return versions['raw']
    q=_pqs_quarter(day)
    models=dict(versions['quarters'])
    # Only locally validated models, never a future quarter.
    for path in sorted(_pqs_rollover_path(q).parent.glob('????Q?.json')):
        k=path.stem
        if k>q or k in models:continue
        try:
            stamp=path.stat().st_mtime_ns
            cached=_PQS_ROLLOVER_LOADED.get(k)
            if cached is None or cached[0]!=stamp:
                obj=json.loads(path.read_text())
                if obj['quarter']!=k or obj['schema']!=1 or not obj['validated']:continue
                model=obj['model']
                if model['columns']!=versions['quarters'][max(versions['quarters'])]['columns']:continue
                if not model['trees'] or not 0<=model['limit']<=1:continue
                _PQS_ROLLOVER_LOADED[k]=(stamp,model)
            models[k]=_PQS_ROLLOVER_LOADED[k][1]
        except (OSError,ValueError,KeyError,TypeError):continue
    eligible=[k for k in models if k<=q and models[k] is not None]
    if not eligible:raise ValueError('No historical PQS model available for '+q)
    active=max(eligible)
    if (q,active) not in _PQS_ACTIVE_LOGGED:
        _PQS_ACTIVE_LOGGED.add((q,active))
        print(f'PQS requested={q} active={active} mode=validated inference',file=sys.stderr,flush=True)
    return models[active]

def _pqs_select(day):
    if day<'2027' and _QUARTER_OVERRIDE is None:return _pqs_select_legacy(day)
    z=_quarter_models(day)['pqs']['model']
    return z if z is not None else _pqs_select_legacy(min(day,'2026-12-31'))

def _pqs_refresh_quarter(day,tasks):
    """Backtest startup only. Fit 15 months, validate on next 3 months.
    Keep original embedded models immutable; retain prior model on any failure.
    """
    q=_pqs_quarter(day)
    versions=_pqs_models()
    if q<=max(versions['quarters']) or q in _PQS_ROLLOVER_ATTEMPTED:return
    _PQS_ROLLOVER_ATTEMPTED.add(q)
    path=_pqs_rollover_path(q)
    if path.is_file():return
    rejected_path=path.with_suffix('.rejected.json')
    if rejected_path.is_file():
        try:
            record=json.loads(rejected_path.read_text())
            if record.get('quarter')==q and record.get('status')=='validation_rejected':
                print(f'PQS {q}: previous validation rejection recorded; retaining validated model',file=sys.stderr,flush=True)
                return
        except (OSError,ValueError,TypeError):pass
    print(f'PQS {q}: preparing quarterly model from completed history...', file=sys.stderr, flush=True)
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        import tempfile
        start=pd.Timestamp(year=int(q[:4]),month=1+3*(int(q[-1])-1),day=1)
        begin=(start-pd.DateOffset(months=18)).strftime('%Y-%m-%d')
        split=(start-pd.DateOffset(months=3)).strftime('%Y-%m-%d')
        end=start.strftime('%Y-%m-%d')
        hist=[t for t in tasks if '2023-01-01'<=t[0]<end]
        if len(hist)<250 or sum(t[0]>=split for t in hist)<40:
            raise ValueError('insufficient completed historical sessions')
        context=_pqs_context_from_tasks(tasks)
        previous=_pqs_select((start-pd.Timedelta(days=1)).strftime('%Y-%m-%d'))
        columns=previous['columns']
        X=[];P=[];D=[];F=[]
        print(f'PQS {q}: replaying {len(hist)} historical sessions...', file=sys.stderr, flush=True)
        for number,task in enumerate(hist,1):
            d,arr,rows,_=_prepare_combined(task)
            for r in rows:
                f=_pqs_features(arr,r,rows,context[d],True)
                X.append([float(f.get(c,0.)) for c in columns])
                P.append(r[3]);D.append(d);F.append(f)
            if number%5==0 or number==len(hist):
                print(f'PQS {q}: processed {number}/{len(hist)} sessions', file=sys.stderr, flush=True)
        X=np.asarray(X);P=np.asarray(P);D=np.asarray(D)
        train=D<split;valid=~train
        if train.sum()<150 or valid.sum()<50 or len(set(P[train]>0))<2:
            raise ValueError('insufficient training/validation trades')
        ids=np.flatnonzero(valid)
        pnl=P[valid]
        def keep(model,i):
            f=F[i];score=_pqs_predict(model,f)
            if f['mom30']>versions['override_mom30'] and f['htfbos15']>0:return True
            return score>=model['limit'] if model['strict'] else score>model['limit']
        old=np.array([keep(previous,i) for i in ids])
        def metrics(mask):
            v=pnl[mask]; equity=np.r_[0.,np.cumsum(v)]
            return (float(v.sum()),int(sum(v>0)),int(sum(v<0)),float(v[v>0].sum()/max(1e-12,-v[v<0].sum())),float(max(np.maximum.accumulate(equity)-equity)))
        baseline=metrics(old); best=None
        print(f'PQS {q} EXISTING metrics={baseline}',flush=True)
        for method,lower in [('ROLLING',begin),('EXPANDING','2023-01-01')]:
            mask=train & (D>=lower)
            if mask.sum()<150 or len(set(P[mask]>0))<2:continue
            clf=HistGradientBoostingClassifier(max_iter=35,max_leaf_nodes=8,min_samples_leaf=30,l2_regularization=3,random_state=0).fit(X[mask],P[mask]>0)
            trees=[]
            for pred in clf._predictors:
                trees.append([[int(n['is_leaf']),float(n['value']),int(n['feature_idx']),float(n['num_threshold']),int(n['left']),int(n['right']),bool(n['missing_go_to_left'])] for n in pred[0].nodes])
            candidate={'columns':columns,'bias':float(clf._baseline_prediction.ravel()[0]),'limit':previous['limit'],'strict':previous['strict'],'trees':trees,'training_method':method,'training_start':lower,'validation_start':split,'end_exclusive':end}
            if not np.allclose([_pqs_predict(candidate,F[i]) for i in ids],clf.predict_proba(X[valid])[:,1],atol=1e-9):raise ValueError('candidate serialization mismatch')
            new=np.array([keep(candidate,i) for i in ids]); m=metrics(new)
            print(f'PQS {q} {method} metrics={m}',flush=True)
            if m[0]>=baseline[0] and m[1]>=baseline[1] and m[2]<baseline[2] and m[3]>=baseline[3] and m[4]<=baseline[4] and not np.any(old & ~new & (pnl>0)):
                if best is None or m[0]>best[0][0]:best=(m,candidate,lower)
        if best is None:raise ValueError('both candidates failed validation; existing retained')
        _,candidate,begin=best
        path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.tmp')
        try:
            with os.fdopen(fd,'w') as out:
                json.dump({'schema':1,'quarter':q,'validated':True,'model':candidate,
                           'train_start':begin,'validation_start':split,'end_exclusive':end},out,allow_nan=False)
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
        print('PQS quarterly candidate validated and saved:',q,flush=True)
    except Exception as exc:
        print('PQS quarterly refresh retained previous model:',q,str(exc),file=sys.stderr,flush=True)


def _pqs_reject(day,d,row,prior,context):
    versions=_pqs_models();adaptive=day>='2025' or (_QUARTER_OVERRIDE is not None and _QUARTER_OVERRIDE['pqs']['model'] is not None)
    z=_pqs_select(day)
    f=_pqs_features(d,row,prior,context,adaptive)
    score=_pqs_predict(z,f)
    reject=score<z['limit'] if z['strict'] else score<=z['limit']
    if adaptive and f['mom30']>versions['override_mom30'] and f['htfbos15']>0:reject=False
    return bool(reject)

def _pqs_tuple(r):
    return (r['entry_time'],r['side'],(r.get('continuation_type') or r['setup']),
            float(r.get('net',0)),float(r.get('mfe',0)),r.get('exit_time','99:99'))

def _pqs_key(r):
    return (r['entry_time'],r['side'],(r.get('continuation_type') or r['setup']))

def _pqs_report_filter(base_map,data_map,details,context,days):
    # Preserve full original scheduler and ICT. Only realized primary output is filtered.
    filtered={};blocked=set()
    for day in sorted(days):
        bb=base_map[day];out=[]
        for r in bb:
            if _pqs_reject(day,data_map[day],r,bb,context[day]):
                blocked.add((day,*r[:3]))
            else:out.append(r)
        filtered[day]=out
    actual=[r for r in details if (r['date'],*_pqs_key(r)) not in blocked]
    return filtered,actual,blocked

def _pqs_live_filter(day,d,base,audit,pos,context):
    bb=[_pqs_tuple(r) for r in base]
    rejected={r[:3] for r in bb if _pqs_reject(day,d,r,bb,context)}
    if pos:
        r=_pqs_tuple(pos['row'])
        if _pqs_reject(day,d,r,bb,context):rejected.add(r[:3]);pos=None
    return ([r for r in base if _pqs_key(r) not in rejected],
            [dict(r,decision='VIRTUAL_PQS_V3') if r['decision'] in ('ENTER','SWITCH') and _pqs_key(r) in rejected else r for r in audit],pos)

# ---- End PQS V3 ----


# ---- CORE7 | experimental price-action veto AFTER PQS V3 ----
# Exact seven-rule threshold-stable research subset; not independent validation.
# Only ordinary CORE trades, not CORE_PB2_BOS, OPEN, continuation or ICT.
# All accepted trades retain their original fill, SL, MFE, exit and PnL.
# A rejected signal remains reserved in the unchanged shadow scheduler.
# Default ON in historical and shared live replay; explicit opt-out supported.
CORE7_BACKTEST_ENABLED = True
CORE7_LIVE_ENABLED = True

def _core7_regular_core(row):
    return (row.get('setup') == 'CORE'
            and not row.get('continuation_type')
            and not row.get('post_bos_pb2', False))

def _core7_rule_hits(d, row, previous=None):
    """Return causal CORE7 rule names from completed pre-entry bars only.

    A = average high-low range of the last ten completed 1m candles
    (minimum .01), not true-range ATR. External sweep features reuse
    dayfeatures() with its original internal normalization and confirmed pivots.
    Missing structural evidence cannot trigger a veto.
    """
    if not _core7_regular_core(row):
        return ()
    o,h,l,c,t,ix=d
    j=ix.get(row.get('entry_time'))
    sig=ix.get(row.get('signal_time'))
    ref=ix.get(row.get('reference'))
    if j is None or sig is None or ref is None or j<1 or not 0<=ref<=sig<j:
        return ()
    i=j-1
    side=row.get('side')
    if side not in ('CE','PE'):
        return ()
    s=1 if side=='CE' else -1
    # Physically truncate to completed bars: no entry-bar or future OHLC.
    O=s*o[:j]; C=s*c[:j]
    H=h[:j] if s==1 else -l[:j]
    L=l[:j] if s==1 else -h[:j]
    a=max(.01,float(np.mean(H[max(0,j-10):j]-L[max(0,j-10):j])))
    pdhl=tuple(previous[:2]) if previous is not None else None
    pre=(o[:j],h[:j],l[:j],c[:j],t[:j],{tt:k for k,tt in enumerate(t[:j])})
    probe=dict(qualified=True,side=side,setup='CORE',signal_time=row['signal_time'],A=a)
    ext=dayfeatures(pre,pdhl,s,{i}).get(i,{})
    probe['external']=ext
    features(pre,[probe],pdhl)
    st=structural(probe,pre,pdhl)
    f={'confirm_break':(C[i]-H[ref])/a,
       'mom60':(C[i]-O[max(0,j-60)])/a,
       'up3':float(np.mean(C[max(0,j-3):j]>O[max(0,j-3):j]))}
    for step in (5,15):
        n=j//step
        if n<1:continue
        hh=H[:n*step].reshape(n,step).max(axis=1)
        ll=L[:n*step].reshape(n,step).min(axis=1)
        cc=C[step-1:n*step:step];oo=O[:n*step:step]
        f['htfbody'+str(step)]=(cc[-1]-oo[-1])/max(.01,hh[-1]-ll[-1])
        f['htfmom'+str(step)]=(cc[-1]-oo[max(0,n-3)])/a
    f.update({'smc_'+k:v for k,v in ext.items()})
    f.update({'str_'+k:v for k,v in st.items()})
    # Thresholds are intentionally unrounded to reproduce the research subset.
    rules=(
        ('CORE7_R1',('htfbody5','>',0.7564903286556314),('smc_oppsweepage8','<=',13.0)),
        ('CORE7_R2',('confirm_break','>',0.3593824781555653),('str_compression8','<=',0.051698230635702405)),
        ('CORE7_R3',('smc_bosroom5','<=',-3.197026022304919),('smc_oppsweepage5','<=',3.0)),
        ('CORE7_R4',('mom60','<=',0.0020184006500986312),('smc_room30','<=',-0.5569492067436941)),
        ('CORE7_R5',('up3','<=',0.3333333333333333),('smc_pdroom','<=',-3.2847861881763656)),
        ('CORE7_R6',('htfmom5','>',4.311671557605979),('smc_bosroom2','>',-2.609999460413732)),
        ('CORE7_R7',('htfbody15','<=',0.17312267138321671),('str_compression8','<=',0.0915433230944438)),
    )
    def matches_condition(condition):
        key,op,level=condition
        value=f.get(key,np.nan)
        return bool(np.isfinite(value) and (value>level if op=='>' else value<=level))
    return tuple(name for name,*conds in rules if all(matches_condition(x) for x in conds))

def _core7_report_filter(actual, actual_details, data_map, previous_map, days, enabled=True):
    """Apply only to trades surviving PQS; do not alter primary/ICT replay."""
    if not enabled:
        return actual,actual_details,{},[]
    blocked={};removed=[]
    for row in actual_details:
        day=row['date']
        if day not in days or not _core7_regular_core(row):
            continue
        hits=_core7_rule_hits(data_map[day],row,previous_map.get(day))
        if hits:
            key=(day,*_pqs_key(row))
            blocked[key]=hits
            removed.append(row)
    filtered={day:[r for r in actual[day] if (day,*r[:3]) not in blocked] for day in actual}
    kept=[r for r in actual_details if (r['date'],*_pqs_key(r)) not in blocked]
    actual_blocked=sum(len(actual[d])-len(filtered[d]) for d in filtered)
    if actual_blocked!=len(blocked) or len(removed)!=len(blocked):
        raise RuntimeError('CORE7 detailed/summary key mismatch: refusing inconsistent report')
    return filtered,kept,blocked,removed

def _core7_print_report(blocked,removed,enabled):
    if not enabled:
        print('CORE7 | OFF (original PQS V3 baseline)',flush=True)
        return
    print('CORE7 | ON | post-PQS fixed-schedule research; no additional ML',flush=True)
    print('CORE7 | blocked ordinary CORE:',len(removed),
          'W:',sum(r['net']>0 for r in removed),
          'L:',sum(r['net']<0 for r in removed),
          'fixed-schedule net delta:',round(-sum(r['net'] for r in removed),2),flush=True)
    for k in range(1,8):
        name='CORE7_R'+str(k)
        rows=[r for r in removed if name in blocked[(r['date'],*_pqs_key(r))]]
        print(name,'matched:',len(rows),'W:',sum(r['net']>0 for r in rows),
              'L:',sum(r['net']<0 for r in rows),'points avoided:',round(-sum(r['net'] for r in rows),2))
    print('Individual rule counts overlap; the CORE7 total counts each trade once.',flush=True)
    print('CORE7 thresholds selected retrospectively on 2023–2026; not independently validated.',flush=True)

def _core7_live_filter(d,base,audit,pos,previous,enabled):
    """Optional shared prefix hook; off by default while validating the backtest."""
    if not enabled:
        return base,audit,pos
    rejected={_pqs_key(r) for r in base if _core7_rule_hits(d,r,previous)}
    if pos and _core7_rule_hits(d,pos['row'],previous):
        rejected.add(_pqs_key(pos['row']));pos=None
    return ([r for r in base if _pqs_key(r) not in rejected],
            [dict(r,decision='VIRTUAL_CORE7') if r['decision'] in ('ENTER','SWITCH') and _pqs_key(r) in rejected else r for r in audit],
            pos)

# ---- End CORE7 ----

_ML_CONFIG_LOGGED=set()
def print_ml_configuration(day,mode,core7=True,p51=True,v3=True,depth3=True,bundle=None):
    q=_pqs_quarter(day)
    models=_quarter_models(day); manifest=_QUARTER_PIN_MANIFEST[day] if day in _QUARTER_PIN_MANIFEST else _quarter_manifest(day)
    key=(q,mode,core7,p51,v3,depth3,manifest['quarter'] if manifest else None,tuple((v['method'],v['version']) for v in models.values()))
    if key in _ML_CONFIG_LOGGED:return
    _ML_CONFIG_LOGGED.add(key)
    def label(k):
        v=models[k];z=v['model']
        if k=='pqs' and z is None:
            version='2023-24 RAW' if day<'2025' else min(q,'2026Q4')
            return 'EXISTING | '+version
        return f"{v['method']} | {v['version']}"+(f" | threshold={z['limit']:.8f}" if z is not None else '')
    lines={'Mode':mode,'Active Quarter':q,'Quarterly Selection':'ENABLED (2027 onward)','Rolling Training':'ENABLED','Expanding Training':'ENABLED','Existing Comparison':'ENABLED','Old Model Fallback':'ENABLED','Model Version Backup':'ENABLED (immutable quarter snapshots)',
           'ICT ML':label('ict')+(f' | threshold={bundle[1]:.8f}' if models['ict']['model'] is None and bundle is not None else ''),'PQS V3':label('pqs')+f" | threshold={_pqs_select(day)['limit']:.8f}" if models['pqs']['model'] is None else label('pqs'),
           'Depth3':(label('depth3')+(f" | threshold={DEPTH3_THRESHOLD:.8f}" if models['depth3']['model'] is None else '')) if depth3 else 'OFF',
           'CORE7':'ON' if core7 else 'OFF','P51 Protection':'ON' if p51 else 'OFF','Selective V3':'ON' if v3 else 'OFF',
           'Selection Status':('HISTORICAL BASELINE' if q<'2027Q1' else ('VALIDATED '+manifest['quarter'] if manifest and manifest['quarter']==q else 'FALLBACK / QUARTER NOT PREPARED')),
           'Future Data Leakage':'DATE GUARD ON; historical baseline in-sample / retrospective; full audit required'}
    print('========== ML MODEL CONFIGURATION ==========',flush=True)
    for k,v in lines.items():print(f'{k:21}: {v}',flush=True)
    print('============================================',flush=True)

def run_live_session(day,g,previous=None,profile=PROFILE,options=DEFAULT_OPTIONS,bundle=None,pqs_context=None,enable_core7=None,enable_v3=None,enable_p51=None,option_snapshots=None,r14_adr=None,enable_depth3=True):
    """Shared chronological prefix replay for SHADOW alerts. Last bar is observed open only.
    Reuse original pullback scheduler, FVG/OTE candidate detection, V38 entry stream,
    and one-position ICT scheduler without using the ICT trade's future outcome.
    """
    options=enforce_disabled_entry_types(options)
    if profile=='CORE':
        return run_session(day,g,previous,profile,prefix=True,options=options)
    d,rows=prepare_candidates(day,g,previous,profile,options)
    o,h,l,c,t,ix=d
    extra=_extra_work((day,d,previous,rows,None))
    base,audit,pos=replay(d,copy.deepcopy(sorted(rows+extra,key=lambda r:r['entry_time'])),le.CFG[2],
        make_cls(C['exit'],previous[:2] if previous else None),True,options,previous=previous,day=day)
    if pqs_context is None:pqs_context=_pqs_live_context(day)
    core7_live=CORE7_LIVE_ENABLED if enable_core7 is None else bool(enable_core7)
    v3_live=V3_FIXED_LIVE_ENABLED if enable_v3 is None else bool(enable_v3)
    p51_live=P51_ENABLED if enable_p51 is None else bool(enable_p51)
    if day not in _QUARTER_DAY_PIN:
        _QUARTER_PIN_MANIFEST.clear();_QUARTER_DAY_PIN.clear()
        _QUARTER_PIN_MANIFEST[day]=_quarter_manifest(day)
        _QUARTER_DAY_PIN[day]=_quarter_models(day)
    print_ml_configuration(day,"PAPER / PREFIX",core7_live,p51_live,v3_live,enable_depth3,bundle)
    if len(t)<32:
        actual,audit,actual_pos=_pqs_live_filter(day,d,base,audit,pos,pqs_context)
        actual,audit,actual_pos=_core7_live_filter(d,actual,audit,actual_pos,previous,core7_live)
        actual,audit,actual_pos=_v3_live_filter(d,actual,audit,actual_pos,v3_live)
        actual,audit,actual_pos=_p51_live_filter(d,actual,audit,actual_pos,previous,p51_live)
        actual,audit,actual_pos=_r14_live_filter(day,d,actual,audit,actual_pos,previous,option_snapshots,r14_adr)
        return _depth3_live_filter(d,actual,audit,actual_pos,enable_depth3)
    if bundle is None:bundle=_load_live_quality_model()
    model,lim,n=_quarter_ict_bundle(day,bundle)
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
    # Gate primary reporting only AFTER the ICT simulator has seen the original
    # shadow reservations, exits and booked PnL. No added ICT slots.
    actual,audit,actual_pos=_pqs_live_filter(day,d,base,audit,pos,pqs_context)
    actual,audit,actual_pos=_core7_live_filter(d,actual,audit,actual_pos,previous,core7_live)
    actual,audit,actual_pos=_v3_live_filter(d,actual,audit,actual_pos,v3_live)
    actual,audit,actual_pos=_p51_live_filter(d,actual,audit,actual_pos,previous,p51_live)
    actual,audit,actual_pos=_r14_live_filter(day,d,actual,audit,actual_pos,previous,option_snapshots,r14_adr,details,open_state[0] if open_state else None)
    return _depth3_live_filter(d,sorted(actual+details,key=lambda r:(r['exit_time'],r['entry_time'])),audit+entries,actual_pos or (open_state[0] if open_state else None),enable_depth3)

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
    print('Research only: ICT 2023–2025 in-sample; PQS 2023–2024 in-sample and 2025–26 rolling fits. 2026 PQS override selected retrospectively.')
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
    print('Fresh pullback sessions:',len(tasks),file=sys.stderr,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        ifutures=[]
        replay_paths=list(paths)
        if day_overlay is not None:
            for y in set(day_overlay.datetime.dt.year):
                if not any(p.stem.split('_')[1]==str(y) for p in replay_paths):
                    replay_paths.append(paths[0].parent/f'NIFTY_{y}_1min.csv')
        for p in replay_paths:
            year=p.stem.split('_')[1]
            if year not in groups:continue
            overlay=(day_overlay[day_overlay.datetime.dt.year.eq(int(year))]
                     if day_overlay is not None else None)
            if overlay is not None and overlay.empty:overlay=None
            ifutures.append(pool.submit(_ict_from_csv,p,groups[year],overlay))
        futures=[pool.submit(_prepare_combined,t) for t in tasks]
        for i,f in enumerate(as_completed(futures),1):
            day,d,rows,full=f.result();data_map[day]=d;base_map[day]=rows;details.extend(full)
            if i%25==0 or i==len(futures):print(f'Processed {i}/{len(futures)} pullback sessions',file=sys.stderr,flush=True)
        for f in ifutures:
            y,r=f.result();ict_by_year[y]=r
            print('ICT V38',y,'filled trades in selected sessions:',len(r),file=sys.stderr,flush=True)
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

def _live_day_from_workbook(day, data_dir, explicit=None):
    import calendar
    label=f'nifty_{day.year}_{calendar.month_abbr[day.month].lower()}_1min.xlsx'
    partial=None
    for path in ([Path(explicit)] if explicit else [data_dir/label, ROOT/'live/nifty_fetch'/label]):
        if not path.is_file():continue
        frame=pd.read_excel(path,sheet_name='1min',engine='openpyxl')
        frame.columns=frame.columns.astype(str).str.strip().str.lower()
        if not {'datetime',*OHLC}.issubset(frame.columns):raise ValueError(f'Workbook lacks NIFTY OHLC: {path}')
        frame=frame[['datetime',*OHLC]].copy()
        frame['datetime']=pd.to_datetime(frame.datetime,format='mixed',dayfirst=True,errors='raise')
        frame=frame[frame.datetime.dt.date==day].sort_values('datetime')
        labels=frame.datetime.dt.strftime('%H:%M').tolist()
        valid=(np.isfinite(frame[OHLC].to_numpy(float)).all()
               and (frame[OHLC]>0).all().all()
               and (frame.high>=frame[['open','low','close']].max(axis=1)).all()
               and (frame.low<=frame[['open','high','close']].min(axis=1)).all())
        if labels==EXPECTED and len(labels)==375 and valid:
            return None,None
        if labels and labels==EXPECTED[:len(labels)] and len(labels)<375 and valid:
            if partial is None:
                partial=(frame.reset_index(drop=True),path)
    return partial if partial is not None else (None,None)

def _print_live_day(day, frame, source, paths):
    sys.path.insert(0,str(ROOT))
    from live import live as adapter
    prior,_=sessions(paths)
    prior=[t for t in prior if t[0]<day.isoformat()]
    previous=None
    if prior and (pd.Timestamp(day)-pd.Timestamp(prior[-1][0])).days<=4:
        g=prior[-1][1]
        previous=(float(g.high.max()),float(g.low.min()),float(g.close.iloc[-1]))
    latest=frame.iloc[-1]
    result=adapter.decision(frame.iloc[:-1].copy(),
        {'datetime':latest.datetime,'open':float(latest.open)},previous)
    print(f'LIVE NIFTY SNAPSHOT | {day} | latest candle {latest.datetime:%H:%M} | {source}')
    for event in result.get('completed_exits',[]):
        print('ENTRY',event.get('entry_time'),event.get('side'),event.get('setup'),
              'NIFTY',event.get('entry'),'SL',event.get('sl'))
        print('EXIT',event.get('exit_time'),event.get('side'),event.get('setup'),
              'NIFTY',event.get('exit_price'),'reason',event.get('reason'))
    for event in result['actions']:
        if event['action']=='BUY_OPTION':
            print('ENTRY',event.get('entry_time'),event.get('side'),event.get('setup'),
                  'NIFTY',event.get('entry'),'SL',event.get('sl'))
    position=result.get('position')
    if position:
        row=position['row']
        print('OPEN ENTRY',row.get('entry_time'),row.get('side'),row.get('setup'),
              'NIFTY',row.get('entry'),'current SL',position.get('stop'))
    elif not result.get('completed_exits') and not result['actions']:
        print('No entries or exits yet.')
    print('Partial day: completed-candle NIFTY snapshot; final P/L is unavailable.')


# ---- Selective V3 | fixed-reservation historical replay ----
# Frozen research thresholds; no fitting or date-specific exceptions.
# Runs only in the completed historical combined CLI, AFTER PQS/CORE7.
# Original primary reservations, daily locks and ICT scheduling are unchanged.
# An original shadow exit is the end of each reservation. Actual delayed
# fills use next-bar open, and the early profit lock activates from a completed
# favourable bar. No use of a future candle to decide entry.
# This reproduces the earlier fixed-trade-window simulation, NOT a separate
# position-management engine. Do not use for live orders without validation.
V3_FIXED_BACKTEST_ENABLED = True
_V3_FIXED_CONFIG = {'bypass': [['net5', '<=', 0.821585574109975], ['overlap5', '<=', 0.4322576597165937]],
 'rules': [['reclaim:2:0', 'early', 'pos', '>=', 0.9822472482385792],
           ['signal:5:2', 'late', 'closebreak20', '>=', 6.0],
           ['cont:8:0', 'all', 'wickfrac5', '>=', 0.313277229004738],
           ['signal:8:2', 'early', 'wickfrac20', '<=', 0.19499967758615772],
           ['lock:20:5', 'early', 'upfrac10', '<=', 0.5],
           ['lock:25:10', 'late', 'ev20', '<=', 0.2202166064981988],
           ['fixed:4:0', 'early', 'volratio10', '<=', 0.8789225132040138],
           ['lock:20:10', 'early', 'struct_eff20', '<=', 0.19902912621365337],
           ['signal:2:0', 'early', 'ev5', '<=', 0.12116316639741234],
           ['cont:1:5', 'early', 'risk', '<=', 11.05],
           ['reclaim:8:0', 'late', 'lastwick', '<=', 0.0],
           ['lock:20:10', 'early', 'closebreak5', '>=', 3.0],
           ['cont:5:2', 'late', 'wickfrac20', '<=', 0.19499967758615772]]}

def _v3_fixed_features(data,row):
 o,h,l,c,t,ix=data;j=ix[row['entry_time']];s=1 if row['side']=='CE' else -1
 O=s*o[:j];H=h[:j] if s==1 else -l[:j];L=l[:j] if s==1 else -h[:j];C=s*c[:j]
 if not j:return {}
 atr=max(.01,float(np.mean((H-L)[-14:])));p=s*row['entry']
 f={'pos':(p-min(L))/max(max(H)-min(L),.01),'risk':row.get('_v3_report_risk',abs(row['entry']-row['sl'])),'lastwick':(H[-1]-max(O[-1],C[-1]))/atr}
 for w in (5,10,20):
  a,b,d,e=O[-w:],H[-w:],L[-w:],C[-w:]
  f[f'net{w}']=(e[-1]-a[0])/atr
  f[f'ev{w}']=(e[-1]-a[0])/max(np.abs(np.diff(e)).sum(),.01)
  f[f'wickfrac{w}']=np.mean((b-np.maximum(e,a))/np.maximum(b-d,.01))
  f[f'upfrac{w}']=np.mean(e>a);f[f'volratio{w}']=np.mean(b-d)/atr
  f[f'closebreak{w}']=sum(C[k]>max(H[max(0,k-3):k]) for k in range(max(3,j-w),j))
  f[f'overlap{w}']=np.mean(np.maximum(0,np.minimum(b[1:],b[:-1])-np.maximum(d[1:],d[:-1]))/np.maximum(b[1:]-d[1:],.01)) if len(b)>1 else 0
 f['struct_eff20']=abs(C[-1]-C[-20])/max(np.abs(np.diff(C[-20:])).sum(),.01) if j>=20 else 999.
 return f
def _v3_fixed_match(f,k,op,v):
 if k not in f:return False
 return f[k]<=v if op=='<=' else f[k]>=v
def _v3_fixed_action(data,row):
 if row.get('continuation_type') or not row['setup'].startswith('CORE'):return None
 f=_v3_fixed_features(data,row);early=row['entry_time']<'10:00'
 for act,scope,k,op,v in _V3_FIXED_CONFIG['rules']:
  if (scope=='early' and not early) or (scope=='late' and early):continue
  if _v3_fixed_match(f,k,op,v):
   mode,wait,threshold=act.split(':')
   if mode=='lock' and any(_v3_fixed_match(f,*rule) for rule in _V3_FIXED_CONFIG['bypass']):return None
   return mode,int(wait),int(threshold)
 return None


def _v3_fixed_trade(data, row):
    """Return (reported trade or None, rule). Keep original shadow reservation."""
    if row.get('continuation_type') or not row['setup'].startswith('CORE'):
        return row, None
    # The frozen research was calibrated on the two-decimal terminal report.
    probe=dict(row, entry=float(f"{row['entry']:.2f}"), sl=float(f"{row['sl']:.2f}"),
               _v3_report_risk=float(f"{abs(row['entry']-row['sl']):.2f}"))
    act=_v3_fixed_action(data,probe)
    if act is None:
        return row, None
    mode,wait,th=act
    o,h,l,c,t,ix=data
    sign=1 if row['side']=='CE' else -1
    k,end=ix[row['entry_time']],ix[row['exit_time']]
    p=sign*probe['entry']; sl=sign*probe['sl']
    xp=sign*float(f"{row['exit_price']:.2f}")
    O=sign*o; C=sign*c
    H=h if sign==1 else -l; L=l if sign==1 else -h
    label=f'V3_{mode.upper()}_{wait}_{th}'
    def result(entry_idx,exit_idx,entry_px,exit_px,mfe,reason):
        # At an intrabar exit, the rest of the exit candle is not observed.
        lows=L[entry_idx:exit_idx]
        adverse=min(float(lows.min()),exit_px) if len(lows) else min(entry_px,exit_px)
        new=dict(row,entry_time=t[entry_idx],entry=float(sign*entry_px),
                 exit_time=t[exit_idx],exit_price=float(sign*exit_px),
                 net=float(exit_px-entry_px-2),mfe=float(mfe),
                 mae=max(0.,float(entry_px-adverse)),risk=abs(float(sign*entry_px-row['sl'])),
                 mfe_before_original_sl=float(mfe),reason=reason,
                 v3_rule=label,v3_shadow_entry=row['entry_time'],v3_shadow_exit=row['exit_time'])
        if row.get('A',0)>0:new['risk_A']=new['risk']/row['A']
        return new
    if mode=='lock':
        peak=0.
        for j in range(k,end):
            if peak>=wait and L[j]-p<=th:
                px=min(p+th,O[j])
                return result(k,j,p,px,max(peak,O[j]-p),'V3_PROFIT_LOCK'),label
            peak=max(peak,H[j]-p)
        return row,None
    # Last original exit bar is not eligible for confirmation or new fill.
    for j in range(k,min(k+wait,end-1)):
        if L[j]<=sl:break
        if mode=='cont':ok=C[j]>=p+th
        elif mode=='signal':ok=C[j]>=H[k-1]+th
        elif mode=='reclaim':ok=j>k and min(L[k:j])<=p-th and C[j]>=p
        elif mode=='fixed':ok=j==k+wait-1
        else:raise ValueError('Unknown V3 action '+mode)
        if not ok:continue
        en=O[j+1]
        if en<=sl:break
        mfe=max(0.,float(max(H[j+1:end])-en),xp-en)
        return result(j+1,end,en,xp,mfe,row['reason']),label
    return None,label


def _v3_fixed_report_filter(actual, details, data_map, days):
    """Modify filled-trade reporting only; never change the reservation stream."""
    changed={}; kept=[]; stats={}
    for row in details:
        day=row['date']
        if day not in days:
            kept.append(row);continue
        new,rule=_v3_fixed_trade(data_map[day],row)
        key=(day,*_pqs_key(row))
        if rule:
            if key in changed:raise RuntimeError('Duplicate V3 trade key: '+str(key))
            changed[key]=new
            g=stats.setdefault(rule,[0,0,0,0,0.])
            old=float(row['net']); pnl=float(new['net']) if new is not None else 0.
            g[0]+=1;g[1]+=int(old<0 and new is None)
            g[2]+=int(old<0 and pnl>0)
            g[3]+=int(old>0 and pnl<=0);g[4]+=pnl-old
        if new is not None:kept.append(new)
    output={}; matched=set()
    for day,rows in actual.items():
        lst=[]
        for r in rows:
            key=(day,*r[:3])
            if key not in changed:
                lst.append(r);continue
            matched.add(key);new=changed[key]
            if new is None:continue
            lst.append((new['entry_time'],new['side'],r[2],float(new['net']),
                        float(new['mfe']),new['exit_time'],
                        float(new['mfe_before_original_sl'])))
        output[day]=lst
    if matched!=set(changed):
        raise RuntimeError('V3 summary/detail mismatch: refusing inconsistent report')
    print('SELECTIVE V3 | ON | fixed original reservations | historical only',flush=True)
    print('V3 modified or skipped:',len(changed),'Skipped:',sum(x is None for x in changed.values()),
          'Original losses skipped:',sum(x[1] for x in stats.values()),
          'Losses converted:',sum(x[2] for x in stats.values()),
          'Original winners sacrificed:',sum(x[3] for x in stats.values()),
          'Net delta:',round(sum(x[4] for x in stats.values()),2),flush=True)
    for rule,g in sorted(stats.items()):
        print(rule,'Affected:',g[0],'L skipped:',g[1],'L to W:',g[2],
              'W sacrificed:',g[3],'PnL delta:',round(g[4],2),flush=True)
    return output,kept

# ---- End Selective V3 ----

# ---- Selective V3 | causal live shadow-reservation adapter ----
# Live and historical paths share the frozen entry features / thresholds only.
# Unlike the historical overlay, live cannot see the original future exit bar.
V3_FIXED_LIVE_ENABLED = True


def _v3_live_transform(d, row, state=None):
    """Return (trade, open state, actual entry row, V3 action).

    Replay only completed candles plus the observed/estimated current open.
    Shadow scheduler, PQS, ICT and daily locks remain unchanged. A shadow
    exit at an open cancels a pending fill; an intrabar exit can close a
    real delayed fill on that same bar (not knowable at the open).
    """
    o,h,l,c,t,ix=d
    probe=dict(row,entry=float(f"{row['entry']:.2f}"),sl=float(f"{row['sl']:.2f}"),
               _v3_report_risk=float(f"{abs(row['entry']-row['sl']):.2f}"))
    act=_v3_fixed_action(d,probe)
    if act is None:
        return (row if state is None else None),state,row,None
    mode,wait,th=act
    label=f'V3_{mode.upper()}_{wait}_{th}'
    s=1 if row['side']=='CE' else -1
    k=ix[row['entry_time']]; now=len(t)-1
    end=ix[row['exit_time']] if state is None else now
    O=s*o; C=s*c; H=h if s==1 else -l; L=l if s==1 else -h
    p=s*probe['entry']; sl=s*probe['sl']; en=p; fill=k
    xp=s*float(row['exit_price']) if state is None else None
    # An exit at the opening print is already known before placing a new order.
    exit_at_open=state is None and abs(xp-O[end])<=E
    if mode!='lock':
        fill=None
        # Only completed confirmation bars; do not inspect the current bar.
        for j in range(k,min(k+wait,end)):
            if L[j]<=sl:break
            if mode=='cont':ok=C[j]>=p+th
            elif mode=='signal':ok=C[j]>=H[k-1]+th
            elif mode=='reclaim':ok=j>k and min(L[k:j])<=p-th and C[j]>=p
            elif mode=='fixed':ok=j==k+wait-1
            else:raise ValueError('Unknown V3 action '+mode)
            if not ok:continue
            f=j+1
            if O[f]<=sl or t[f]>'14:30' or (exit_at_open and f==end):break
            fill=f;en=float(O[f]);break
        if fill is None:return None,None,None,label
    else:
        # Immediate lock-mode entries keep the original entry price exactly.
        en=s*float(row['entry'])
    actual=dict(row,entry_time=t[fill],entry=float(s*en),v3_rule=label,
                v3_shadow_entry=row['entry_time'])
    # Do not expose shadow outcome fields in an active entry audit.
    entry_row={key:value for key,value in actual.items() if key not in
               ('exit_time','exit_price','net','reason','mfe','mae','mfe_before_original_sl','_extension_state')}
    actual['risk']=abs(actual['entry']-actual['sl'])
    if actual.get('A',0)>0:actual['risk_A']=actual['risk']/actual['A']
    def excursions(idx,px=None):
        fav=H[fill:idx];adv=L[fill:idx]
        peak=max(0.,float(max(fav)-en)) if len(fav) else 0.
        mae=max(0.,float(en-min(adv))) if len(adv) else 0.
        if px is not None:peak=max(peak,px-en);mae=max(mae,en-px)
        return peak,mae
    def closed(idx,px,reason):
        peak,mae=excursions(idx,px)
        return dict(actual,exit_time=t[idx],exit_price=float(s*px),reason=reason,
                    net=round(float(px-en-2),2),mfe=round(peak,2),mae=round(mae,2),
                    mfe_before_original_sl=round(peak,2))
    if mode=='lock':
        peak=0.
        for j in range(k,end+1):
            if j==end and exit_at_open:break
            if peak>=wait:
                level=p+th
                adverse=O[j] if j==now else L[j]
                if adverse<=level:
                    px=min(level,O[j])
                    # A tighter original stop/exit wins if both could trigger.
                    if state is None and j==end and xp>px:break
                    return closed(j,px,'V3_PROFIT_LOCK'),None,entry_row,label
            if j<now:peak=max(peak,float(H[j]-p))
        if state is None:return row,None,entry_row,label
        updated=dict(state,row=entry_row)
        if peak>=wait and p+th>s*float(state['stop']):
            updated.update(stop=float(s*(p+th)),stop_reason='V3_PROFIT_LOCK')
        return None,updated,entry_row,label
    if state is None:
        return closed(end,xp,row['reason']),None,entry_row,label
    peak,mae=excursions(now,float(O[now]))
    updated=dict(state,row=entry_row,peak=peak,mae=mae)
    return None,updated,entry_row,label


def _v3_live_filter(d,base,audit,pos,enabled):
    """Replace original entry identities with actual delayed identities.

    The broker-facing audit never emits an ENTER for a waiting virtual trade;
    completed exits and the active stop use the same delayed identity.
    """
    if not enabled:return base,audit,pos
    output=[];replace={};actual_pos=pos
    for row in base:
        tr,_,entry,rule=_v3_live_transform(d,row)
        if rule:replace[_pqs_key(row)]=(entry,rule)
        if tr is not None:output.append(tr)
    if pos:
        row=pos['row']
        tr,actual_pos,entry,rule=_v3_live_transform(d,row,pos)
        if rule:replace[_pqs_key(row)]=(entry,rule)
        if tr is not None:output.append(tr)
    result=[]
    for row in audit:
        hit=replace.get(_pqs_key(row)) if row.get('decision') in ('ENTER','SWITCH') else None
        if hit is None:result.append(row);continue
        entry,rule=hit
        if entry is None or entry['entry_time']!=row['entry_time']:
            result.append(dict(row,decision='VIRTUAL_V3_WAIT',v3_rule=rule))
        if entry is not None:
            result.append({**row,**entry,'decision':row['decision'] if entry['entry_time']==row['entry_time'] else 'ENTER','v3_rule':rule})
    return output,result,actual_pos

# ---- End causal live Selective V3 ----


# ---- P51 | causal post-entry protection, fixed reservation schedule ----
# Applied only to actual primary trades after PQS/CORE7/V3. ICT and retry
# scheduling, entry identities, and shadow-booked outcomes remain untouched.
P51_ENABLED = True

def _p51_transform(d,row,previous=None,state=None):
    """Return (closed row, active state); never read an incomplete candle's HLC."""
    setup=str(row.get('continuation_type') or row['setup'])
    if setup.startswith(('ICT','Re-entry')):
        return (row if state is None else None),state
    o,h,l,c,t,ix=d
    k=ix[row['entry_time']]
    end=ix[row['exit_time']] if state is None else len(t)-1
    s=1 if row['side']=='CE' else -1
    entry=round(float(row['entry']),2)
    risk=round(float(row.get('risk',abs(row['entry']-row['sl']))),2)
    if risk<=0 or end<k:return (row if state is None else None),state
    O=s*(o-entry); C=s*(c-entry)
    H=(h if s==1 else -l)-s*entry
    L=(l if s==1 else -h)-s*entry
    core=setup.startswith('CORE')
    before=t[k]<'10:00'
    level=None
    if before and previous is not None:
        level=s*(float(previous[0 if s==1 else 1])-entry)
        if not 8<=level<=100:level=None
    if not before and k>=5:
        level=float(max(H[:5]))
        if not 8<=level<=15:level=None
    floor=None; label=None; peak=0.; prior_mae=0.; crossings=0
    first=None; first_mae=0.; early_seen=False; recovery_seen=False; key_seen=False
    def tighten(value,reason):
        nonlocal floor,label
        if floor is None or value>floor:
            floor=float(value);label=reason
    def closed(j,px):
        mf=max(0.,float(max(H[k:j],default=0.)),px)
        ma=max(0.,float(-min(L[k:j],default=0.)),-px)
        return dict(row,exit_time=t[j],exit_price=round(s*(s*entry+px),2),
                    net=round(px-2,2),reason=label,mfe=round(mf,2),
                    mae=round(ma,2),mfe_before_original_sl=round(mf,2))
    for j in range(k,end+1):
        if floor is not None:
            # Completed baseline stop exit: use the new floor only when it
            # precedes the baseline stop level. Other baseline exits take precedence.
            eligible=(state is not None or j<end or
                      (row['reason'] in ('SL','TRAIL','TRAIL_GAP','V3_PROFIT_LOCK')
                       and floor>s*(float(row['exit_price'])-entry)))
            adverse=O[j] if state is not None and j==end else L[j]
            if eligible and adverse<=floor:
                return closed(j,float(min(O[j],floor))),None
        if j==end:break
        peak=max(peak,float(H[j]))
        if j>k and ((C[j]>0 and C[j-1]<0) or (C[j]<0 and C[j-1]>0)):
            crossings+=1
        if first is None and C[j]>=8:
            first=j-k;first_mae=prior_mae
        if core and not early_seen and 3<=j-k+1<=5:
            atr=max(.01,float(np.mean((H-L)[max(0,j-10):j])))
            body=O[j]-C[j]
            if C[j]<=-.25*risk and peak<.75*risk and body>=.75*max(H[j]-L[j],.01) and body>=atr:
                early_seen=True
                candidate=float(L[j]-.1*atr)
                if candidate>-risk+.05:tighten(candidate,'P51_CORE_FAILURE')
        if (not core and not recovery_seen and first is not None and first>=10
            and first_mae>=.35*risk and crossings>=2 and peak-C[j]>=.25*peak and C[j]>=5.05):
            recovery_seen=True;tighten(5.,'P51_RECOVERY_LOCK')
        if not key_seen and level is not None and C[j]<=level-.05:
            if before and H[j]>=level and C[j]>=15.05:
                key_seen=True;tighten(15.,'P51_PRIOR_DAY_LOCK')
            elif not before and H[j]>=level+2 and C[j]>=10.05:
                key_seen=True;tighten(10.,'P51_OPENING5_LOCK')
        prior_mae=max(prior_mae,float(-L[j]))
    if state is None:return row,None
    if floor is None:return None,state
    absolute=entry+s*floor
    if s*absolute>s*float(state['stop']):
        return None,dict(state,stop=float(absolute),stop_reason=label)
    return None,state


def _p51_live_filter(d,base,audit,pos,previous,enabled=True):
    if not enabled:return base,audit,pos
    output=[_p51_transform(d,row,previous)[0] for row in base]
    if pos:
        tr,pos=_p51_transform(d,pos['row'],previous,pos)
        if tr is not None:output.append(tr)
    return output,audit,pos


def _p51_report_filter(actual,details,data_map,previous_map,days):
    kept=[];changed={};stats=[0,0,0,0,0.]
    for row in details:
        day=row['date']
        new=_p51_transform(data_map[day],row,previous_map.get(day))[0] if day in days else row
        kept.append(new)
        if new is row:continue
        key=(day,*_pqs_key(row))
        if key in changed:raise RuntimeError('Duplicate P51 trade key: '+str(key))
        changed[key]=new
        old=float(row['net']);pnl=float(new['net'])
        stats[0]+=int(old<0 and pnl>old+.005)
        stats[1]+=int(old<0 and pnl>0)
        stats[2]+=int(old>0 and pnl<=0)
        stats[3]+=int(old>0 and pnl<old-.005)
        stats[4]+=pnl-old
    matched=set();output={}
    for day,rows in actual.items():
        output[day]=[]
        for r in rows:
            key=(day,*r[:3]);new=changed.get(key)
            if new is None:output[day].append(r);continue
            if key in matched:raise RuntimeError('Duplicate P51 summary key: '+str(key))
            matched.add(key)
            output[day].append((r[0],r[1],r[2],float(new['net']),float(new['mfe']),
                                new['exit_time'],float(new['mfe_before_original_sl'])))
    if matched!=set(changed):raise RuntimeError('P51 summary/detail mismatch')
    print('P51 | ON | fixed original reservations | losses improved:',stats[0],
          'L to W:',stats[1],'W to L:',stats[2],'W reduced:',stats[3],
          'PnL delta:',round(stats[4],2),flush=True)
    return output,kept

# ---- End P51 ----


# ---- R1-R4 | shared completed-minute profit protection (experimental) ----
# Fixed original scheduling, no signal/entry changes, no ICT or retry changes.
# All four enabled; R3 is premium-only and needs same-expiry, same-strike CE/PE.
# Runtime monitor appends mode-separated CSVs under data/premium.
# Historical access: NIFTY_OPTION_DB_DIR or NIFTY_PREMIUM_REPLAY_MODE.
EXIT_R1_ENABLED=True
EXIT_R2_ENABLED=True
EXIT_R3_ENABLED=True
EXIT_R4_ENABLED=True
EXIT_X1_ENABLED=True   # +180 structural ratchet
EXIT_X2_ENABLED=True   # +110 three-state extension
EXIT_X3_ENABLED=True   # peak wick exhaustion
EXIT_X4_ENABLED=True   # CORE failed recovery
EXIT_X5_ENABLED=True   # opening range sweep
EXIT_X6_ENABLED=True   # frozen HGB profit lock

_R14_ADR_CACHE={}
_R14_WARNED=set()

def _r14_warn(message):
    if message not in _R14_WARNED:
        _R14_WARNED.add(message)
        print('R1-R4 | '+message,file=sys.stderr,flush=True)

def _r14_adr_context(tasks):
    hist=[];ctx={}
    for day,g,_ in sorted(tasks,key=lambda z:z[0]):
        ctx[day]=float(np.median(hist[-15:])) if hist else float('nan')
        hist.append(float(g.high.max()-g.low.min()))
    return ctx

def _r14_live_adr(day):
    if day not in _R14_ADR_CACHE:
        paths=[ROOT/'data'/f'NIFTY_{y}_1min.csv' for y in (int(day[:4])-1,int(day[:4]))]
        paths=[p for p in paths if p.is_file()]
        if not paths:return float('nan')
        tasks,_=sessions(paths)
        prior=[(d,g,p) for d,g,p in tasks if d<day]
        if not prior:return float('nan')
        _R14_ADR_CACHE[day]=float(np.median([g.high.max()-g.low.min() for _,g,_ in prior[-15:]]))
    return _R14_ADR_CACHE[day]

def _r14_option_files(day):
    import re
    explicit=os.environ.get('NIFTY_OPTION_DB_FILE','')
    if explicit:return [Path(explicit)] if Path(explicit).is_file() else []
    dirs=[Path(x) for x in os.environ.get('NIFTY_OPTION_DB_DIR','').split(os.pathsep) if x]
    if not dirs:
        # Default layout: myscripts/OptionsGreeksEngine_2/oidata/YYYY/db.
        # Search only expected sibling folders and the local data directory.
        dirs=[ROOT/'data'/'option_greeks']
        for parent in (ROOT,*ROOT.parents):
            dirs.append(parent/'OptionsGreeksEngine_2'/'oidata'/day[:4]/'db')
        if os.name=='nt':
            dirs.append(Path(r'C:\Users\Vidya sagar\OneDrive\Desktop\myscripts\OptionsGreeksEngine_2\oidata')/day[:4]/'db')
    paths=set()
    for folder in dirs:
        if folder.is_file():paths.add(folder);continue
        if not folder.is_dir():continue
        for f in folder.rglob('*.db'):
            stamp=re.search(r'(20\d\d)[_-](\d\d)[_-](\d\d)',f.stem)
            if stamp:
                try:
                    diff=(pd.Timestamp('-'.join(stamp.groups()))-pd.Timestamp(day)).days
                    # Historical expiry-named DBs can contain earlier sessions.
                    if f.stem.startswith('oi_live_'):
                        if not -1<=diff<=2:continue
                    elif not -1<=diff<=14:continue
                except ValueError:continue
            paths.add(f)
    return sorted(paths)

def _r14_premium_directory():
    return Path(os.environ.get('NIFTY_PREMIUM_DIR') or ROOT/'data'/'premium')

def _r14_identity(row):
    return '|'.join(str(row.get(k,'')) for k in ('date','entry_time','side','setup'))

def _r14_load_recorded_premium(day,d,mode,prefix):
    """One CSV per calendar day/mode; never merge quotes belonging to two trades.
    Only last samples within 20 seconds of a completed minute are accepted.
    Raw receipt timestamps are not exchange execution timestamps.
    """
    # Live uses the requested daily filename. Paper stays separate; accept
    # the earlier _live suffix if it already exists.
    path=_r14_premium_directory()/(f'NIFTY_{day}.csv' if mode=='live' else f'NIFTY_{day}_paper.csv')
    if mode=='live' and not path.is_file():path=_r14_premium_directory()/f'NIFTY_{day}_live.csv'
    if not path.is_file():return {}
    try:
        q=pd.read_csv(path,dtype={'trade_id':str,'expiry':str,'ce_id':str,'pe_id':str,'mode':str})
        q=q[q['mode']==mode].copy()
        q['ts']=pd.to_datetime(q['quote_received_at'],errors='coerce',utc=True).dt.tz_convert('Asia/Kolkata')
        q=q[q.ts.notna() & (q.ts.dt.strftime('%Y-%m-%d')==day) & (q.ts.dt.second>=40)]
        q['minute']=q.ts.dt.strftime('%H:%M')
        if prefix:q=q[q.minute<d[4][-1]]
        q=q[q.minute.isin(d[5])]
        for name in ('ce_ltp','pe_ltp','strike'):q[name]=pd.to_numeric(q[name],errors='coerce')
        q=q[np.isfinite(q[['ce_ltp','pe_ltp','strike']]).all(axis=1)&(q.ce_ltp>0)&(q.pe_ltp>0)&(q.strike>0)]
        groups={};contracts={}
        for identity,g in q.groupby('trade_id'):
            # Reject a trade rather than splice different contracts together.
            if len(g[['expiry','strike','ce_id','pe_id']].drop_duplicates())!=1:continue
            g=g.sort_values('ts').drop_duplicates('minute',keep='last')
            groups[str(identity)]={r.minute:(float(r.ce_ltp),float(r.pe_ltp)) for r in g.itertuples()}
            first=g.iloc[0];contracts[str(identity)]={'strike':float(first.strike),'expiry':str(first.expiry),'ce_id':str(first.ce_id),'pe_id':str(first.pe_id)}
        return {'trades':groups,'contracts':contracts}
    except (OSError,ValueError,KeyError,TypeError,pd.errors.ParserError) as exc:
        _r14_warn('R3 premium CSV unavailable: '+type(exc).__name__)
        return {}

def _r14_load_options(day,d,prefix=False):
    """Premium-only R3. Live/paper use their own append-only CSV exclusively.
    Historical runs can select recorded mode or read only CE/PE prices from
    existing historical SQLite. No OI, Delta, Gamma or IV fields are requested.
    """
    import sqlite3
    if not EXIT_R3_ENABLED:return {}
    mode=os.environ.get('NIFTY_PREMIUM_MODE' if prefix else 'NIFTY_PREMIUM_REPLAY_MODE','').lower()
    # Live/paper prefix is intentionally isolated from historical archives.
    # Full backtests automatically prefer recorded live data. Paper data can be
    # selected via NIFTY_PREMIUM_REPLAY_MODE=paper. No same-trade source splicing.
    if prefix and mode in ('live','paper'):
        return _r14_load_recorded_premium(day,d,mode,True)
    recorded=_r14_load_recorded_premium(day,d,mode if mode in ('live','paper') else 'live',prefix)
    paths=_r14_option_files(day)
    if not paths:
        _r14_warn('R3 historical premiums unavailable; set NIFTY_OPTION_DB_DIR or NIFTY_PREMIUM_REPLAY_MODE.')
        return recorded
    end=d[4][-1] if prefix else '15:30';frames=[]
    for p in paths:
        try:
            with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True,timeout=.5) as con:
                q=pd.read_sql_query('SELECT timestamp,strike,expiry,call_price,put_price FROM oi_snapshots WHERE timestamp>=? AND timestamp<?',con,params=(day+' 09:15:00',day+' '+end+':00'))
            if len(q):frames.append(q)
        except (sqlite3.Error,pd.errors.DatabaseError,OSError) as exc:
            _r14_warn('R3 historical premium reader: '+p.name+' ('+type(exc).__name__+')')
    if not frames:return recorded
    q=pd.concat(frames,ignore_index=True);q['ts']=pd.to_datetime(q.timestamp,errors='coerce')
    if q.ts.dt.tz is not None:q['ts']=q.ts.dt.tz_convert('Asia/Kolkata').dt.tz_localize(None)
    q=q[q.ts.notna() & q.ts.eq(q.ts.dt.floor('min'))]
    q=q[(q.expiry.astype(str)>=day)&(q.call_price>0)&(q.put_price>0)]
    archive={}
    for ts,g in q.groupby('ts',sort=True):
        tt=ts.strftime('%H:%M')
        if tt not in d[5] or (prefix and tt>=end):continue
        archive[tt]={(str(r.expiry),float(r.strike)):(float(r.call_price),float(r.put_price)) for r in g.itertuples()}
    return {**recorded,'archive':archive}

def _r14_option_arrays(snapshots,t,k,end,row,metadata=None):
    """Return CE/PE closing observations; no pre-entry or different-trade data."""
    a=np.full((len(t),2),np.nan)
    if _r14_identity(row) in snapshots.get('trades',{}):
        records=snapshots['trades'][_r14_identity(row)]
        if metadata is not None:metadata.update(snapshots.get('contracts',{}).get(_r14_identity(row),{}))
        for j in range(k,end):
            if t[j] in records:a[j]=records[t[j]]
    else:
        archive=snapshots.get('archive',{})
        # Historical archive uses the same nominal ATM +/-100 selection as the
        # existing broker; exact traded strikes are available only in live/paper CSV.
        # Contract selected from the first available minute after entry, then fixed.
        target=round(float(row['entry'])/50)*50+(100 if row['side']=='CE' else -100)
        contract=None
        for j in range(k,end):
            records=archive.get(t[j],{})
            if contract is None and records:
                expiry=min(x[0] for x in records)
                key=(expiry,float(target))
                if key in records:
                    contract=key
                    if metadata is not None:metadata.update(expiry=contract[0],strike=contract[1])
            if contract in records:a[j]=records[contract]
    return a if np.isfinite(a).all(axis=1).any() else None

# Frozen numerical model; no order history or external model dependency.
_X6_BLOB = 'c-p0%S#l*wZbkQ^Zx+oR@KIYS>rbshroHPPyd;wYoD4Eb>K0Y`k}tv?GcGRv{ontxV*XDp|MlPHiJ#j)rN8-k{r&mxXFNVr|NLC*%g_3}zxjFo{khuT&li2(UVa{Lex84S=JWRQd+g0;^gRCZ@7tT7$KRiM9)J0~{%(8u+28!UUw&@!Jg-0V@Bi=V-+%vU&$j*VKUTZ`?Z4%@Jk|A7^oO(8Irr|v)~<6r=?|Xlsr={Z-+#)px6+%f-fh_I!@K^Nzx()~st=Xty4=S$ANr(ziLVcz(TA>opSM}so^|gwrlnsuN8f9VHJbi+G(UXZeyZ)cTU&ee?X&G=^{Kvo8NaBOU8^tWX+Hg)KhINETiw>OxqZ(&uckk5yHxkyS1F}s@1}S5zJ|}f_Lyz``rU>VJ+AJ1@72umm$SaBPkmsl*1exjl9y|}y#6!o^SkM<w=$|O&CA%I-_4$NS7n$4rIgW3Z?N@|vC1yGYoE2Psb5>4{HeWOkff@(F35ZFY1xStE3*w9cCn$WvNCR6QEx+sum92qhh;a^$F8H-T_x##+x+zn_1Yv{b4nZ<@|E9EY5MC$!XRPq_uj4O0(#L^>sY0$$rb5OP`z$?uU7R)`)NMc^7rcX2m0{e8{+h5_tvND^Zb+wwGFR&!&;i|e#{$Urr#h<TvZRKm&jhB%V5o+hmlN`dPT})Nz8WT8<)3MGbyWGdLlLHHfNc2-MWbyH!fwUgKJIRLSMFPll(6oowVt~J@ALkny+5;gfkW0KC2XD`>H->**_KC$G7R}^!$65ra#h|j`n2hX+7(CrQlT>Uf1IROi%bC?7oT~txuDhme~)Qtee%FEd5XMGE$AGeaaFvU71UiZpf0<Z|D_y<T8DDb`4e5tm-<s4tb_a(j@oA!L7Y*SxeuvdNH#u?_)BWX16?Mt$O^hlWpvhNt0w~%7Ro~`LeCo_*R_c()A8g4yeo9PS2#NtyLv!tE^t@F7vn2WU}s(re&qhE)(~?Fk$a&ldYZ-rs3%c>+daj+3vapxt!d()*{m-N4e%``;$fdfh-mI0=Zi($(*%jmr!NKJNBc=CwKYU3$moRW6Q_r^Gh1Ba#<>C$ot7~OD|+mZiOgCenA%`A(4((%U(k|tVh;cN=2_&raBbS*^a<QDxQaQ%_O0Qvgrf9)^BA=g1DD7TTWF+vHJyK@+~1Cc2N9U<;c=AmL|wz%V;XXQFM?Blk~nSj9L+m=wmmeNvEM-WfILkXC_RXzckbbCPZ<{1zBp?O*DGT2lu+N_bf|ROS(h6A*;CkmMm4>QZd~KzM^Jt(Yu_;>P-Q7xnh+hNeb6>WD=+T_~TEaBuhSqf-C*?rda#eqNHz=k?y;#77qK0C`rWeaFSzP#ZHe{>YylQ%T5f%bh#)gX74h=I=w<red7}J$3@RO<W^^dnxDR|J}WDck*^BMT`Ksvh4xoIYdquITaellYiwd<t2Mm@+{_3sS4^V%YhBPydmqX^Cl<D~?D-XpD;QLIDw8E!enlB%@jD@+63D7IOm(3v`Wm=$WoxbdJk5N3nVwG)<N7A)R#SlO7X-;<LSzpWL@3ZLE%$I;*1qc<6tBy#ubE3y!#?z;#8a;@?#YtLNy_BtC3R^txr()hf@2-H^2(~f^@1=d9wpAz>*%7CoMh5Oz^{C^ndD>nydzCYr}~h+?=EwnzJjEzD5O#-r8IB8NRynHGJuI;SMJ(ANRwP8lBPsjo;r=a$$4GTxxTk5<+gPSHmcs^S)rkX))jNgBKQ93CCn9C4ji@RFX3AnxRlcDp&;4yu+^U<>VD^$<wXiHDzzI=gS?84OVOu%gZ%v+hoBr+A&f$9Nu$0weQpWBs8#Y+je^q!`6)6p#DQBGoK!iDE)>s@WxIzep5DQpT91GI?wKnIuIbJdQRdNsj&KpY6us0|p1Xf9o)SJiqSRpc=Kz8O(gEv>NVpXrI94sBv(={LR6e^?!LSd~X_Wn>y`9`@=eACtpw!o^9FE<pGY}>z=&tBPqp*~{hFqkPvg&mE?)LpX%b1rYe`&60x2A7VbtLloGN=_7bqpdeXxMUT>c(+Sg_1k-nzB}%)KE{R0A{0M?b+<3ibY_%^uadd3`;6M1R8iF<ymXb+HS~?bh<1KK}n@q_S}QZ8yJwHXBw9zNasO)PaYOa*GDQsMxG*Zz`QD}wmTvucP{I-mPgRKv)71Hmfm&iGp$^(6#DFxHSARHxZaUpg|1a8nqEfHnf=645Ji#jJ4K{4DV2G0%H#6sdg48PFQ2k``up-DIs$!Rde3E}&jfvwV)98qb;=S4NuYijo~D>Ga8xXGAyU`<xyJVc0i6m}<oi0BJoZSQyGPwb-gK2nq_2o4msW_=6!XoV20}>0(CI5`r6Qo8OS>hZokLMXLax@Ur*FbbwjxuGOB)wNw8tYVh?3`CC(n)%kNO7{ID*Ok%nkDX(m<~v4*hBTb@LQT6eKDMBOc5>q*)|73KZx56x07iH0urxk|k3(RI_vG$}gv0a}xWRA0<<7q7Y?=9F(;9U-cxC39Hle-fPxdS4!d7be;NTRx`IH?<~#MgKbiWa^*&4oD?xDSSwSh`bs^?o{ID_V#Mk)oENUNbIz2Z@l&(rQFEb0Csk86K_dR~Y&e~Nl)8-l_a8aUf8Qvxto|-aA9%Cg?PF_D237x51i{v4EA7t;iFiPz1N7JAY?clT^Gfc;*C|DNr^|)|)4vS&+viSQjnWV)hkk_)K~}4duk6v+ub{7ym6St}bMTs#fHz`6TTZXILfzW)Tyl3rmE@7q+7G4ps9;Hqh^qA0(<;Rt6ai~=0Uk>9+czjW0U1q&)QW#r*43f9IVFIcw;o5<Q!n}~|JI2Or4sVl<6}P|qAA&Er9sO|>MS>QKpD?e$c1YB{v}93cosPqIp(ZXG*>rzQ$;ZnNz|2#P;3xEx#UwSFO5%o*AWiML(1sRZ)(6_zl0+HE)O}V!cy1DTA+I<#2;N*2xaFh7g6bm7#3Agre&q&=#%R0UD}|dNjggJ%%IoOL+qN&htBj<B^ybR^zx=7eF-VG3^QG9y-I)NmY;M$R!gQ&$&;*Fjv7#CEy<A?&@UQe%^N50sDVN|g$`V1^3bv+@|iM&m43;(cJz}wm3=4*I>yLPUWZ7OrR+(b^VkHD<DAcH(QG$51b?ao?+!k)-l^zuC^~9+{|<#KAwF^pcW&89v}w1<c<ijsuXB+Q>#O7{N#gQbuCkqj;+BMOriM;-Un*^tXw~e7sV)jn^h=Z%lgsbSR#RbFfp$@nIM+*yMX?tS+lkEeIv?6~bBwLykiyD9TIz6Q0bA{p_PI>S-Zw5;IhR5osYb-)StmrA0K7nIK@)WU{*ogblLeG+Q1seqn|aA3844)Nl;5!;Z{Ayhn#soGRU&yZJ%(a)o~PZ=<U;PaWDalyy=I#1#98v0$dfMh(j8;emO{6Mu9v)=>YMa}qHG-JukRR?PmeBzPPXP5zv6>U$yhE_$6N2*v4m2Y)*RF6iKpFPg(DWVO!?|P^IKNpWF>sLo~+N2izeZwLM4TJ=N{enx2)V=qGFA1l+v**WRXD**pH;H*lU^V%S-M}zK^iQ2?$EA$fZ!kE`(ncK<?bKa%Q@+PLwh8CW!9VXnvLmPS%ZUR#Lo_&13d;k(L?15II-EDa+SfiAa9WG6Yg-g><t2D=(K~JqP}>G=1h+$+>dT-suHw`i(2?iWj<d1pW9KIh-pu4HBvi=}kDy92F*Oq;$9GC?sQYP`m&Bs+H_Er^_Vcl;&_zgOKd$V~h5PjMJUFmU2)GToUEp^K_l=Fqpki{`LFx0c-@G6(mhBay)5&&6H=hDh=CmmHpBc8FwW8AUUmh&6!Zsh#q<+C|h@K$dJ@c3Pe3Hdx=4*8F&HZupWure3m9nN^)aQ-{FtnRXw-#MdAEz3cLEDo2!^c$u00i=Qi)$JGX=xr~j0d#sH8g3vyCDsuY||?ErvCVDz|3o&95N46_K9Y>@*Vf*aW;vUFuXy3HH1B(t*$5C|Y%mQ_&X*=2romnBeO>xwMNuIcG9?Nbt%<`N~$hcXStg^I5vDDC&cG--CxO4fhyRM~6j(G3CaV9=IbktY4CxS}cT%~}f4Esz-RCeK1cpw@mvnx>9|dSCYm_Ab2)Nknh@s}AS}bX$9}j%$;lo3t~FBBBrS1b|#`0B8y)o@1}JQ3RCl(37<rLBA;@H}7HXO5QS@3Kxy6mlpTxcBx;h*8}FObRm!fpMLFlUbqiEeCK|>{?9+<hIyKfKJ-<2#FEzlCAbaH?Ox!&F9=j6^fQEtqHVVW&JaihWs@ogHvNu3$sks~t+X;yAjt&!t-rV@RW)k&-^)`~%C&j`2$f{m34JB?rocZJ5UV@#L?xW2c2Sg@0Cec<4PduR|94WsxYS`K%xTn7C)#_kP`<eXDi9;UF~66mv82(8JQZ0fLa<aVET9^apanSeiodJMNF?ucc<2x2&Vqu7frO@^(B}<#8gd0r6eo$=`BfD3g#v7m&FPoy6Pb0DeWEHa8<1;72dpva0u113zZWN6`2@I1l(SRwq!%OtmbKKk4!<T&`Yzz~PPL(I&-+<5aC3?}wxR~>`;I*6&nh;mV=ZgiZk0?Z`itKByyEY42_3JZxKUcy4(Zs^BN@1@1{C{_ztc@N1B5Y}o+y0>Drfq;BfR^*CQg;qO@B;BxaQVLe<Y<q5V{<$w;ST56EjfUB&k{Pm8PPknt?0*eP8=hdvpY(6T1zlCYPq@Z0RZn<zM$B=+K_pBdL7*+;Y(5=}OiW16yi2Dwrzi9o<2?j5lsNAOTW~PLPpkxDH95=&e!tU-FHY98po^DTR}(q;HU3G(bjO&<6I-IKz#LRv6Ieu+WICnJ?{RM!M0#1j4#zH*{Vyd-PD0<t#tgjo}*uL$dIBEbOHzXvUYmjtss|4ATDvR7Q)A!38V*V=KoL$E>y%KaI5dr5kYNnsQ;21nO&GCFbD;SSjgvKffnMmm8Nv0RlUqvO807ooh{yJntIYU%!~_S+9dQO=<1&e9j4=Po=df<2}BLQwI2fKTTs~_4AieH<`qYS^ms49awEzNwX_?x-?BUKq+o2Kx>VBnjq%1sMpJ4*gVHtkB&NzAb+5<2ZZCFN@Rmdg+f}1W$FRyaNy`V34DFOabWsG(nJ!ErGz{ykkO))+1Q(Qj*j5ck;zanNn)5!OY0a0Bttp4EqT{{EF6C?%{p~iUw0~fddmYcd~DFN3z=@!Z`{t}Z7pPVGkTHN^$Qi##axKu!gb?*8~{LJObPINR@VnEB4dd=?Tj2<nYEHVFBtW{(eQjelqTh(=-CRTfg2`3&#w5A8No@Akq@#I((Td}A<OjiI~Syw2puAH8!1M;KF}ySQKfnPbDQ=0{Sd<FQL5n@dsgFQimW_tCQxkG=9h4%;2Q?P(V_YzQ^cL?pSH*PwfY3)6MbzlU6m<MjG!_WR>J|^xf{7r&~<~7Xx_*p@tSmxH)FAN-ng5F<)ZYelWf`5;Pxx{JcW(ZFO35+GZ5fgCVnh0ZZ?`55k@()!~Sc{vF&(IAK(*GGg`?92mM{0R$X)6xEuuo13-r!oM74W-i++E75W?uIo{A5l1RnsdI1m-+3jHU7Bei01og9Do7MtdJSgDNZ%Zo*$~tvqkS~~i!J5BToj`^!Tt2DsVJ2x}LMM2#m=e2lKL#9fwQjWR@&-o(NrN#}$fY~FaXn4pt}i+S<hfZ+1){RhE0?&xrc^$`HPLe`U|Bxg4xxEL=M)~d{Cc8JrgQ^TpF-$*LwoQzASMGYpO1l(mMd$TfZ3W%biHvuV=}Bn6}s0Hr5jlLPSgOXanH}?o1a_|O&J<>&OB6FZI`?(>WW@t2>;3rIY8hZSk?+q=`i8NQ0@-2UQ=Yyf2~2XCquqR60N+cB@W>MFs;#{(UGt1cR~Z2ra(K|jBa->57v}|QNZZCeu-=Q=7K1s4<hEyz;~8!PYQ;z9o(Zr;eP3Y9z`)HAgAP=&lD*1mTQwOsNp((RF$9-v}n;wb@Cay3b#w4Tfv;Aw>#l9Y3PF~rc?9EzfBT^C+Nh$^M=kmM2)O!H_HGmRlk9Nn}Ch#+_<JR%rF~f8Rui;P<RBf2Mj^au;#Iplix`l;LT{(uAZBI-2<5U5eVROPH6sQ&y&=o)R0f;0N%}A%2Yz=!MK4eV|mH<pgvJBrDK`3hTDBR!K(m^0Rf#+UrAK-Pt<{IQ``hr%L(W1Qr2fyx-Nvb+wMq~QqTpf1WHgxKB1v!R@STcQe;}bLa2S`Yh=bSx3Vm<Wjn2SZbBIlOu#4i{{0Op1kyJtjRnsjEx&X_%=KG9M?+`xD}siIvPcbCJKT^{U{MNL;TfvG*T%s>!@!EQmeIK|@&JB(HtC$4<rP(=x~Fg%zz?0^ToQ{>d?@m805tUf-0>+29-`H%{B<1QQ&N0tuVd3yu6^E+GNNxC#%RzCq+J?Hye;Z3%n~2b<rk!^M9E*rO_R>%6)6J*pcJ3dxtwP*U=>m}7}FU5(;3HD>8Gs4z=^_Vc_C&AZpc|BU~Y;yDJiF+QiJQODdLfl)%RYKG(epZq>kuc9Qp$|hfTF{((XAFj!nnf*BiFE>(eAg8q_BlSv&C;0rJs*V1AKLuXj2vN}EWYD)7mCnl!3Kf&306!3~VnU`o45kd?~m1k*|mx#ODD3>p{p`!9nq1d1dF0iCyE;Gr>RWTXLAz4K)tG#AoQl%ySyagse{jPiwgz141fo8oF&>_u&wd?7C*FgDgGhv|d1ZeSN1X_P@qG^y$5LAGK{35T?fN?p72ZRG*(lw4+H6OV5*cgeq;72x7KFbK!)df@IFu!KBXtyG+tKEu7;xHo7~Huo{2?XdDeK0+lXzIw5J;~?b;CWZ8vOq==4PYFJb@EJVO4J0!}WU|T@Lpledjty)&kQE(_;+=0JLDsKQJin-MrQhb%2x11QCe@W!AN?es_xQiBj<Qo=Y&KzPQ(`}!tUWnMDE%IVQ_i2w_kI#IoBWboeFUI~$y=fg{bjvArpeM4G>sz02!e9QZs8DX^i37ldGt!tP=={z+CYVYva`W`drafcF-64=))tCWC2CW8lIO=W^q1trJ6#+-3&dTz^gr`P%G_joK}Fl6@%xTgXG;B*N5XU><D6TZkZ#El%pUb{;G42EG<xd+i^~t3ikR{@lKNHen3E7nMZtRJ5i_LOfy21MxMiT4+c$G9jqzG$ZkSQppT16d08GosRI`d6Be{}&B4Y-PCCN{E$+)7oEq`4f$P-yZ=qOIei18o@r2o$p@A!eJ0Lkw(2WcIR=t{^~Jok5^LW5^<WdPbCnz|w?rdw#hEt=&Z{veg$a}2h5IbhP{1uC8DMtKyPu3S>|&_I)o;O>sOtPH~|1OkU-IqecmKQb4ak*jUq@5l+L7TIMfOSiEyh?z4o2163uOmado(GBFsUnZhswBzOELm=9e$JBi(st2Hz(uKma$lxQ8b6frcBkat21j+{(h3@uSBdoA|kytiboyATOymSTl4P(_H%nvq!))?V6y^7J!^)?@$YCC03SOf~w3o@@6s)g7_iShz11;mM$YtJ|;laDM!+x<QITgl;Or~;ye8t0K)JXl}4@~|4?Zgt)e8v-9=LdZ#$Qt}r@0|?h746R&~8n9L1K9z(m-+7!6q@c3LHKPi6lkoa8rRYuY0{0i0;#(1dBx}pN73QJjfjH#~bf6aqO&b-}_$zN^sM0xQ1k%qUq%#|c2k<I|YPqqX%30~*DMnv?-0<T>oyxrm!_u;iS>>5t66idrrvWd%z@*@UU?@It?fzb(phV#%0kEz^co5vME>A-`Rr;}3n=1lC!MX(U{yEd?EHAE{2#y&Ay=z=h1n?TNI*n-@UG2f3BeXSIwjH*%?|^n+D*`iAQ2ef7#>`$Ln%oQ?g5;Fe$<MZrezx!nC_YREYFa(;v#dZC(7CN&k+EiOHU=gn0i>5BBFE2OmT4pz?m^Rc;!iJmS%w|Sq${M@`BY?y<D<euk+vKR6l|EfaVH4UR~}RcCI!X5OeDuF!|zoG(hX`zltE`pMUa+`L`7+Ju(4gy9GQqN(_I7pFxCMfE}>!!2-1vptgGs*{~3yXqIcdHi<sjhF1gU1v7jPV6zdtNmwbQg=$AA8Gut1iCk)X$8j7&~*avx3G^Xeu3K)f~Ipb@ArNLnhfH6)6ef-`W6V59aQT{G{AN^sDOXR2>&?y5N@9U3H`YL^hX$88ho^Y#7kU>G`-lClQKmQycV+AFj3PfqvmM{7>nJLqK7ZB!5i+ay&K&7zRVeE?R#d90LRIz+Vr9{pfA0`5wY5eVxv~0iS#o@1y)O!qNLRnRwVZm90$^y)gy?gTUYB!)-grHw$tojRagre#N)|^=kNBi0zOB3@da^=vs^20nAJZ6xR1pU^jk0A|UL=)n9z#jesqZp%*Gv;-mYtD0z#sdIEi2>KwxBDhdmAehv6xk~)GY@8@WMc-GAc68Rw*vnh3~ngm0eMoWdcle~t$gN>{)ttTF>KHuPbQ^jOJyS1a`Zqo!uLyNk>@XTn&36`96V0I0VG}jk#c`cOFYRNUK#<*-dhvE%rdZg7JU~C*RMkRHk>nhzF<=UL8a~J$LViaf0@MDhtpS#66^`IV%Iv4H(b(58f_y0$T4M*oxdI>qG(FXv;k6`G=Kr{0#kPluTdYr=&cqi;sAXJWK&n#PK11NSn}-X=|1#(CE~!k@y+E768YW{R9%IfKlRNC?(0fiuD6^l{$Q<&{@Ov0Xrof|hJTle{2{!c{-(4Na&*1UjXa*Z0)tryj^|V3JWQmrU5-k5Ctbn)yaB$zHqu`h5#IV`$VQgONCe|;$&D$}YY>*%2u}R@$6l@B43;Q!icw2F>szw41%0c<+{P+dPurgfKpHDRU|3o!8~2O`7y38;{=*Hw?QqT4Q%lGX>mR-}R@KxLa~b&z0J|;gB>P?46{sNn939(!EHgON1fj&xu`|TU$?Y%Gvaer5K7O#AWJLcq%?jxE$X4iy?JtMpmoI^0c~D-%kJ%3I(1LykvZ(%<1NJAcFzCb6`kmC8)2N1yv2xg`UVn8DFGfkhq%*%ov0pC6{zRfm2H~ui?@=bW-bV^b&Sj`6BkTwECdIEa-oG2)s_$=kei8MGNAs77;MH!N4WM$F2xw$$ow<=_36f3#`XKvq_~i9;+=B5_zgTe$+yxzyLsAN+&Dcz{R@lnd!vPb*7`uXWg2sIKPFk-Z1)np*EgnvXX>L&TdoYf2<8WwZ;n^UlF6o3`rIk0h1LBQ+MRW#J?u<go!^~*ge=j<UHE`M(;xY1-MKEwuYM1Li%T2J#jG*)PW0M<9hkZ;As`GG)>S_PBl%=-@bBKaag)7VdjEzQPLf4_#QAfN!7H6QiV9Ef7&6yhl8H++VuHP+BAcJw^LK%po<_dy3pC%-htw5}s{7#wk%7r>Ix#52$3cqxp4OVn!tAj8)mv-cwE-C#XKcRvQ+G_T>k^3({(l6wfN^oL^e#79G7R`0`3Nd6RAR(q2P5IN{&ywRJa<%=j{3$V8zzyW22mm~95dqp=U`!myrvLs{;f;V#)xdswNpBS|{AcW>SiNwmi0z1dLS(At+O5)yY!Bkibx_j*(OCoKqzGk<gYVPtc1XHp2}!8@XP5ejCLq*SCYUnI1A%9;N-PiC<BF=ro(CBHE#`X;Wj$u%XdO{|E9=ezfodVq(g5hp(sB?vO>kQ^HUUmuYki8LSB1W@t;_;<+CEn2K^_6hg+Lm(e%_g)PzC8S6}5FEf-;yfnY|l90++o9ydAJq$6}E&u83!(6^bW<7Efu)_a3&eH!4CkB{utDbEF-zNr0E&1v^M5$+AO9EPwso@XmLa3~m#44&AU-%MXY7x(@Q7wAV-rNd;!bM4;lS55mfe1U)D`faB2M(9PE1R4=4y$M-lW8LX6qaj=DD{I5z>Hrr-;@P-dqHLqCCsn`G|S`(g|G;1JITC73~a8$q_ZA7W(O&&yh4&+n`R@{785)K7}d@tZJYu<<>^;%RGu$T~<Wv3C8*eg(Wj5%KrazN0sC}<$-QLo52mq92?t*@NAJ%G{y=s7Dn4;d7>Ws8cO;)HfQ8oD6Qj6Abvk;OHS0gZP@0|EAc;e6B#ammrtz-0^w?#SoQBL3P0q1d@&r6k?@u;Akvpa^2gaK;Q=_}dam3=;4)@b%`5FDs%qh0f&U8T;0QRDk25A`LEY9vLkUio^O~@R$!Wqs;hHgyIDmvr__k_D-*-0cu`BK)~>Ay;X@f2f*A9yAA<c_kEa9Ev)UOD`yaeAG%jG8z|MtkkY5Cw=5v+J97kI!A|Gq1AM^9A3IKqUlNZ2xR6x@)H!ro7sP|Yf52B@t6ejP^-$G|p$_P?Pj(f(behs7X3lR|6=PnY1go&(#MH<(=o0`ptp{)41+xMp&|;Q+mzV>)U{_*?TdP4OV&$+j7Gzvgas<U*J@f|YNYWmn=Dw=eABJ|c<N^gGY5A;qaUgDB-wmp3%Ayy%4vb8N9(WL7TT0IqKnX>pbm$%wYnjtwLZJo)C?o2*hOsoIGQKVU<^Ijk{CCPz7Hh<2;BrUWoY+A+6rDAS@eiU@|KxWS6*+)>mY=()=mRD$2e~g9L9`hq7oU!Ry&DYJ({x-1A|#+h5Lb0Fym_NSVKn-@PPV{%U8y`&)_zOr(QrmZ|4`<2KwfM^X8Yp@1&L7!)`d@2T70h`CAN+eY56YYz;-x^SQNpn7+>Cp#0N6AXo7(xtzX4t<Kt4ET4xYN$B2i_Pfw*m%D-vx4fX}}3%-Tgi?p6)RM1}?d<#rlWNa`d=4=t%`vO8HyX-X74(4;S*L8GqdYUn}!fW05AW3R0L`qR45CRaf(fQS9>lNn$#8t}FCj*J?QtUy)Y{ZsNCpyb30#U;v7y>rf_aVj9DH?M|8)4Zu>caF)2TWhFZZ`#wOAxtprvDg8ZC8|s#1dZ(hc3HZIMDgrXgjkabv#JP->Xjx0y~J#Ssb`dgj9gFkf8-u=cGUea0u2j^Dh{EzK>far{MNrYwRUM1L%05CL`S+QoKKV1KM+Wx7_C;({$bBz-9a!(809Kyhth$BV&3*&$3&z0^e9y_5)ECqmF-A-Ch)5(&lz{gzhg(Cy51Ne$81u3BGdW3Zsm~W34)v?|RL@ZkFG&Di}~k_Vxq?(;=q_9)W{@E%5p26C21^K1oMPxUoS@vkbpe|BjUylc9;qp3hW4h<H};T%tznf`R~(4x|8E-PahG6vV<7=>x-{0?!phISUPL%;xURP72c4+>Ma}-FQbq1`MvSk~^SjPmc$hHfe`K4<^q~(FdE&_0lmum_bOQxE{y|;@}b3$4os~aLcHG>%i852SJIr<0jb@X6=X&Iw%MQNti<#o10QF`ciaPvG}xi!N$f0T$jF#pyHux)!s>j4E_f3(Wvvq)h8ZyMxB^y5iBn0o}~z6C5#Rj6EKh;TKsHABUqKs^fN~4iiQMCBKU=yL?koZ;6)}mGYgdd4yI?^et$KD1}<|JK)u(c0L++T<z))!t-QF0OWG1=@bTVGbFM(wh~gD6v~p|78vLxvL_HSIu6#`*G~(>F@Zt!;mE;z(rTK8M0}9Fu@duj%fo>^UiP^N&fH3U(kc$yK5r^!SDd!eluy$S=dC;Ed_bV^M$#~6V7%FP{LHeg`{k!H~26GfU@WtLe^)E8!U@)i!KKQ&c{~|f=0c_{D`8fEOXhuTW!v>fyX~@3Qp4hW6f=Yk1v_`q;_(j-5j3ER10$G!fhNNz@1a*Bl5Q_yx%-?}sv6Nn)EdmtzCd(uVNb_uNfCPeXzFETR^GB`dHxq8f@J+j=Fs>(p)*)(jD-{q0zbqjETnwV?io&ob1#({YkWuEnqA-xK1I>hIEhn&t_<I>^wwNZU;}owqePo1jXGr;H3Ij1IMvwqG4|rIO4T^_#aj<B9?{1(MXUw|>lisj{zftzimk%aP=ZTbyHm=hsY^;<zxf`ngl@Vjc;_QaPP}ASRz)K30x|<R_)r^<T?N>Icazo^09_$jQw1Sk3RgUeksP&GF1F<F9WSRF$`HU9ZOM|Ur(h9vI<4jC2?Zl>RQ<88^#&?6#i|tb-U-!+LPGUFs0owM%2&S|EU<!s?2F1r0D0n){FkP_5ly+A80D~`txD-z(>!#Bh2JNuHnt{hAlzO8#LAl!%6x8^_6wJz6g#kAS;j*1GJmx`lprnB?J!PFd_QZ@>-P>XTMHa!*1Q}FH*g2bToM6i%Ja0Ng#tYlX(R+%s*ZxaRVL#!gU~q#9)P@{w^qnm;nsl3D`(uwumRNV%-fUN;9`~MKcAAWwbKD$iUMFMp0bmGdUWUYO?Ac_05&IVDc<gM?<{)Q^0is4b_pxRZtu38)#Nvk!aB#XZ?ZMjW?YJg!?0|~J7Kt0{PK}CO2c%YlYb)JcIH}$Q6==UmxA+)6lG!8E%q=_IRfY0-(4+4gn+!pFKz{Ssj+L%#jZKF1=b38+a)jcpFaUJ52wCmZL~yX^!9&3>PKgg<ekbOE@zduGlCd&i1gWg7q>sKoE;5978#6+eeCA7eB(oqjOK15iNzsiHQ@BSaXDCTF1Zoe4;S~f~l|s)Y`e4SN$sZT(^+OGT@fH~#eE@&)&DQWQDV97MCKeH<f~0gIW3VYiB->dBj&TiAosT-FqXk6*lzyA%+d_dP?U>c{GUtuEhK@h5yfG+~Q3Er975n#Os2^LBm+}_s9CU08Vcz@o5U@Rh&?iRf`;b?}%9>zr0=&J~oufC%Jt-0@^33R`DU*U3BPhcgold^RS?H2F*3@(AAV%+k)f`yv?{W5w(Ck=T-=c$&Qvdo0NVy_gdgs?@nTaN10u?fueyA<e5{Fwm0*di_@nL^<o58rWJk?zy9Dsi?EHLwXL4Ld=85H7;A;J6|U?`OI=oFY3xJB<65p0Wf(qntJm$WSKp#e*+)S0$|P2IqLVe~5g(P9JcVjuS$K?|I7HPIuhaCt%CHSVldtt9fSvtwyXx{DE$p^U(dg3=`xX|~nI_Ij4QSl;A<tlo^)fsO@IrW>M!g9flW*yxxcj-#o&3nBMLsxF8UjGaVm!4<s@3xlXn^9v^1s@fevf-VpwY-64*ojsr&3q2}i<<uK4h*G5sO{F~6==FT9XRtd*AzXRqxWS$Vxj<$4Sg)Q9(CZZn6p_ZBi3dyL6<I1+h^Rm_o|iNBk^@ssh75E2@2wJSnbfq{CT}Gh4`a(8$tLxr8H~tRWQqAfSnQ}M*JXz-f56yql+1vZJKUhL!-1LXPU4z!PcEQKl>!pe>2^Vyp!pBBY1ST%onA$ywnYPjzE{%T{)sdJ4zIy+D%af7?RbmUB}f3m|9NT0AN<H{^_HZM!}Q35ucH&$EDXRmD@ebVrxIKNAV*nRn7+mwv5OPhse!5aUY=wlpwZybU?W+FC4Yc(B?Hv5=Pft4g4I@9y_l;{m$I>6(_zeH!0&<mXW828ylR9BZ*7x=&e<!`XRuwQWJOW+Em*{Phx~BC$pRA<3^vooVW}Jm6vb4A9lmY8C^Q6d)~Gt^zoOuy_&mxKZ}4CZ_YdX<V8vnG*`7fIx|#YqHEW}dz>2D{<7c*|3nIxrGPqMLhEdbgfUfJYK!}Z|c10qU#8^z$mH+}A`mU|A*he|yhCJlXvVavmiq=?k)KVr3#)+A{20Pc<A3B~dWwKBJbR!mmY;@&RYiym3Dj?gp?FJhM7(o&cPIKfVb%WT3o(J0=7_0nVEU9Y_$bkp@F+*)Kxx`8%@r9zuVNK{{z3ztmm&EMAdkx(%!$~pr>6EYihHRE7Rx}T9nORFc240Koj{^4v(Tt8N`=&Zu-^yW$8yFnO4Z{8ITYE+v3@*!nWKL$fD46tQ!s~|ps}}^5?p9$tp^N}dFBMD{5|XR>4vxbc>rg3BM>C5ac}<zCH!H#?lstduk-rqnSh)t&Mj^jN13VK;XP(vd_Z5NF!(G7@34xV7{D_6JIf(=XHQzCt#e{zQy;L&US)hLCbj{P?ytAVQ_zqymb?7a<7fbdo+IlR;J#Btw6$O-0Gy=A@I~fLCAtb3#a+aOnDbSoT0>RtI1+ipy3XDIY`2cT_vMK0sXe%NyN|$dK%t;`{X4?UcW@a54tO*0jg=6J{STaJxpc>X=t#z`NY#`fV>cGk!;w`9^N+4lL-w!jYK+63wy}Tj5ydjlAB3aliVhk%}SIX>?Gej(PlF7d!mMnqntj&82Mdhgqe8U70ibRxR+}bL`<RlY8u!yAbF~Sf{MT3&2eX+Ikb*h}QpfV6W-iR$PCoI4_UJ&3&OlYy@AYbIjv}9ozXt6K09l&La%;G`*+eW|P3~3hA<X3*|DV?d@2Zjj>PPvl{w+jHo7g^z;U~vLq8?9kUDrn4Gd}E{2f8EiU@s#?J9cGjqW#QO6x~`}!D-FO%G7-KbNJ~`K!7nw)S@^F*%FQZz;1L#JeLn$-;qYmALUwxH2@RN(@)%NQC^O5WupKOS0K2ENwJXvNt74}e$mQ;NP1-5sj)2R+%y^(NFYHMneSw0mA3&t+J}T@uWm4`&s!W46cv@Pt08;*5Y5_58SA)O!DDbb-uT;RH=<#3zd`asVWu|sIV~neR7~ugj!HO7Z3S4!$V_t!~1KPXi+=oSZxOa+g>;gSg1Yg<=41WZ;oE5j49*)9J8K2D&f<U^UNi4|(v5P27KWP&E&k}=@FkqdwngxoNtr<j*2Tfwq3&KU>?Dn~#`Xg0hRWZa#N@VGOXD33>nmu9@7|6P$ORVyZMX(CtY1LoRCC1611q9QjK>f6bP0|e~*oqZoxh_Et-k7JE<vc6+y(V>7=-?=&q`b5E-4%ixRUrx^{?c0cQj?hDtFdF7)$U7wAjNv_e{o1sr4LZkZNc+KWr%Odqb8a#7Bl?%eeJYyG9oGxbh>Qz8OHIS|NKAt)vY@'
_X6_MODEL=None
def _x6_predict(day,features):
    global _X6_MODEL
    if _X6_MODEL is None:
        import base64,zlib,json
        _X6_MODEL=json.loads(zlib.decompress(base64.b85decode(_X6_BLOB)))
    folds,models=_X6_MODEL
    # Historical training uses held-out calendar groups; post-training uses frozen full model.
    base,trees=models[folds.get(day[:7],len(models)-1)]
    for tree in trees:
        i=0
        while not tree[i][-1]:
            v,f,threshold,missing,left,right,_=tree[i]
            i=left if (missing if np.isnan(features[f]) else features[f]<=threshold) else right
        base+=tree[i][0]
    return base

def _x6_features(row,O,H,L,C,k,j,peak,pi,at,protected,previous):
    x=j+1;g=C[j];st=max(k,x-21);path=C[k:x];rg=max(.1,max(H[:x])-min(L[:x]))
    dd=np.maximum.accumulate(H[k:x])-path
    def agg(w):
        z=x//w*w;start=max(k//w*w,z-9*w)
        if z<k+3*w or z-start<3*w:return 0.,False
        hh=H[start:z].reshape(-1,w).max(1);ll=L[start:z].reshape(-1,w).min(1)
        oo=O[start:z:w];cc=C[start+w-1:z:w]
        return cc[-1]-cc[-3],bool(cc[-1]<min(ll[-3:-1]) and cc[-1]<oo[-1] and oo[-1]-cc[-1]>=.5*(hh[-1]-ll[-1]))
    sl5,strict=agg(5);sl15,_=agg(15)
    if not str(row.get('setup','')).startswith('CORE'):sl5=sl15=0.;strict=False
    sign=1 if row['side']=='CE' else -1
    pdlevel=sign*(previous[0 if sign==1 else 1]-row['entry']) if previous is not None else np.nan
    eff=0.;opp5=opp10=False
    if x>=k+16:
        eff=(C[j]-C[j-10])/max(.01,float(np.abs(np.diff(C[j-10:j+1])).sum()))
        opp5=C[j]<min(L[j-5:j]);opp10=C[j]<min(L[j-10:j])
    risk=abs(float(row['entry'])-float(row['sl']))
    return [x,k,x-k,risk,float(row.get('pullback',1)),float(str(row.get('setup','')).startswith('CORE')),peak,g,peak-g,at,peak/at,(peak-g)/peak,j-pi,(g-min(L[:x]))/rg,rg/at,(peak-pdlevel)/at,(g-pdlevel)/at,(g-C[st])/at,(g-C[st])/max(.01,float(np.abs(np.diff(C[st:x])).sum())),eff,float(opp5),float(opp10),float(strict),sl5/at,sl15/at,max(dd)/at,float(np.median(dd))/at,(g-C[k])/max(at,float(np.abs(np.diff(path)).sum())),(g-protected)/at if np.isfinite(protected) else np.nan,float(sign==1)]

def _x2_extend(d,row,previous,reservations,prefix=False):
    if not EXIT_X2_ENABLED or not str(row.get('reason','')).startswith('RAPID_REVERSAL') or float(row.get('mfe',0))<110:return row,None
    if str(row.get('setup','')).startswith(('ICT','Re-entry')):return row,None
    snap=row.get('_extension_state')
    if not snap:return row,None
    o,h,l,c,t,ix=d
    k=ix[row['entry_time']];j=ix[row['exit_time']];s=1 if row['side']=='CE' else -1
    O=s*o;H=h if s==1 else -l;L=l if s==1 else -h;C=s*c
    cap=min([355,j+45]+[ix[v] for v in reservations if v in ix and v>=row['exit_time'] and v>row['entry_time']])
    if cap<=j:return row,None
    def aggregate(x,w):
        z=x//w*w
        if z<3*w:return False,False
        st=max(0,z-12*w);hh=H[st:z].reshape(-1,w).max(1);ll=L[st:z].reshape(-1,w).min(1);cc=C[st+w-1:z:w]
        age=x-1-(k+int(np.argmax(H[k:x]))) if x>k else 999
        return bool(cc[-1]<min(ll[-3:-1])),bool(cc[-1]>max(hh[-3:-1]) or (age<=3 and cc[-1]>cc[-2]))
    floor=max(s*snap['stop'],s*snap.get('comparison_stop',snap['stop']))
    if O[j]<=floor+E or aggregate(j,15)[0]:return row,None
    options=snap.get('_extension_options',DEFAULT_OPTIONS)
    cls=make_cls(globals()['C']['exit'],previous[:2] if previous else None)
    context=snap.get('_extension_context')
    if options.enable_profit_e1_e3 or options.enable_profit_e4_e6 or options.enable_e8:
        if context is None:return row,None
        rr=snap['r'];cls=_research_position_class(cls,d,{(rr['entry_time'],rr['side'],rr['setup']):context},options)
    a=cls.__new__(cls);a.__dict__.update(copy.deepcopy(snap))
    floor=max(floor,O[j]-20);a.stop=s*floor;a.pending=None;a.comparison_due=False
    accepted=aggregate(j,5)[1]
    entry=s*float(row['entry'])
    def out(x,fill,why):
        mf=max(float(row['mfe']),max(H[k:x],default=entry)-entry,fill-entry)
        ma=max(float(row.get('mae',0)),entry-min(L[k:x],default=entry),entry-fill)
        return dict(row,exit_time=t[x],exit_price=round(s*fill,2),net=round(fill-entry-2,2),reason='X2_'+why,mfe=round(mf,2),mae=round(ma,2),mfe_before_original_sl=round(mf,2),exit_rule_context=dict(reason='X2_'+why,trigger_minute=t[j],baseline_exit=row['exit_time'],baseline_net=float(row['net']),extension_minutes=x-j,continuation_confirmed=bool(accepted))),None
    for x in range(j,min(cap,len(t)-1)+1):
        if x==cap:return out(x,O[x],'CAP_OR_RESERVATION')
        if O[x]<=floor+E:return out(x,O[x],'HARD_GAP')
        if x>j and a.pending and not str(a.pending).startswith('RAPID_REVERSAL'):return out(x,O[x],'LEGACY_EXIT')
        if x>j and aggregate(x,15)[0]:return out(x,O[x],'GENUINE_REVERSAL')
        if x>j and (aggregate(x,5)[1] or C[x-1]>=O[j]+5):accepted=True
        if x>=j+8 and not accepted:return out(x,O[x],'NO_CONTINUATION')
        if prefix and x==len(t)-1:
            clean={key:value for key,value in row.items() if key not in ('exit_time','exit_price','net','reason','mfe','mae','_extension_state','mfe_before_original_sl')}
            return None,dict(row=clean,stop=s*floor,stop_reason='X2_HARD_STOP',peak=max(float(row['mfe']),max(H[k:x],default=entry)-entry),pending=None,mae=max(float(row.get('mae',0)),entry-min(L[k:x],default=entry)),exit_rule_context=dict(reason='X2_HARD_STOP',trigger_minute=t[j],baseline_exit=row['exit_time'],lock_points=round(float(floor-entry),2),new_index_stop=round(float(s*floor),2)))
        if L[x]<=floor+E:return out(x,min(O[x],floor),'HARD_STOP')
        if x==len(t)-1:return out(x,C[x],'SESSION_END')
        a.pending=None;a.close_bar(o,h,l,c,x);_update_profit_stop(a,c[x],options)
        floor=max(floor,s*a.stop,s*getattr(a,'comparison_stop',a.stop));a.stop=s*floor
        if getattr(a,'comparison_due',False):a.pending='COMPARISON_EXIT';a.comparison_due=False
    return row,None

from contextvars import ContextVar as _RuleContextVar
_EXIT_RULE_OBSERVER=_RuleContextVar('exit_rule_observer',default=None)
EXIT_RULE_NAMES=('R1','R2','R3','R4','X1','X2','X3','X4','X5','X6')

@contextmanager
def exit_rule_diagnostics():
    records={}
    token=_EXIT_RULE_OBSERVER.set(records)
    try:yield records
    finally:_EXIT_RULE_OBSERVER.reset(token)

def _rule_diagnostic(row, **fields):
    observer=_EXIT_RULE_OBSERVER.get()
    if observer is not None:observer.setdefault(_r14_identity(row),{}).update(fields)

def _r14_transform(d,row,previous=None,adr=float('nan'),snapshots=None,state=None,prefix=False):
    """Causal fixed-reservation overlay shared by report and live prefix.
    Baseline exits, tighter stops and observed gaps have priority. Current live
    bar is open-only; no retroactive fill based on a high or low not yet known.
    """
    setup=str(row.get('continuation_type') or row.get('setup',''))
    if setup.startswith(('ICT','Re-entry')):return (row if state is None else None),state
    o,h,l,c,t,ix=d
    if row['entry_time'] not in ix:return (row if state is None else None),state
    k=ix[row['entry_time']];end=ix[row['exit_time']] if state is None else len(t)-1
    if end<=k:return (row if state is None else None),state
    s=1 if row['side']=='CE' else -1;entry=float(row['entry'])
    O=s*(o-entry);C=s*(c-entry);H=(h if s==1 else -l)-s*entry;L=(l if s==1 else -h)-s*entry
    # Only compute indicators on completed candles (prefix last candle is synthetic open).
    cs=pd.Series(C[:end]);delta=cs.diff()
    up=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean();dn=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    rsi=(100-100/(1+up/(dn+1e-9))).fillna(50).to_numpy()
    macd=(cs.ewm(span=9,adjust=False).mean()-cs.ewm(span=21,adjust=False).mean()).to_numpy()
    premium_contract={}
    opt=_r14_option_arrays(snapshots or {},t,k,end,row,premium_contract) if EXIT_R3_ENABLED and snapshots else None
    side=0 if s==1 else 1;opp=1-side
    good_minutes=np.flatnonzero(np.isfinite(opt[:end]).all(axis=1)) if opt is not None else []
    source=('RECORDED_CSV' if _r14_identity(row) in (snapshots or {}).get('trades',{}) else ('HISTORICAL_DB' if opt is not None else 'NONE'))
    premium_info=dict(source=source,paired_completed_minutes=len(good_minutes),
                      last_usable_minute=t[int(good_minutes[-1])] if len(good_minutes) else None,
                      status='AVAILABLE' if len(good_minutes) else 'NO_USABLE_COMPLETED_PAIRS')
    _rule_diagnostic(row,premium=premium_info)
    def pair(y,z):
        if opt is None or z<k:return None
        if not np.isfinite(opt[[y,z]]).all() or (opt[z]<=0).any():return None
        change=100*(opt[y]-opt[z])/opt[z]
        # Compare closes at the two directional peaks, not the intrabar NIFTY high.
        return float(change[side]),float(change[opp]),float(C[y]-C[z])
    peak=0.;pi=k;optpeak=-np.inf;opi=k;oldpi=-1;mae=0.;floor=None;label=None;highs=[]
    # Retest state exactly as tested: reset on each fresh directional extreme.
    rp=-np.inf;ret_low=np.inf;ret_hi=-np.inf;had=False;hi_i=-1;lo_i=-1
    levels={};lasttouch={};lastrej={}
    pivh={5:[],8:[]};pivl={5:[],8:[]};protected={5:-np.inf,8:-np.inf}
    market_pending=False;sweep=None;checkpoint=False
    core=str(row.get('setup','')).startswith('CORE') and not row.get('continuation_type')

    if previous is not None:
        levels['pd']=[s*(float(previous[0])-entry),s*(float(previous[1])-entry),s*((float(previous[0])+float(previous[1]))/2-entry)]
        if len(previous)>=3:levels['gap']=[s*(float(previous[2])-entry),float(O[0])]
    else:levels['gap']=[float(O[0])]
    rule_context=None
    def tighten(value,reason,evidence=None):
        nonlocal floor,label,rule_context
        if floor is None or value>floor+E:
            old=floor;floor=float(value);label=reason
            rule_context=dict(reason=reason,trigger_minute=t[j],mfe=round(float(peak),2),
                              previous_rule_floor=round(float(old),2) if old is not None else None,
                              lock_points=round(float(floor),2),new_index_stop=round(entry+s*floor,2))
            if evidence:rule_context.update(evidence)
    def finish(j,px):
        context=rule_context or dict(reason=label,trigger_minute=t[max(k,j-1)])
        return dict(row,exit_time=t[j],exit_price=round(entry+s*px,2),net=round(px-2,2),reason=label,mfe=round(max(0.,peak,px),2),mae=round(max(0.,mae,-px),2),mfe_before_original_sl=round(max(0.,peak,px),2),exit_rule_context=context),None
    stop_reasons=('SL','TRAIL','TRAIL_GAP','ADDITIONAL_PEAK_PROTECTION','ADDITIONAL_PEAK_PRO~','BIG_MOVE_PROTECTION','X2_HARD_STOP','X2_HARD_GAP')
    for j in range(k,end+1):
        if floor is not None:
            # Same-minute baseline exit stays unless strictly preceding a known baseline stop.
            eligible=state is not None or j<end or (row.get('reason') in stop_reasons and floor>s*(float(row['exit_price'])-entry)+E)
            if state is not None and j==end:adverse=O[j]
            elif prefix and j==len(t)-1:adverse=O[j]
            else:adverse=L[j]
            crossed=j>k and C[j-1]<=floor
            if eligible and (crossed or O[j]<=floor or adverse<=floor):
                px=float(O[j] if crossed else min(O[j],floor))
                # Baseline exit cannot be displaced by a worse same-bar fill.
                if state is None and j==end and px<=s*(float(row['exit_price'])-entry)+E:break
                return finish(j,px)
        if market_pending and (state is not None or j<end):
            label='X5_OPENING_RANGE_SWEEP'
            rule_context=dict(reason=label,trigger_minute=t[j-1],mfe=round(float(peak),2),action='NEXT_OPEN_EXIT')
            return finish(j,float(O[j]))
        if j==end:break
        if H[j]>=peak-.00001:peak=max(peak,float(H[j]));pi=j
        mae=max(mae,float(-L[j]))
        if H[j]>optpeak+.01:
            if j-opi>=3:oldpi=opi
            optpeak=float(H[j]);opi=j
        if H[j]>=rp-1e-7:
            rp=float(H[j]);ret_low=np.inf;ret_hi=-np.inf;had=False;hi_i=-1;lo_i=-1
        else:
            if L[j]<ret_low:ret_low=float(L[j]);lo_i=j
            if rp-ret_low>=10 and j>lo_i and C[j]>ret_low+5:
                if H[j]>ret_hi:ret_hi=float(H[j]);hi_i=j
                had=True
        failed_retest=had and hi_i>lo_i and j>hi_i and ret_hi<rp-3 and C[j]<ret_low+5
        weak2=j>k and C[j]<C[j-1] and C[j-1]<O[j-1]
        if j<9:continue
        at=max(.01,float(np.mean((H-L)[j-9:j+1])))
        z=j-2
        if z>=k+2 and H[z]>max(H[z-2:z]) and H[z]>=max(H[z+1:j+1]):highs.append(z)
        for w in (5,8):
            q=j-w
            if q>=k+w:
                if H[q]>max(H[q-w:q]) and H[q]>=max(H[q+1:j+1]):pivh[w].append(q)
                if L[q]<min(L[q-w:q]) and L[q]<=min(L[q+1:j+1]):pivl[w].append(q)
            if pivh[w]:
                p=pivh[w][-1];ll=[z for z in pivl[w] if p<z<=j]
                if ll and C[j]>H[p] and H[p]-L[ll[-1]]>=.7*at:protected[w]=max(protected[w],float(L[ll[-1]]))
        if peak<75:continue
        speed=peak/max(1,pi-k);dayhi=max(H[:j+1]);daylo=min(L[:j+1]);dayrange=dayhi-daylo
        daypos=(C[j]-daylo)/max(1.,dayrange)
        break3=j>=k+3 and C[j]<min(L[j-3:j])
        # Research R3 break3 used the existing reversal structure including consecutive adverse closes.
        rev3=j+1>=k+16 and break3 and C[j-1]<C[j-2] and C[j]<C[j-1]
        break5=j>=k+5 and C[j]<min(L[j-5:j])
        eff10=(C[j]-C[j-10])/max(.01,float(np.abs(np.diff(C[j-10:j+1])).sum())) if j>=k+15 else 0.
        # Additional exit management; all decisions are made after completed candles.
        if EXIT_X1_ENABLED and core and peak>=180 and j-pi>=10 and C[j]>=50 and break5 and eff10<0 and protected[8]>=40:
            tighten(max(45.,protected[8]-.5*at),'X1_STRUCTURAL_180')
        if EXIT_X3_ENABLED and j>=k+8 and peak>=110 and peak-C[j]>=.15*peak and C[j]>=35 and H[j]>=peak-at and H[j]-C[j]>=1.2*at and H[j]-max(O[j],C[j])>=.5*max(.01,H[j]-L[j]):
            v=peak-max(35.,3*at)
            if v>=35:tighten(v,'X3_PEAK_WICK')
        if EXIT_X4_ENABLED and core and 110<=peak<180 and 50<=C[j]<=85 and j-pi>=5 and failed_retest and weak2:
            tighten(60.,'X4_FAILED_RECOVERY')
        if EXIT_X5_ENABLED and j>=15:
            lev=max(H[:15])
            if peak>=90 and H[j]>lev+.05*at and C[j]<lev-.05*at and H[j]-C[j]>=.8*at and H[j]>=peak-at:sweep=(j,float(H[j]),float(L[j]))
            if sweep and (j-sweep[0]>12 or C[j]>sweep[1]+.05*at):sweep=None
            if sweep and j>sweep[0] and C[j]<sweep[2] and (O[j]-C[j]>=.5*at or C[j]<min(L[max(k,j-3):j])):
                if peak>=100 and j-pi>=5 and C[j]>=35:market_pending=True
                sweep=None
        if EXIT_X6_ENABLED and peak>=110 and not checkpoint:
            checkpoint=True
            if C[j]>60 and _x6_predict(str(row['date']),_x6_features(row,O,H,L,C,k,j,peak,pi,at,protected[5],previous))>=0:
                tighten(60.,'X6_HGB_PROFIT_LOCK')
        # R1: fast impulse consumes 15-session median range, then breaks support.
        if EXIT_R1_ENABLED and peak>=150 and j>=max(k+10,20) and C[j]>=50 and speed>=3 and np.isfinite(adr) and adr>0 and dayrange>=adr and daypos<.8 and break5:
            tighten(.65*peak,'R1_FAST_RANGE_EXHAUSTION')
        # R2: confirmed 2/2 high pivot; higher/near-equal high, weaker RSI and MACD.
        if EXIT_R2_ENABLED and peak>=100 and j>=max(k+10,20) and C[j]>=50 and speed>=3 and len(highs)>=2 and C[j]<C[j-5]:
            z=highs[-1];older=[u for u in highs[:-1] if 5<=z-u<=60 and H[u]>=.65*peak]
            if older and j-z<=15 and H[z]>=peak-1.5*at:
                u=max(older,key=lambda v:H[v])
                if H[z]>=H[u]-.5*at and rsi[z]<=rsi[u]-5 and macd[z]<=macd[u]-.25*at:
                    tighten(80.,'R2_DOUBLE_MOMENTUM_DIVERGENCE')
        # R3 premium-only: same fixed strike and expiry, old-direction premium
        # weakens while opposite premium strengthens. Experimental, retest required.
        if EXIT_R3_ENABLED and opt is not None and oldpi>=k and opi-oldpi>=3 and j-opi<=8 and C[j]>=45:
            recent=opt[max(k,j-4):j+1]
            good=np.isfinite(recent).all(axis=1)
            updates=np.sum(good[1:] & good[:-1] & np.any(np.abs(np.diff(recent,axis=0))>.001,axis=1))
            p=pair(opi,oldpi) if updates>=2 and np.isfinite(opt[j]).all() else None
            if p is not None:
                own,opposite,mv=p
                # Require actual own-premium decline, opposite appreciation and
                # >=2 percentage-point divergence (not the former Greek residual).
                if mv>=0 and own<0 and opposite>0 and own-opposite<=-2:
                    evidence=dict(premium_source=source,old_peak_time=t[oldpi],new_peak_time=t[opi],
                                  old_ce=round(float(opt[oldpi,0]),2),new_ce=round(float(opt[opi,0]),2),
                                  old_pe=round(float(opt[oldpi,1]),2),new_pe=round(float(opt[opi,1]),2),
                                  own_change_pct=round(own,2),opposite_change_pct=round(opposite,2),
                                  divergence_pct_points=round(own-opposite,2),nifty_change=round(mv,2),
                                  recent_paired_price_updates=int(updates),**premium_contract)
                    if peak>=80 and j-pi>=5 and eff10<0 and C[j]>62:
                        tighten(60.,'R3_PREMIUM_DIVERGENCE_80',evidence)
                    if peak>=95 and failed_retest and weak2 and C[j]>.7*peak+2:
                        tighten(.7*peak,'R3_PREMIUM_DIVERGENCE_95',evidence)
                    if peak>=120 and rev3 and C[j]>.7*peak+2:
                        tighten(.7*peak,'R3_PREMIUM_DIVERGENCE_120',evidence)
        # R4: key session levels. Opening-range is computed only after 15 bars.
        if EXIT_R4_ENABLED and peak>=75:
            if j>=15:
                hi=max(H[:15]);lo=min(L[:15]);r=hi-lo
                levels['or']=[hi,lo,hi+r,hi+2*r,hi+.5*r]
            for name,vals in levels.items():
                z=min(vals,key=lambda v:abs(v-H[j]))
                if abs(z-H[j])<=.5*at and H[j]>=peak-at:
                    if name not in lasttouch or j-lasttouch[name][0]>3 or abs(z-lasttouch[name][1])>.5*at:
                        lasttouch[name]=(j,z,float(L[j]),False)
                if name not in lasttouch:continue
                w,z,low,rej=lasttouch[name]
                if j-w>20 or C[j]>z+1.2*at:
                    del lasttouch[name];continue
                if C[j]<z-.25*at and C[j]<O[j] and (H[j]-C[j]>=.8*at or C[j]<low):
                    lasttouch[name]=(w,z,low,True)
                    if peak>=85 and failed_retest and weak2 and C[j]>72:
                        tighten(70.,'R4_KEY_LEVEL_RECOVERY_FAILURE')
                    if name=='gap' and peak>=110 and C[j]>.7*peak+2:
                        tighten(.7*peak,'R4_OPEN_CLOSE_LEVEL_REJECTION')
    if state is None:return row,None
    if floor is None:return None,state
    px=entry+s*floor
    if s*(px-float(state['stop']))>E:return None,dict(state,stop=float(px),stop_reason=label,exit_rule_context=rule_context)
    return None,state

def _r14_live_filter(day,d,base,audit,pos,previous,option_snapshots=None,adr=None,other_rows=(),other_pos=None):
    if not any((EXIT_R1_ENABLED,EXIT_R2_ENABLED,EXIT_R3_ENABLED,EXIT_R4_ENABLED,EXIT_X1_ENABLED,EXIT_X2_ENABLED,EXIT_X3_ENABLED,EXIT_X4_ENABLED,EXIT_X5_ENABLED,EXIT_X6_ENABLED)):return base,audit,pos
    if not base and not pos:return base,audit,pos
    adr=_r14_live_adr(day) if adr is None and EXIT_R1_ENABLED else adr
    if adr is None:adr=float('nan')
    snapshots=_r14_load_options(day,d,prefix=True) if option_snapshots is None else option_snapshots
    reservations=[r['entry_time'] for r in list(base)+list(other_rows)]
    reservations += [p['row']['entry_time'] for p in (pos,other_pos) if p]
    output=[];extended=None
    for row in base:
        candidate,active=_x2_extend(d,row,previous,reservations,True)
        tr,active=_r14_transform(d,active['row'] if active else candidate,previous,adr,snapshots,active,True)
        if tr is not None:output.append(tr)
        if active is not None:extended=active
    if extended is not None:
        if pos or other_pos:raise RuntimeError('Extension reservation overlap')
        pos=extended

    if pos and extended is None:
        tr,pos=_r14_transform(d,pos['row'],previous,adr,snapshots,pos,prefix=True)
        if tr is not None:output.append(tr)
    for tr in output:
        if tr.get('exit_rule_context'):
            _rule_diagnostic(tr,exit_context=tr['exit_rule_context'],exit_time=tr['exit_time'],exit_reason=tr['reason'])
    return output,audit,pos

def _r14_report_filter(actual,details,data_map,previous_map,days,adr_map,extra=None):
    if not any((EXIT_R1_ENABLED,EXIT_R2_ENABLED,EXIT_R3_ENABLED,EXIT_R4_ENABLED,EXIT_X1_ENABLED,EXIT_X2_ENABLED,EXIT_X3_ENABLED,EXIT_X4_ENABLED,EXIT_X5_ENABLED,EXIT_X6_ENABLED)):return actual,details
    kept=[];changed={};delta=0.;better=0;worse=0;newloss=0;snap_day=None;snapshots={};rule_stats={};premium_coverage=[0,0]
    # Load only one day of options at a time; avoid retaining the entire archive.
    for row in sorted(details,key=lambda r:(r['date'],r['entry_time'])):
        day=row['date']
        if day in days and float(row.get('mfe',0))>=75 and not str(row.get('continuation_type') or row.get('setup','')).startswith(('ICT','Re-entry')):
            if day!=snap_day:
                snapshots=_r14_load_options(day,data_map[day]);snap_day=day
            reservations=[r[0] for r in actual.get(day,[])+((extra or {}).get(day,[]))]
            candidate,_=_x2_extend(data_map[day],row,previous_map.get(day),reservations)
            with exit_rule_diagnostics() as diagnostics:
                new=_r14_transform(data_map[day],candidate,previous_map.get(day),adr_map.get(day,float('nan')),snapshots)[0]
            premium=diagnostics.get(_r14_identity(candidate),{}).get('premium',{})
            premium_coverage[0]+=1
            premium_coverage[1]+=bool(premium.get('paired_completed_minutes',0))

        else:new=row
        kept.append(new)
        if new is row:continue
        key=(day,*_pqs_key(row))
        if key in changed:raise RuntimeError('Duplicate R1-R4 identity: '+str(key))
        changed[key]=new
        diff=float(new['net'])-float(row['net']);delta+=diff;better+=diff>.005;worse+=diff<-.005;newloss+=float(row['net'])>0 and float(new['net'])<=0
        rkey=new['reason'].split('_')[0]
        # Final exit owner, never double-count overlapping rule signals.
        st=rule_stats.setdefault(rkey,dict(n=0,better=0,worse=0,delta=0.,old_w=0,old_l=0,old_flat=0,new_w=0,new_l=0,new_flat=0,l_to_w=0,w_to_l=0,loss_improved=0,win_improved=0,win_reduced=0))
        old=float(row['net']);pnl=float(new['net'])
        st['n']+=1;st['better']+=diff>.005;st['worse']+=diff<-.005;st['delta']+=diff
        st['old_w']+=old>0;st['old_l']+=old<0;st['old_flat']+=old==0
        st['new_w']+=pnl>0;st['new_l']+=pnl<0;st['new_flat']+=pnl==0
        st['l_to_w']+=old<0 and pnl>0;st['w_to_l']+=old>0 and pnl<0
        st['loss_improved']+=old<0 and diff>.005;st['win_improved']+=old>0 and diff>.005;st['win_reduced']+=old>0 and diff<-.005
        context=new.get('exit_rule_context') or {}
        print(f"RULE_EXIT_BACKTEST {day} {row['entry_time']} {row['side']} {row['setup']} rule={new['reason']} old_exit={row['exit_time']} new_exit={new['exit_time']} old_pnl={old:+.2f} new_pnl={pnl:+.2f} delta={diff:+.2f} old_mfe={float(row['mfe']):.2f} new_mfe={float(new['mfe']):.2f} evidence={json.dumps(context,sort_keys=True)}",flush=True)
    output={};matched=set()
    for day,rows in actual.items():
        output[day]=[]
        for r in rows:
            key=(day,*r[:3]);new=changed.get(key)
            if new is None:output[day].append(r);continue
            if key in matched:raise RuntimeError('Duplicate R1-R4 summary identity: '+str(key))
            matched.add(key)
            output[day].append((r[0],r[1],r[2],float(new['net']),float(new['mfe']),new['exit_time'],float(new['mfe_before_original_sl'])))
    if matched!=set(changed):raise RuntimeError('R1-R4 summary/detail mismatch')
    print('R1-R4 + X1-X6 | ON | fixed original reservations | improved:',better,'reduced:',worse,'new losses:',newloss,'PnL delta:',round(delta,2),flush=True)
    print(f'R3 PREMIUM COVERAGE | eligible_primary={premium_coverage[0]} any_valid_paired_minutes={premium_coverage[1]} no_valid_pairs={premium_coverage[0]-premium_coverage[1]} (coverage alone is not a divergence signal)',flush=True)
    for k in EXIT_RULE_NAMES:
        st=rule_stats.get(k,{})
        def v(key):return st.get(key,0)
        print(f"RULE_STATS {k} exits={v('n')} old_W/L/flat={v('old_w')}/{v('old_l')}/{v('old_flat')} new_W/L/flat={v('new_w')}/{v('new_l')}/{v('new_flat')} L_to_W={v('l_to_w')} W_to_L={v('w_to_l')} losses_improved={v('loss_improved')} wins_improved={v('win_improved')} wins_reduced={v('win_reduced')} improved={v('better')} reduced={v('worse')} net_delta={v('delta'):+.2f}",flush=True)
    return output,kept
# ---- End R1-R4 ----



# ---- Frozen Depth 3 ML + volatility exemption (fixed reservations) ----
DEPTH3_THRESHOLD = 0.6006879520165309
DEPTH3_VOLATILITY_MAX = 57.87523906250099
_DEPTH3_COLUMNS = ['side', 'minute', 'risk', 'pb', 'net1', 'body1', 'width1', 'loc1', 'range1', 'net2', 'body2', 'width2', 'loc2', 'range2', 'net3', 'body3', 'width3', 'loc3', 'range3', 'net5', 'body5', 'width5', 'loc5', 'range5', 'net8', 'body8', 'width8', 'loc8', 'range8', 'net12', 'body12', 'width12', 'loc12', 'range12', 'setup_CISD_RECLAIM', 'setup_CORE', 'setup_CORE_PB2_BOS', 'setup_FAILED_PULLBA~', 'setup_HTF_OB_TYPE_B', 'setup_ICT_IDLE', 'setup_ICT_OTE', 'setup_ICT_RECOVERY', 'setup_ICT_SECOND_EN~', 'setup_IFVG_RETEST', 'setup_REV_PB_RELEASE', 'setup_Re-entry + ne~', 'setup_SMC_NEW_DOUBLE', 'setup_SMC_NEW_EARLY~', 'setup_SMC_NEW_FVG', 'setup_SMC_NEW_RANGE', 'setup_STRUCT_REV', 'setup_SWEEP_MSS_FVG', 'setup_SWEEP_MSS_OB']
_DEPTH3_INTERCEPT = -0.5837885048783189
_DEPTH3_TREES = [[[0.0, 39, 0.5, 1, 8, 0, 1], [0.4290835031074392, 20, -0.018660807586174007, 2, 5, 0, 0], [-0.14461714008175072, 27, -0.3645967556132075, 3, 4, 0, 0], [-0.04778891423142943, 0, 0.0, 0, 0, 1, 0], [0.013836724917219762, 0, 0.0, 0, 0, 1, 0], [0.5861957564803606, 2, 14.25, 6, 7, 0, 0], [0.09413898309078705, 0, 0.0, 0, 0, 1, 0], [0.03502021336896996, 0, 0.0, 0, 0, 1, 0], [-0.9145454448131002, 11, 1.1545085032553861, 9, 10, 0, 0], [0.00528231762789037, 0, 0.0, 0, 0, 1, 0], [-1.0094356742380528, 13, 33.71260000000075, 11, 12, 0, 1], [-0.11073601740018364, 0, 0.0, 0, 0, 1, 0], [-0.034096210975051146, 0, 0.0, 0, 0, 1, 0]], [[0.0, 39, 0.5, 1, 8, 0, 1], [0.38449403872123256, 24, -0.46095634358017157, 2, 5, 0, 0], [-0.21422190790735884, 33, 31.808300781249876, 3, 4, 0, 1], [-0.050069869072753695, 0, 0.0, 0, 0, 1, 0], [0.028290761861147075, 0, 0.0, 0, 0, 1, 0], [0.5107988425508497, 2, 29.35, 6, 7, 0, 1], [0.06214581913451377, 0, 0.0, 0, 0, 1, 0], [-0.006334083152634666, 0, 0.0, 0, 0, 1, 0], [-0.854773574030757, 11, 1.1878943363702295, 9, 10, 0, 0], [-0.005603745772451754, 0, 0.0, 0, 0, 1, 0], [-0.9667238817769754, 13, 25.750195312499272, 11, 12, 0, 1], [-0.11442843800649156, 0, 0.0, 0, 0, 1, 0], [-0.05046825696405593, 0, 0.0, 0, 0, 1, 0]], [[0.0, 39, 0.5, 1, 8, 0, 1], [0.34359727865046663, 14, -0.642682072829132, 2, 5, 0, 0], [-0.41317342739972224, 29, -1.1119703413007402, 3, 4, 0, 0], [0.0026062038755713477, 0, 0.0, 0, 0, 1, 0], [-0.06098883068590652, 0, 0.0, 0, 0, 1, 0], [0.4256630674922073, 27, 0.37535736903163625, 6, 7, 0, 0], [0.01276378228649839, 0, 0.0, 0, 0, 1, 0], [0.05637463848646573, 0, 0.0, 0, 0, 1, 0], [-0.8024817474821908, 11, 1.1545085032553861, 9, 10, 0, 0], [0.005300956991991764, 0, 0.0, 0, 0, 1, 0], [-0.8917196932151701, 13, 30.775097656250182, 11, 12, 0, 1], [-0.09993503022193607, 0, 0.0, 0, 0, 1, 0], [-0.033634827222160234, 0, 0.0, 0, 0, 1, 0]], [[0.0, 39, 0.5, 1, 8, 0, 1], [0.307004333837318, 20, -0.018660807586174007, 2, 5, 0, 0], [-0.14659031165181818, 16, 1.4588490324240877, 3, 4, 0, 0], [0.023549765655034107, 0, 0.0, 0, 0, 1, 0], [-0.03239914807929311, 0, 0.0, 0, 0, 1, 0], [0.4281324100102157, 2, 14.25, 6, 7, 0, 0], [0.07316986121920309, 0, 0.0, 0, 0, 1, 0], [0.022911492736195433, 0, 0.0, 0, 0, 1, 0], [-0.7530310203202609, 11, 1.1878943363702295, 9, 10, 0, 0], [-0.00394938203607808, 0, 0.0, 0, 0, 1, 0], [-0.8591681954732764, 13, 25.750195312499272, 11, 12, 0, 1], [-0.10333541026052145, 0, 0.0, 0, 0, 1, 0], [-0.04281091070726083, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 29.35, 1, 8, 0, 1], [0.35609031350449516, 24, -0.46095634358017157, 2, 5, 0, 0], [-0.1681993455198748, 33, 31.808300781249876, 3, 4, 0, 1], [-0.0430695778885984, 0, 0.0, 0, 0, 1, 0], [0.027492648004092103, 0, 0.0, 0, 0, 1, 0], [0.46926969385385675, 24, 2.0001333511134383, 6, 7, 0, 1], [0.058557076060076964, 0, 0.0, 0, 0, 1, 0], [0.011647838791047853, 0, 0.0, 0, 0, 1, 0], [-0.566723514034389, 1, 581.0, 9, 10, 0, 0], [0.02924926323666567, 0, 0.0, 0, 0, 1, 0], [-0.6946952782581965, 11, 1.1878943363702295, 11, 12, 0, 0], [0.0005542322902400487, 0, 0.0, 0, 0, 1, 0], [-0.07867474487803813, 0, 0.0, 0, 0, 1, 0]], [[0.0, 39, 0.5, 1, 8, 0, 1], [0.25211309068945964, 14, -0.642682072829132, 2, 5, 0, 0], [-0.388017800155881, 16, 1.8389200561009529, 3, 4, 0, 1], [-0.061336727074895736, 0, 0.0, 0, 0, 1, 0], [0.0033704605753082442, 0, 0.0, 0, 0, 1, 0], [0.3205896557779256, 2, 37.724999999999994, 6, 7, 0, 1], [0.03641272929145716, 0, 0.0, 0, 0, 1, 0], [-0.03278500774886159, 0, 0.0, 0, 0, 1, 0], [-0.6661556481615101, 11, 1.1545085032553861, 9, 10, 0, 0], [0.005190432642318202, 0, 0.0, 0, 0, 1, 0], [-0.7489705881660912, 13, 30.775097656250182, 11, 12, 0, 1], [-0.0857606070161039, 0, 0.0, 0, 0, 1, 0], [-0.0241155280863434, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 29.35, 1, 8, 0, 1], [0.2887646492494184, 24, -0.46095634358017157, 2, 5, 0, 0], [-0.17188957567983265, 13, 27.462500000000546, 3, 4, 0, 1], [-0.037837939421908495, 0, 0.0, 0, 0, 1, 0], [0.03140188816252997, 0, 0.0, 0, 0, 1, 0], [0.3879102078554117, 16, 1.8147777391425948, 6, 7, 0, 1], [0.0198292839472505, 0, 0.0, 0, 0, 1, 0], [0.059226672478474476, 0, 0.0, 0, 0, 1, 0], [-0.4956686922972257, 1, 581.0, 9, 10, 0, 0], [0.027062530775882516, 0, 0.0, 0, 0, 1, 0], [-0.6169596289073661, 11, 1.1878943363702295, 11, 12, 0, 0], [0.0014772347314114744, 0, 0.0, 0, 0, 1, 0], [-0.07049533576004548, 0, 0.0, 0, 0, 1, 0]], [[0.0, 39, 0.5, 1, 8, 0, 1], [0.20519942420263285, 17, 0.4657613967022746, 2, 5, 0, 1], [-0.0020374511424902774, 1, 589.0, 3, 4, 0, 0], [0.03366959577259853, 0, 0.0, 0, 0, 1, 0], [-0.01682946235964173, 0, 0.0, 0, 0, 1, 0], [0.40373029038074765, 21, 1.6433665814574159, 6, 7, 0, 0], [-0.012674561223317303, 0, 0.0, 0, 0, 1, 0], [0.04739640158671622, 0, 0.0, 0, 0, 1, 0], [-0.5884631179092082, 13, 25.750195312499272, 9, 12, 0, 1], [-0.7628133873526937, 11, 1.1878943363702295, 10, 11, 0, 0], [-0.00833871424958251, 0, 0.0, 0, 0, 1, 0], [-0.08768145742128672, 0, 0.0, 0, 0, 1, 0], [-0.21348869871456777, 28, 40.443652343750045, 13, 14, 0, 1], [0.009846724146083986, 0, 0.0, 0, 0, 1, 0], [-0.06107496976950592, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 29.35, 1, 8, 0, 1], [0.24178445665557047, 25, -0.1874072786110207, 2, 5, 0, 0], [-0.3328388692146255, 26, 2.8037000512903156, 3, 4, 0, 0], [-0.04824734306673386, 0, 0.0, 0, 0, 1, 0], [-0.003916591287752012, 0, 0.0, 0, 0, 1, 0], [0.30579767995014157, 24, 2.0001333511134383, 6, 7, 0, 1], [0.039380862644241156, 0, 0.0, 0, 0, 1, 0], [0.0015644742345774364, 0, 0.0, 0, 0, 1, 0], [-0.43908386206157396, 1, 581.0, 9, 10, 0, 0], [0.023354502148208594, 0, 0.0, 0, 0, 1, 0], [-0.5514687166006487, 11, 1.1878943363702295, 11, 12, 0, 0], [0.0020216667263600495, 0, 0.0, 0, 0, 1, 0], [-0.06357217328784713, 0, 0.0, 0, 0, 1, 0]], [[0.0, 39, 0.5, 1, 8, 0, 1], [0.16781719365253037, 27, 0.37535736903163625, 2, 5, 0, 0], [-0.07299660768970417, 44, 0.5, 3, 4, 0, 1], [-0.022118548183623174, 0, 0.0, 0, 0, 1, 0], [0.03543276842668849, 0, 0.0, 0, 0, 1, 0], [0.31180951362097636, 33, 13.220833333333456, 6, 7, 0, 0], [-0.02844882333944168, 0, 0.0, 0, 0, 1, 0], [0.040809131077033406, 0, 0.0, 0, 0, 1, 0], [-0.5223858974903539, 13, 25.750195312499272, 9, 12, 0, 1], [-0.6996284680813064, 11, 1.1878943363702295, 10, 11, 0, 0], [-0.007990565431471548, 0, 0.0, 0, 0, 1, 0], [-0.08108399902447631, 0, 0.0, 0, 0, 1, 0], [-0.16216234512499964, 28, 40.443652343750045, 13, 14, 0, 1], [0.013420754059520144, 0, 0.0, 0, 0, 1, 0], [-0.05606660506957733, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 29.35, 1, 8, 0, 1], [0.20080927804349244, 25, -0.1874072786110207, 2, 5, 0, 0], [-0.31481877831927696, 26, 2.8037000512903156, 3, 4, 0, 0], [-0.045796291746745627, 0, 0.0, 0, 0, 1, 0], [-0.003632968682962219, 0, 0.0, 0, 0, 1, 0], [0.2581538588245533, 11, 1.7006429761396822, 6, 7, 0, 1], [0.01636876661072315, 0, 0.0, 0, 0, 1, 0], [0.05545301354072594, 0, 0.0, 0, 0, 1, 0], [-0.39008249758678104, 2, 30.0, 9, 12, 0, 1], [-0.519294162828588, 11, 1.1878943363702295, 10, 11, 0, 0], [-0.002742625377330748, 0, 0.0, 0, 0, 1, 0], [-0.06029750539659204, 0, 0.0, 0, 0, 1, 0], [0.11303015220442152, 2, 37.724999999999994, 13, 14, 0, 1], [0.047811160182636, 0, 0.0, 0, 0, 1, 0], [-0.033369201570851194, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 29.35, 1, 8, 0, 1], [0.18118881950734494, 24, -0.46095634358017157, 2, 5, 0, 0], [-0.17350403455519703, 33, 31.808300781249876, 3, 4, 0, 1], [-0.04098379206197697, 0, 0.0, 0, 0, 1, 0], [0.02265572857244201, 0, 0.0, 0, 0, 1, 0], [0.2579103975924949, 24, 1.3787630060535934, 6, 7, 0, 1], [0.04156950968191895, 0, 0.0, 0, 0, 1, 0], [0.0055004103188858984, 0, 0.0, 0, 0, 1, 0], [-0.36194561722956065, 18, 19.966666666666548, 9, 12, 0, 0], [-0.7139490229237425, 8, 9.699999999998909, 10, 11, 0, 0], [-0.007691952091853424, 0, 0.0, 0, 0, 1, 0], [-0.07967882577933162, 0, 0.0, 0, 0, 1, 0], [-0.1593540924922473, 30, 0.09087700398315218, 13, 14, 0, 1], [-0.04031738234527442, 0, 0.0, 0, 0, 1, 0], [0.010584899957696872, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 29.35, 1, 8, 0, 1], [0.1638708184599053, 20, -0.018660807586174007, 2, 5, 0, 0], [-0.1382032357595463, 16, 1.4588490324240877, 3, 4, 0, 0], [0.024454946837808703, 0, 0.0, 0, 0, 1, 0], [-0.0321593928956121, 0, 0.0, 0, 0, 1, 0], [0.24720749071468653, 24, 1.3787630060535934, 6, 7, 0, 1], [0.04285126308838512, 0, 0.0, 0, 0, 1, 0], [0.0022863492502459572, 0, 0.0, 0, 0, 1, 0], [-0.33873623445629364, 1, 581.0, 9, 10, 0, 0], [0.02035010392517335, 0, 0.0, 0, 0, 1, 0], [-0.4391131735397831, 11, 1.1878943363702295, 11, 12, 0, 0], [0.005321398099158912, 0, 0.0, 0, 0, 1, 0], [-0.052066044636393576, 0, 0.0, 0, 0, 1, 0]], [[0.0, 39, 0.5, 1, 8, 0, 1], [0.11321038370572367, 17, 0.4657613967022746, 2, 5, 0, 1], [-0.05354583500454486, 12, 0.34654949959897513, 3, 4, 0, 1], [0.006438739362756348, 0, 0.0, 0, 0, 1, 0], [-0.045695996107926955, 0, 0.0, 0, 0, 1, 0], [0.27428570467149116, 32, 0.8422561872937501, 6, 7, 0, 1], [0.041310244155604546, 0, 0.0, 0, 0, 1, 0], [-0.00034583182959345416, 0, 0.0, 0, 0, 1, 0], [-0.40595711846911164, 13, 25.750195312499272, 9, 12, 0, 1], [-0.5915870638772384, 11, 1.1878943363702295, 10, 11, 0, 0], [-0.004648337099905086, 0, 0.0, 0, 0, 1, 0], [-0.07049219280892192, 0, 0.0, 0, 0, 1, 0], [-0.06714885243074724, 28, 40.443652343750045, 13, 14, 0, 1], [0.021812784055621818, 0, 0.0, 0, 0, 1, 0], [-0.04904027244911582, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 24.8, 1, 8, 0, 1], [0.16463809800754048, 4, 0.5947192643582261, 2, 5, 0, 1], [0.05071581377288964, 2, 21.5, 3, 4, 0, 1], [-0.004703139363360461, 0, 0.0, 0, 0, 1, 0], [0.05665243144577051, 0, 0.0, 0, 0, 1, 0], [0.4310766431596654, 27, 0.919950322901147, 6, 7, 0, 1], [0.06044035818144475, 0, 0.0, 0, 0, 1, 0], [-0.026454340650019833, 0, 0.0, 0, 0, 1, 0], [-0.2608642373556705, 18, 19.966666666666548, 9, 12, 0, 0], [-0.613233524843924, 8, 9.475000000000364, 10, 11, 0, 0], [0.002104766836352828, 0, 0.0, 0, 0, 1, 0], [-0.0713770652969922, 0, 0.0, 0, 0, 1, 0], [-0.10247734805735056, 9, -0.11750246440616235, 13, 14, 0, 0], [-0.042122122424213045, 0, 0.0, 0, 0, 1, 0], [0.009164721960448556, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 14.45, 1, 8, 0, 0], [0.2835560847359228, 14, 0.46002945860515854, 2, 5, 0, 0], [-0.04696567448179421, 31, 3.7431875772252825, 3, 4, 0, 1], [-0.028732750971936855, 0, 0.0, 0, 0, 1, 0], [0.04746001949056595, 0, 0.0, 0, 0, 1, 0], [0.5046903877204949, 21, 2.294355264103757, 6, 7, 0, 0], [0.08771753072410851, 0, 0.0, 0, 0, 1, 0], [0.012693274730409154, 0, 0.0, 0, 0, 1, 0], [-0.14059110982919637, 1, 584.5, 9, 12, 0, 0], [0.23680677091133404, 26, 1.6775418473268529, 10, 11, 0, 0], [-0.003943048895496384, 0, 0.0, 0, 0, 1, 0], [0.04436870224997501, 0, 0.0, 0, 0, 1, 0], [-0.26676490592261426, 18, 17.858333333333576, 13, 14, 0, 0], [-0.05384337615245593, 0, 0.0, 0, 0, 1, 0], [-0.01426269170382471, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 24.8, 1, 8, 0, 1], [0.14682264851021343, 10, 0.6011396011395788, 2, 5, 0, 1], [0.06125484243466708, 12, 0.2958165304692769, 3, 4, 0, 0], [0.023917905902962916, 0, 0.0, 0, 0, 1, 0], [-0.010213168812151873, 0, 0.0, 0, 0, 1, 0], [0.4851919008630863, 26, 3.2077560496581414, 6, 7, 0, 1], [0.06785232539353779, 0, 0.0, 0, 0, 1, 0], [-0.002339129633588433, 0, 0.0, 0, 0, 1, 0], [-0.2313787617329567, 9, -0.11750246440616235, 9, 12, 0, 0], [-0.48568043266820154, 17, -0.7680774069299403, 10, 11, 0, 0], [-0.006247009383584494, 0, 0.0, 0, 0, 1, 0], [-0.07556578545974274, 0, 0.0, 0, 0, 1, 0], [-0.05318733507364207, 10, 0.11186593224609855, 13, 14, 0, 0], [0.04334263960448282, 0, 0.0, 0, 0, 1, 0], [-0.021833518664897605, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 14.45, 1, 6, 0, 0], [0.25422513595476115, 20, -0.19016813882235178, 2, 3, 0, 0], [-0.038495745432845126, 0, 0.0, 0, 0, 1, 0], [0.3453601695959428, 16, 1.531548648487313, 4, 5, 0, 0], [-0.002758442118846124, 0, 0.0, 0, 0, 1, 0], [0.048033171331387375, 0, 0.0, 0, 0, 1, 0], [-0.12294227345435679, 1, 584.5, 7, 10, 0, 0], [0.21638635242643853, 17, 0.0999130585986294, 8, 9, 0, 0], [-0.01517729556528296, 0, 0.0, 0, 0, 1, 0], [0.03460862795013623, 0, 0.0, 0, 0, 1, 0], [-0.2384327293048591, 30, 0.35947101663021774, 11, 12, 0, 1], [-0.028113839883141395, 0, 0.0, 0, 0, 1, 0], [0.03534013269812874, 0, 0.0, 0, 0, 1, 0]], [[0.0, 27, -0.5400843719014301, 1, 6, 0, 0], [-0.4293332439260291, 27, -0.778528051271769, 2, 5, 0, 1], [-0.12101074969894568, 16, 1.9999999999998639, 3, 4, 0, 1], [0.029550313630895587, 0, 0.0, 0, 0, 1, 0], [-0.05931366967688398, 0, 0.0, 0, 0, 1, 0], [-0.07012424316919956, 0, 0.0, 0, 0, 1, 0], [0.05775263857170284, 2, 14.45, 7, 10, 0, 0], [0.269301169484834, 16, 1.531548648487313, 8, 9, 0, 0], [-0.011257033110128972, 0, 0.0, 0, 0, 1, 0], [0.04219696260987016, 0, 0.0, 0, 0, 1, 0], [-0.046805318812395094, 18, 17.858333333333576, 11, 12, 0, 0], [-0.04410954300746464, 0, 0.0, 0, 0, 1, 0], [0.006667132167067644, 0, 0.0, 0, 0, 1, 0]], [[0.0, 27, -0.5400843719014301, 1, 6, 0, 0], [-0.4096220270245333, 16, 1.9189370605112492, 2, 5, 0, 1], [-0.09744983954702954, 27, -0.778528051271769, 3, 4, 0, 1], [0.03022609358107824, 0, 0.0, 0, 0, 1, 0], [-0.05489358014964593, 0, 0.0, 0, 0, 1, 0], [-0.06556085348091702, 0, 0.0, 0, 0, 1, 0], [0.05183163085613562, 26, 2.8807756527296444, 7, 10, 0, 1], [0.17233351863875188, 11, 1.3523049819567476, 8, 9, 0, 0], [0.037208305977764526, 0, 0.0, 0, 0, 1, 0], [-0.0013624317744238851, 0, 0.0, 0, 0, 1, 0], [-0.11155542458037453, 12, 0.7471391840402635, 11, 12, 0, 1], [-0.023875266435013004, 0, 0.0, 0, 0, 1, 0], [0.029339397508796047, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 24.8, 1, 8, 0, 1], [0.11583572356161523, 10, 0.6011396011395788, 2, 5, 0, 1], [0.038769558923687705, 11, 1.5547671284396656, 3, 4, 0, 1], [0.013583766881384582, 0, 0.0, 0, 0, 1, 0], [-0.024768170656714772, 0, 0.0, 0, 0, 1, 0], [0.42444657955551074, 30, 0.2606845750110012, 6, 7, 0, 1], [0.061733625135441075, 0, 0.0, 0, 0, 1, 0], [-0.005638628009119516, 0, 0.0, 0, 0, 1, 0], [-0.19127548905625516, 18, 19.966666666666548, 9, 12, 0, 0], [-0.5114950515668993, 13, 14.25, 10, 11, 0, 0], [-0.007871762421776207, 0, 0.0, 0, 0, 1, 0], [-0.07470703355157726, 0, 0.0, 0, 0, 1, 0], [-0.058267161144450054, 8, 23.550195312500364, 13, 14, 0, 0], [0.02244004033376952, 0, 0.0, 0, 0, 1, 0], [-0.020488357941283432, 0, 0.0, 0, 0, 1, 0]], [[0.0, 20, 0.0009709437090594693, 1, 6, 0, 0], [-0.23533812377072866, 25, 0.1099156941193512, 2, 5, 0, 1], [-0.3217676301233765, 30, -0.051503722554491274, 3, 4, 0, 1], [-0.008532879319691452, 0, 0.0, 0, 0, 1, 0], [-0.06419593973129094, 0, 0.0, 0, 0, 1, 0], [0.03206265377674499, 0, 0.0, 0, 0, 1, 0], [0.08228868013842532, 19, 0.329943630852902, 7, 10, 0, 0], [0.4998162941140696, 14, 0.30322058751919, 8, 9, 0, 1], [0.06943586902594474, 0, 0.0, 0, 0, 1, 0], [-0.0010557283614040225, 0, 0.0, 0, 0, 1, 0], [0.013883560471995968, 27, 0.5397807161057768, 11, 12, 0, 0], [-0.02073622067971717, 0, 0.0, 0, 0, 1, 0], [0.01458115464852209, 0, 0.0, 0, 0, 1, 0]], [[0.0, 27, -0.5400843719014301, 1, 6, 0, 0], [-0.3683563480651699, 27, -0.778528051271769, 2, 5, 0, 1], [-0.07940844433855437, 16, 1.9999999999998639, 3, 4, 0, 1], [0.02900035522375795, 0, 0.0, 0, 0, 1, 0], [-0.05364055990965813, 0, 0.0, 0, 0, 1, 0], [-0.06375700087486258, 0, 0.0, 0, 0, 1, 0], [0.04494578118088209, 2, 8.075, 7, 10, 0, 0], [0.4848912231683838, 18, 14.291666666667272, 8, 9, 0, 1], [0.014744663515849464, 0, 0.0, 0, 0, 1, 0], [0.06100821579693183, 0, 0.0, 0, 0, 1, 0], [0.0009572465650395871, 4, -0.4362606232292609, 11, 12, 0, 0], [0.03846747822562431, 0, 0.0, 0, 0, 1, 0], [-0.006428168827477577, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 29.35, 1, 8, 0, 1], [0.08818875449234133, 16, 1.8147777391425948, 2, 5, 0, 1], [-0.029809622049664156, 16, 1.354697052968816, 3, 4, 0, 0], [0.0315997598943406, 0, 0.0, 0, 0, 1, 0], [-0.016567878976298443, 0, 0.0, 0, 0, 1, 0], [0.23844199690107226, 13, 31.34960937499909, 6, 7, 0, 1], [0.03734157639958444, 0, 0.0, 0, 0, 1, 0], [-0.02204806322594201, 0, 0.0, 0, 0, 1, 0], [-0.1998138193916399, 18, 19.450000000000728, 9, 12, 0, 0], [-0.5233163768805341, 8, 9.699999999998909, 10, 11, 0, 0], [0.004856500619255391, 0, 0.0, 0, 0, 1, 0], [-0.06289846648466084, 0, 0.0, 0, 0, 1, 0], [-0.0531910984541638, 8, 34.0498046875, 13, 14, 0, 1], [0.013450187577241904, 0, 0.0, 0, 0, 1, 0], [-0.03851662775140576, 0, 0.0, 0, 0, 1, 0]], [[0.0, 27, -0.5400843719014301, 1, 8, 0, 0], [-0.3471886167346984, 1, 626.0, 2, 5, 0, 0], [-0.019008804446983055, 22, -0.8330993079575266, 3, 4, 0, 0], [0.04403952837594627, 0, 0.0, 0, 0, 1, 0], [-0.03793757810709312, 0, 0.0, 0, 0, 1, 0], [-0.5677816821833396, 28, 15.637475585937182, 6, 7, 0, 0], [-0.00979252623818032, 0, 0.0, 0, 0, 1, 0], [-0.06387545241143441, 0, 0.0, 0, 0, 1, 0], [0.04151726633479077, 32, -0.01462864965513343, 9, 12, 0, 0], [0.3075776302206049, 24, -1.2260794862226976, 10, 11, 0, 0], [-0.028825216976434448, 0, 0.0, 0, 0, 1, 0], [0.052601106041121476, 0, 0.0, 0, 0, 1, 0], [-0.025368795202814886, 22, 0.10712184063294561, 13, 14, 0, 0], [-0.04417545198908843, 0, 0.0, 0, 0, 1, 0], [0.004268762556141656, 0, 0.0, 0, 0, 1, 0]], [[0.0, 39, 0.5, 1, 8, 0, 1], [0.05729818379698751, 15, -0.253381145201081, 2, 5, 0, 0], [-0.35083136718666347, 16, 1.8389200561009529, 3, 4, 0, 1], [-0.06426599286493229, 0, 0.0, 0, 0, 1, 0], [0.012496736357690618, 0, 0.0, 0, 0, 1, 0], [0.09795179787633117, 2, 8.075, 6, 7, 0, 0], [0.04533410420299617, 0, 0.0, 0, 0, 1, 0], [0.005490175359660722, 0, 0.0, 0, 0, 1, 0], [-0.24406542886044613, 9, -1.0731059555622924, 9, 12, 0, 0], [0.22570249415079352, 15, -0.5482308422096259, 10, 11, 0, 0], [-0.023158362187415023, 0, 0.0, 0, 0, 1, 0], [0.051413519694197565, 0, 0.0, 0, 0, 1, 0], [-0.3616161749671319, 11, 1.1878943363702295, 13, 14, 0, 0], [0.011438109612424694, 0, 0.0, 0, 0, 1, 0], [-0.05090006898853943, 0, 0.0, 0, 0, 1, 0]], [[0.0, 27, -0.5400843719014301, 1, 6, 0, 0], [-0.3221725504674381, 16, 1.9189370605112492, 2, 5, 0, 1], [-0.03565686861184457, 19, -1.4901012321709461, 3, 4, 0, 0], [0.036544670186810235, 0, 0.0, 0, 0, 1, 0], [-0.04247429109691035, 0, 0.0, 0, 0, 1, 0], [-0.057402152168260695, 0, 0.0, 0, 0, 1, 0], [0.036202626819816744, 4, -0.4362606232292609, 7, 10, 0, 0], [0.36388275851969487, 30, 0.05533451869333567, 8, 9, 0, 0], [-0.02908038541648982, 0, 0.0, 0, 0, 1, 0], [0.06309441834515492, 0, 0.0, 0, 0, 1, 0], [-0.016737100053041076, 32, -0.25100570554815854, 11, 12, 0, 0], [0.04331312638197791, 0, 0.0, 0, 0, 1, 0], [-0.008124307444313935, 0, 0.0, 0, 0, 1, 0]], [[0.0, 20, 0.0009709437090594693, 1, 8, 0, 0], [-0.19468375812655445, 20, -0.13328361227499358, 2, 5, 0, 1], [-0.008447470266625371, 21, 2.3028358704771112, 3, 4, 0, 0], [0.04006627035175134, 0, 0.0, 0, 0, 1, 0], [-0.03416411803061018, 0, 0.0, 0, 0, 1, 0], [-0.4676818800434206, 25, 0.05547805173847297, 6, 7, 0, 1], [-0.06105839352317758, 0, 0.0, 0, 0, 1, 0], [0.006927644885978833, 0, 0.0, 0, 0, 1, 0], [0.06625689748226327, 19, 0.329943630852902, 9, 12, 0, 0], [0.44913774757148334, 14, 0.30322058751919, 10, 11, 0, 1], [0.06321813475921036, 0, 0.0, 0, 0, 1, 0], [-0.002416786925736908, 0, 0.0, 0, 0, 1, 0], [0.0033586765118736187, 27, 0.5397807161057768, 13, 14, 0, 0], [-0.019885079469928835, 0, 0.0, 0, 0, 1, 0], [0.01239977265023016, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 8.075, 1, 4, 0, 0], [0.3689374937391129, 13, 12.01299999999992, 2, 3, 0, 0], [0.0017661948285196912, 0, 0.0, 0, 0, 1, 0], [0.053941144054575264, 0, 0.0, 0, 0, 1, 0], [-0.0414117986781812, 1, 583.5, 5, 8, 0, 0], [0.19058736361018966, 12, 0.29936214160810454, 6, 7, 0, 0], [0.04416316469240033, 0, 0.0, 0, 0, 1, 0], [-0.008097955368354484, 0, 0.0, 0, 0, 1, 0], [-0.10826522042365548, 12, 0.5706251215116785, 9, 10, 0, 1], [-0.022937848616497572, 0, 0.0, 0, 0, 1, 0], [0.013869312240145586, 0, 0.0, 0, 0, 1, 0]], [[0.0, 25, -0.1874072786110207, 1, 6, 0, 0], [-0.3121409158488986, 13, 24.700000000001637, 2, 5, 0, 1], [-0.5469399846488917, 28, 17.74067382812541, 3, 4, 0, 0], [-0.000809751879324535, 0, 0.0, 0, 0, 1, 0], [-0.07446102593277688, 0, 0.0, 0, 0, 1, 0], [0.010154292015959873, 0, 0.0, 0, 0, 1, 0], [0.03773188480780172, 29, -1.359627379069814, 7, 8, 0, 0], [0.05996161920406147, 0, 0.0, 0, 0, 1, 0], [-0.006662440697352724, 1, 583.5, 9, 10, 0, 0], [0.025876882157596582, 0, 0.0, 0, 0, 1, 0], [-0.008121778276595194, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 14.45, 1, 8, 0, 0], [0.16250283789395856, 15, 0.15110282718853335, 2, 5, 0, 0], [-0.08568970855288723, 32, 0.16930229366165198, 3, 4, 0, 1], [0.024097521980373363, 0, 0.0, 0, 0, 1, 0], [-0.04050497186011605, 0, 0.0, 0, 0, 1, 0], [0.32997913107279636, 21, 2.294355264103757, 6, 7, 0, 0], [0.06751727104156695, 0, 0.0, 0, 0, 1, 0], [-0.0006492629506023495, 0, 0.0, 0, 0, 1, 0], [-0.07827108629687252, 18, 17.858333333333576, 9, 12, 0, 0], [-0.3521785268305488, 8, 9.699999999998909, 10, 11, 0, 0], [0.01855005520857919, 0, 0.0, 0, 0, 1, 0], [-0.05017087208632626, 0, 0.0, 0, 0, 1, 0], [0.0023789398658922638, 17, 0.4657613967022746, 13, 14, 0, 1], [-0.014401975467952667, 0, 0.0, 0, 0, 1, 0], [0.01944299315853633, 0, 0.0, 0, 0, 1, 0]], [[0.0, 25, -0.1874072786110207, 1, 6, 0, 0], [-0.29182810509241286, 22, -0.8536366805352193, 2, 3, 0, 0], [0.018333324950781188, 0, 0.0, 0, 0, 1, 0], [-0.4731441165590454, 15, 0.07674868858699321, 4, 5, 0, 1], [-0.05867728990726491, 0, 0.0, 0, 0, 1, 0], [-0.006769141010949317, 0, 0.0, 0, 0, 1, 0], [0.036184976092912095, 29, -1.359627379069814, 7, 8, 0, 0], [0.055253628086395085, 0, 0.0, 0, 0, 1, 0], [-0.005077183846253335, 0, 0.0, 9, 10, 0, 1], [-0.013079772630112714, 0, 0.0, 0, 0, 1, 0], [0.013406870914713277, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 8.075, 1, 4, 0, 0], [0.3391462297938615, 33, 13.891250000000369, 2, 3, 0, 0], [0.0008697217556914189, 0, 0.0, 0, 0, 1, 0], [0.05143444773767371, 0, 0.0, 0, 0, 1, 0], [-0.03398586588243932, 16, 1.354697052968816, 5, 8, 0, 0], [0.23204510313649526, 33, 36.27006666666573, 6, 7, 0, 1], [0.054159395538849756, 0, 0.0, 0, 0, 1, 0], [-0.01903783373256389, 0, 0.0, 0, 0, 1, 0], [-0.08226594558665958, 30, 0.1034688387652237, 9, 10, 0, 1], [-0.02476691648640835, 0, 0.0, 0, 0, 1, 0], [0.006788370014610988, 0, 0.0, 0, 0, 1, 0]], [[0.0, 21, 3.090686627206385, 1, 8, 0, 1], [0.03667274542857226, 18, 24.675000000000487, 2, 5, 0, 1], [-0.07978736189481918, 32, 0.61984551027176, 3, 4, 0, 1], [-0.025337836292439454, 0, 0.0, 0, 0, 1, 0], [0.0198808703467108, 0, 0.0, 0, 0, 1, 0], [0.19016150763746312, 24, 1.830100678144822, 6, 7, 0, 1], [0.029298119172256207, 0, 0.0, 0, 0, 1, 0], [-0.0273468039185292, 0, 0.0, 0, 0, 1, 0], [-0.29041300887714633, 33, 20.30208333333355, 9, 10, 0, 0], [0.02266225447656633, 0, 0.0, 0, 0, 1, 0], [-0.5562484282501758, 16, 2.2652277555500886, 11, 12, 0, 1], [-0.010047208172084925, 0, 0.0, 0, 0, 1, 0], [-0.07863959079810852, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 14.45, 1, 8, 0, 0], [0.14973084444880944, 16, 1.531548648487313, 2, 5, 0, 0], [-0.14420791349698417, 27, 0.5547022909256676, 3, 4, 0, 1], [-0.035161704131290515, 0, 0.0, 0, 0, 1, 0], [0.024379530433014645, 0, 0.0, 0, 0, 1, 0], [0.27769893924140626, 21, 2.294355264103757, 6, 7, 0, 0], [0.05936033070284222, 0, 0.0, 0, 0, 1, 0], [-0.0033139765331886848, 0, 0.0, 0, 0, 1, 0], [-0.07078273568447659, 31, 3.2650293608882857, 9, 12, 0, 1], [0.05250745632394202, 31, 3.1542171933979892, 10, 11, 0, 1], [-0.0015924862039975185, 0, 0.0, 0, 0, 1, 0], [0.055124528641406934, 0, 0.0, 0, 0, 1, 0], [-0.22341014933421635, 26, 3.8638750047559105, 13, 14, 0, 1], [-0.03693327387282099, 0, 0.0, 0, 0, 1, 0], [0.013775780820668729, 0, 0.0, 0, 0, 1, 0]], [[0.0, 44, 0.5, 1, 8, 0, 1], [-0.03679707209613162, 25, 0.0757615817365873, 2, 5, 0, 0], [-0.21645478466898785, 13, 25.0, 3, 4, 0, 1], [-0.04100778463043449, 0, 0.0, 0, 0, 1, 0], [0.005330309063038791, 0, 0.0, 0, 0, 1, 0], [0.07291143359587066, 25, 0.1508412576886255, 6, 7, 0, 0], [0.04240045418980675, 0, 0.0, 0, 0, 1, 0], [-0.002541125308152481, 0, 0.0, 0, 0, 1, 0], [0.2742313614795752, 16, 1.531548648487313, 9, 10, 0, 0], [-0.01902997519444038, 0, 0.0, 0, 0, 1, 0], [0.5306789787101238, 28, 23.049975585936863, 11, 12, 0, 1], [0.06789129252446585, 0, 0.0, 0, 0, 1, 0], [0.013207702582095152, 0, 0.0, 0, 0, 1, 0]], [[0.0, 21, 3.090686627206385, 1, 8, 0, 1], [0.036221677598683326, 9, 1.1384149131263217, 2, 5, 0, 1], [-0.01972953355270505, 4, 0.26051551918420074, 3, 4, 0, 1], [0.011224146643691198, 0, 0.0, 0, 0, 1, 0], [-0.019935754935015208, 0, 0.0, 0, 0, 1, 0], [0.3423311006059173, 2, 23.3, 6, 7, 0, 1], [0.05092978815500585, 0, 0.0, 0, 0, 1, 0], [-0.010625430033830386, 0, 0.0, 0, 0, 1, 0], [-0.2721208389563785, 33, 20.30208333333355, 9, 10, 0, 0], [0.021681719859257268, 0, 0.0, 0, 0, 1, 0], [-0.5273161852749051, 16, 2.2652277555500886, 11, 12, 0, 1], [-0.008803142098489867, 0, 0.0, 0, 0, 1, 0], [-0.07541116828058374, 0, 0.0, 0, 0, 1, 0]], [[0.0, 44, 0.5, 1, 8, 0, 1], [-0.034645664561682034, 25, 0.0757615817365873, 2, 5, 0, 0], [-0.20141874871942353, 13, 25.0, 3, 4, 0, 1], [-0.03829858877869481, 0, 0.0, 0, 0, 1, 0], [0.004817059286704672, 0, 0.0, 0, 0, 1, 0], [0.06654251062282138, 13, 11.412500000000364, 6, 7, 0, 0], [-0.04408818377055107, 0, 0.0, 0, 0, 1, 0], [0.012370786787271179, 0, 0.0, 0, 0, 1, 0], [0.2630160435470988, 16, 1.531548648487313, 9, 10, 0, 0], [-0.017364595424200692, 0, 0.0, 0, 0, 1, 0], [0.5020286176826955, 2, 13.8, 11, 12, 0, 1], [0.06452909862648316, 0, 0.0, 0, 0, 1, 0], [0.012454009941435897, 0, 0.0, 0, 0, 1, 0]], [[0.0, 24, 1.9910965222082542, 1, 8, 0, 1], [0.05455907541433107, 30, 0.16774384677997706, 2, 5, 0, 1], [-0.04640240097256309, 18, 24.675000000000487, 3, 4, 0, 1], [-0.021432594351842357, 0, 0.0, 0, 0, 1, 0], [0.01900680620638909, 0, 0.0, 0, 0, 1, 0], [0.2749662826518742, 21, 1.5841566077307108, 6, 7, 0, 0], [-0.02693113064929388, 0, 0.0, 0, 0, 1, 0], [0.04063865066190159, 0, 0.0, 0, 0, 1, 0], [-0.17731838578196743, 26, 3.8376275878064874, 9, 12, 0, 1], [-0.41613853946062607, 15, 0.3197136848406477, 10, 11, 0, 0], [-0.0012551318214402607, 0, 0.0, 0, 0, 1, 0], [-0.06889348896985044, 0, 0.0, 0, 0, 1, 0], [0.20114562260096633, 12, 0.4587106261124737, 13, 14, 0, 1], [0.047967596162760424, 0, 0.0, 0, 0, 1, 0], [-0.01631083765991273, 0, 0.0, 0, 0, 1, 0]], [[0.0, 7, 0.22648811987727835, 1, 8, 0, 1], [-0.08862337496963898, 12, 0.36459261116350794, 2, 5, 0, 1], [0.01859215573245936, 17, 0.43268335315279177, 3, 4, 0, 1], [-0.006126191803668809, 0, 0.0, 0, 0, 1, 0], [0.05906453556369207, 0, 0.0, 0, 0, 1, 0], [-0.41234271925650146, 12, 0.5066266421961587, 6, 7, 0, 1], [-0.06620112905761232, 0, 0.0, 0, 0, 1, 0], [-0.0017646609740402275, 0, 0.0, 0, 0, 1, 0], [0.10669322478377512, 7, 0.5043692010740316, 9, 12, 0, 0], [0.3806818656351552, 32, 0.7570945262496692, 10, 11, 0, 1], [0.056703565791192526, 0, 0.0, 0, 0, 1, 0], [-0.014065773857698423, 0, 0.0, 0, 0, 1, 0], [-0.025833123633608217, 22, -0.13728289508481673, 13, 14, 0, 0], [-0.05345415990204649, 0, 0.0, 0, 0, 1, 0], [0.006028712775411085, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 14.45, 1, 8, 0, 0], [0.14051240321262448, 31, 3.5534033330931862, 2, 5, 0, 1], [-0.015476609738788748, 14, 0.6606218998777948, 3, 4, 0, 1], [-0.022388515906456283, 0, 0.0, 0, 0, 1, 0], [0.025299179535491087, 0, 0.0, 0, 0, 1, 0], [0.3816353341551505, 25, 0.28439618204842343, 6, 7, 0, 1], [0.0569742891787268, 0, 0.0, 0, 0, 1, 0], [-0.007165708707953692, 0, 0.0, 0, 0, 1, 0], [-0.06502286575744415, 2, 16.35, 9, 12, 0, 0], [-0.3939395511090797, 12, 0.18117071923840872, 10, 11, 0, 0], [0.00426664122130213, 0, 0.0, 0, 0, 1, 0], [-0.0596149848722372, 0, 0.0, 0, 0, 1, 0], [-0.012003335153335171, 9, -0.11750246440616235, 13, 14, 0, 0], [-0.025574061083991063, 0, 0.0, 0, 0, 1, 0], [0.009028211707076163, 0, 0.0, 0, 0, 1, 0]], [[0.0, 44, 0.5, 1, 8, 0, 1], [-0.035515190540439404, 25, 0.0757615817365873, 2, 5, 0, 0], [-0.1830654797377375, 18, 13.308333333334303, 3, 4, 0, 0], [0.029355529232941952, 0, 0.0, 0, 0, 1, 0], [-0.026733041725858615, 0, 0.0, 0, 0, 1, 0], [0.05300255229399039, 25, 0.1508412576886255, 6, 7, 0, 0], [0.037492768865748365, 0, 0.0, 0, 0, 1, 0], [-0.003689864150579864, 0, 0.0, 0, 0, 1, 0], [0.25443422953624195, 16, 1.531548648487313, 9, 10, 0, 0], [-0.015440124481831782, 0, 0.0, 0, 0, 1, 0], [0.4759589143788475, 28, 23.049975585936863, 11, 12, 0, 1], [0.06071750301115334, 0, 0.0, 0, 0, 1, 0], [0.012107352965860322, 0, 0.0, 0, 0, 1, 0]], [[0.0, 28, 11.7218749999995, 1, 4, 0, 0], [-0.2860449213083294, 20, 0.11648901810179524, 2, 3, 0, 0], [0.021486617087375676, 0, 0.0, 0, 0, 1, 0], [-0.05641395410261037, 0, 0.0, 0, 0, 1, 0], [0.031018275642659316, 23, 14.509999999999128, 5, 8, 0, 0], [0.41547764115592056, 11, 1.5547671284396656, 6, 7, 0, 1], [0.061069876002426964, 0, 0.0, 0, 0, 1, 0], [-0.00761470046330459, 0, 0.0, 0, 0, 1, 0], [-0.02796270007686655, 33, 21.95006510416685, 9, 10, 0, 0], [-0.02477272962243945, 0, 0.0, 0, 0, 1, 0], [0.005396037684369559, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 24.8, 1, 6, 0, 1], [0.07332859064800742, 32, 0.9365858925019549, 2, 5, 0, 1], [0.11376665185419563, 4, 0.71976614096485, 3, 4, 0, 1], [0.0023994815060330273, 0, 0.0, 0, 0, 1, 0], [0.05596743248696391, 0, 0.0, 0, 0, 1, 0], [-0.0404116747157294, 0, 0.0, 0, 0, 1, 0], [-0.11084457689739748, 7, -0.708836047970794, 7, 10, 0, 0], [0.1913273145758898, 26, 3.1417132269739403, 8, 9, 0, 1], [0.04267724116231839, 0, 0.0, 0, 0, 1, 0], [-0.028737915131316377, 0, 0.0, 0, 0, 1, 0], [-0.21046624997373223, 22, 0.4498142529883509, 11, 12, 0, 0], [-0.040710073001087616, 0, 0.0, 0, 0, 1, 0], [-0.0019964303742730145, 0, 0.0, 0, 0, 1, 0]], [[0.0, 16, 2.344973605189693, 1, 8, 0, 1], [0.030812510719814206, 9, 1.144787995792922, 2, 5, 0, 1], [-0.03047591499640951, 11, 1.3571051191242929, 3, 4, 0, 0], [0.010431251217107768, 0, 0.0, 0, 0, 1, 0], [-0.015951628581608694, 0, 0.0, 0, 0, 1, 0], [0.4166824653157849, 25, 0.307473598700256, 6, 7, 0, 1], [0.0639439238215771, 0, 0.0, 0, 0, 1, 0], [-0.007755255070656786, 0, 0.0, 0, 0, 1, 0], [-0.2685524778715437, 4, 0.21311073172338635, 9, 10, 0, 0], [0.017589009349195963, 0, 0.0, 0, 0, 1, 0], [-0.05237428466359362, 0, 0.0, 0, 0, 1, 0]], [[0.0, 11, 1.8000045452405935, 1, 6, 0, 1], [-0.03130582689326797, 1, 854.0, 2, 5, 0, 1], [0.0005470583008440848, 11, 1.5547671284396656, 3, 4, 0, 1], [0.007411646648026626, 0, 0.0, 0, 0, 1, 0], [-0.020343966229121744, 0, 0.0, 0, 0, 1, 0], [-0.04601510191844199, 0, 0.0, 0, 0, 1, 0], [0.240886112160591, 15, 0.2693998195776619, 7, 8, 0, 0], [0.055529616170126916, 0, 0.0, 0, 0, 1, 0], [-0.07290768670519852, 32, 0.8104522777117373, 9, 10, 0, 0], [0.022602810425887646, 0, 0.0, 0, 0, 1, 0], [-0.03249128696620382, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 8.075, 1, 4, 0, 0], [0.28830096734092375, 33, 13.891250000000369, 2, 3, 0, 0], [-0.0017895862767099758, 0, 0.0, 0, 0, 1, 0], [0.046148438961088015, 0, 0.0, 0, 0, 1, 0], [-0.026498299049488687, 33, 13.40435000000025, 5, 8, 0, 0], [-0.32047555512645104, 27, 0.25507011809545366, 6, 7, 0, 0], [0.02143137146930525, 0, 0.0, 0, 0, 1, 0], [-0.05198422480275691, 0, 0.0, 0, 0, 1, 0], [0.009898613237208446, 13, 14.25, 9, 10, 0, 0], [0.03703186760413185, 0, 0.0, 0, 0, 1, 0], [-0.00480439652047544, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 37.724999999999994, 1, 6, 0, 1], [0.02255458910232329, 2, 30.0, 2, 5, 0, 1], [-0.0073902809523508865, 11, 1.8000045452405935, 3, 4, 0, 1], [-0.004588700112305689, 0, 0.0, 0, 0, 1, 0], [0.02813564096826763, 0, 0.0, 0, 0, 1, 0], [0.04307233191960627, 0, 0.0, 0, 0, 1, 0], [-0.034173039732779485, 0, 0.0, 0, 0, 1, 0]], [[0.0, 16, 2.344973605189693, 1, 8, 0, 1], [0.030569835400978577, 9, 1.144787995792922, 2, 5, 0, 1], [-0.02709904357217053, 13, 14.012500000000728, 3, 4, 0, 0], [0.020119928284109124, 0, 0.0, 0, 0, 1, 0], [-0.009396168045251833, 0, 0.0, 0, 0, 1, 0], [0.3943838514550884, 20, 0.39597327572621965, 6, 7, 0, 1], [0.06413435779246952, 0, 0.0, 0, 0, 1, 0], [-0.0016423727167176388, 0, 0.0, 0, 0, 1, 0], [-0.25058133765265994, 4, 0.21311073172338635, 9, 10, 0, 0], [0.01609541921484475, 0, 0.0, 0, 0, 1, 0], [-0.048812163661829805, 0, 0.0, 0, 0, 1, 0]], [[0.0, 28, 11.7218749999995, 1, 4, 0, 0], [-0.2595616165380835, 20, 0.11648901810179524, 2, 3, 0, 0], [0.01938893481549843, 0, 0.0, 0, 0, 1, 0], [-0.05125529835410371, 0, 0.0, 0, 0, 1, 0], [0.03019441611778219, 23, 14.509999999999128, 5, 8, 0, 0], [0.3584738321873937, 8, 13.200000000000728, 6, 7, 0, 1], [0.05735153231740353, 0, 0.0, 0, 0, 1, 0], [-0.007738112382500073, 0, 0.0, 0, 0, 1, 0], [-0.020674069664429126, 23, 15.924999999999635, 9, 10, 0, 0], [-0.043377527690139694, 0, 0.0, 0, 0, 1, 0], [0.0019094434703641973, 0, 0.0, 0, 0, 1, 0]], [[0.0, 20, 0.6410138736102772, 1, 8, 0, 1], [0.021561662505391526, 10, 0.597371237538796, 2, 5, 0, 1], [-0.025872577116060717, 4, 0.26051551918420074, 3, 4, 0, 1], [0.008613615465356597, 0, 0.0, 0, 0, 1, 0], [-0.018800963724331224, 0, 0.0, 0, 0, 1, 0], [0.29804168914942153, 16, 2.344973605189693, 6, 7, 0, 1], [0.05108506413595803, 0, 0.0, 0, 0, 1, 0], [-0.01813318455564669, 0, 0.0, 0, 0, 1, 0], [-0.03458993415141863, 0, 0.0, 0, 0, 1, 0]], [[0.0, 7, 0.22648811987727835, 1, 8, 0, 1], [-0.07706452515233439, 4, -0.05611613389295508, 2, 5, 0, 1], [0.06751179493250406, 26, 2.353203494490012, 3, 4, 0, 0], [0.03766507556966503, 0, 0.0, 0, 0, 1, 0], [-0.007873355766282066, 0, 0.0, 0, 0, 1, 0], [-0.2911350011415897, 29, 1.2393457887695327, 6, 7, 0, 1], [-0.050193078531753046, 0, 0.0, 0, 0, 1, 0], [0.004443762510612874, 0, 0.0, 0, 0, 1, 0], [0.09677477510692575, 7, 0.5043692010740316, 9, 12, 0, 0], [0.3511022876101217, 32, 0.7570945262496692, 10, 11, 0, 1], [0.05250315460312857, 0, 0.0, 0, 0, 1, 0], [-0.013715351638085807, 0, 0.0, 0, 0, 1, 0], [-0.027090620341210025, 27, 0.31256871235842987, 13, 14, 0, 0], [-0.032472970872547344, 0, 0.0, 0, 0, 1, 0], [0.009697354683410089, 0, 0.0, 0, 0, 1, 0]], [[0.0, 44, 0.5, 1, 8, 0, 1], [-0.029445058685297537, 25, 0.0757615817365873, 2, 5, 0, 0], [-0.17054877588727102, 24, -0.04222363841890671, 3, 4, 0, 1], [-0.0010618166565012292, 0, 0.0, 0, 0, 1, 0], [-0.046028278796313084, 0, 0.0, 0, 0, 1, 0], [0.05476628371876127, 25, 0.1508412576886255, 6, 7, 0, 0], [0.03574349659443079, 0, 0.0, 0, 0, 1, 0], [-0.003056191168457697, 0, 0.0, 0, 0, 1, 0], [0.23078471773137083, 24, 0.5471960086193598, 9, 12, 0, 1], [0.42429102176208094, 24, -0.8837890438566283, 10, 11, 0, 0], [0.010831814181913197, 0, 0.0, 0, 0, 1, 0], [0.0550071324983196, 0, 0.0, 0, 0, 1, 0], [-0.017468599777779464, 0, 0.0, 0, 0, 1, 0]], [[0.0, 33, 13.40435000000025, 1, 6, 0, 0], [-0.21878486182687218, 27, 0.6693723312921541, 2, 5, 0, 1], [0.0408971507217228, 4, -0.22112476660833102, 3, 4, 0, 0], [-0.0422559869047814, 0, 0.0, 0, 0, 1, 0], [0.03408129799616818, 0, 0.0, 0, 0, 1, 0], [-0.057702518261910224, 0, 0.0, 0, 0, 1, 0], [0.034481837207663076, 13, 14.012500000000728, 7, 10, 0, 0], [0.3849419559146287, 10, 0.34522600876874965, 8, 9, 0, 1], [0.05874344590621231, 0, 0.0, 0, 0, 1, 0], [-0.02182323638778423, 0, 0.0, 0, 0, 1, 0], [-0.023947342574250855, 33, 21.729166666666664, 11, 12, 0, 0], [-0.0309021196936876, 0, 0.0, 0, 0, 1, 0], [0.006514954285047135, 0, 0.0, 0, 0, 1, 0]], [[0.0, 26, 4.172011598919074, 1, 8, 0, 1], [-0.025770324443663315, 25, 0.3303829394145661, 2, 5, 0, 1], [0.03534862876553956, 30, 0.17831405335621983, 3, 4, 0, 1], [-0.004327220212551468, 0, 0.0, 0, 0, 1, 0], [0.024491129713295864, 0, 0.0, 0, 0, 1, 0], [-0.33546569677010923, 29, 2.0533376265169014, 6, 7, 0, 1], [0.002886418922584004, 0, 0.0, 0, 0, 1, 0], [-0.06998500482536812, 0, 0.0, 0, 0, 1, 0], [0.26545861371056506, 35, 0.5, 9, 10, 0, 0], [-0.015707595479339326, 0, 0.0, 0, 0, 1, 0], [0.051630939761154654, 0, 0.0, 0, 0, 1, 0]], [[0.0, 7, 0.22648811987727835, 1, 8, 0, 1], [-0.07401543892180468, 4, 0.26051551918420074, 2, 5, 0, 1], [0.01219440737138122, 4, 0.07724908145077325, 3, 4, 0, 1], [-0.006624086464682823, 0, 0.0, 0, 0, 1, 0], [0.03916514925437231, 0, 0.0, 0, 0, 1, 0], [-0.41350178512696306, 10, 0.4673790078645831, 6, 7, 0, 1], [-0.05696451136413586, 0, 0.0, 0, 0, 1, 0], [0.006236123247581444, 0, 0.0, 0, 0, 1, 0], [0.08972786810786919, 1, 756.5, 9, 12, 0, 1], [-0.02113346984364885, 33, 38.01044921874973, 10, 11, 0, 1], [-0.018648016046666934, 0, 0.0, 0, 0, 1, 0], [0.03432575283526116, 0, 0.0, 0, 0, 1, 0], [0.3784867054578777, 29, 3.0426166623372337, 13, 14, 0, 1], [0.06874823226026883, 0, 0.0, 0, 0, 1, 0], [-0.035747718004461276, 0, 0.0, 0, 0, 1, 0]], [[0.0, 33, 13.40435000000025, 1, 6, 0, 0], [-0.2145047387771843, 31, 2.8953824475704213, 2, 3, 0, 0], [0.018534287621572144, 0, 0.0, 0, 0, 1, 0], [-0.39887194356776084, 13, 12.475100000000566, 4, 5, 0, 1], [-0.06129054029099071, 0, 0.0, 0, 0, 1, 0], [0.0037308776289946, 0, 0.0, 0, 0, 1, 0], [0.03246627101801801, 28, 17.862500000000182, 7, 10, 0, 0], [0.2921359769896396, 31, 3.523320485039914, 8, 9, 0, 1], [-0.007262950363527563, 0, 0.0, 0, 0, 1, 0], [0.06106892185412949, 0, 0.0, 0, 0, 1, 0], [-0.03776854320185768, 33, 21.95006510416685, 11, 12, 0, 0], [-0.04551069585587105, 0, 0.0, 0, 0, 1, 0], [0.004987853043812715, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 37.724999999999994, 1, 6, 0, 1], [0.020618541052504893, 2, 30.0, 2, 5, 0, 1], [-0.00740708830747453, 16, 1.8147777391425948, 3, 4, 0, 1], [-0.009921266933960324, 0, 0.0, 0, 0, 1, 0], [0.010227240717726741, 0, 0.0, 0, 0, 1, 0], [0.03996164114897252, 0, 0.0, 0, 0, 1, 0], [-0.03332350401061398, 0, 0.0, 0, 0, 1, 0]], [[0.0, 20, 0.6410138736102772, 1, 8, 0, 1], [0.019597818587526353, 1, 573.0, 2, 5, 0, 0], [0.2815190142671709, 0, 0.0, 3, 4, 0, 1], [-0.00020445971119182208, 0, 0.0, 0, 0, 1, 0], [0.05035800672948081, 0, 0.0, 0, 0, 1, 0], [-0.024481892992025925, 21, 1.9934675899305465, 6, 7, 0, 0], [-0.021677436589020157, 0, 0.0, 0, 0, 1, 0], [0.004359578991287262, 0, 0.0, 0, 0, 1, 0], [-0.03422629456536347, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 14.45, 1, 6, 0, 0], [0.12138883868495877, 14, -0.4604582319366932, 2, 3, 0, 0], [-0.028887369955321214, 0, 0.0, 0, 0, 1, 0], [0.1969986046333002, 31, 3.5534033330931862, 4, 5, 0, 1], [0.0023698011871578243, 0, 0.0, 0, 0, 1, 0], [0.044395220740248036, 0, 0.0, 0, 0, 1, 0], [-0.05492417765186779, 2, 16.924999999999997, 7, 10, 0, 0], [-0.32898430024059877, 17, 0.23253470317808095, 8, 9, 0, 0], [0.01545862190769776, 0, 0.0, 0, 0, 1, 0], [-0.05846955105656805, 0, 0.0, 0, 0, 1, 0], [0.0010492726592637705, 9, -0.11750246440616235, 11, 12, 0, 0], [-0.021756830295148077, 0, 0.0, 0, 0, 1, 0], [0.009282244966702479, 0, 0.0, 0, 0, 1, 0]], [[0.0, 21, 3.090686627206385, 1, 8, 0, 1], [0.027602237805078707, 21, 2.8098599325506077, 2, 5, 0, 1], [-0.018920211935676716, 4, -0.448033954189894, 3, 4, 0, 0], [0.029695695108079907, 0, 0.0, 0, 0, 1, 0], [-0.00862485566554683, 0, 0.0, 0, 0, 1, 0], [0.283365318640948, 1, 618.0, 6, 7, 0, 0], [-0.04440347006502898, 0, 0.0, 0, 0, 1, 0], [0.06045429096792059, 0, 0.0, 0, 0, 1, 0], [-0.2255680584404449, 33, 20.30208333333355, 9, 10, 0, 0], [0.023343608544758695, 0, 0.0, 0, 0, 1, 0], [-0.4754386215071997, 16, 2.2652277555500886, 11, 12, 0, 1], [-0.007581013161239346, 0, 0.0, 0, 0, 1, 0], [-0.06864695165760518, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 24.424999999999997, 1, 6, 0, 0], [0.06668631544995308, 2, 21.85, 2, 5, 0, 1], [0.0042769506094417955, 4, 0.6406351209970949, 3, 4, 0, 1], [-0.008080221092593013, 0, 0.0, 0, 0, 1, 0], [0.027158733604301495, 0, 0.0, 0, 0, 1, 0], [0.04939168598775535, 0, 0.0, 0, 0, 1, 0], [-0.09797796028778132, 16, 2.0028091464906064, 7, 10, 0, 1], [0.008817348746419824, 21, 1.9757443989981374, 8, 9, 0, 0], [-0.02390586599661251, 0, 0.0, 0, 0, 1, 0], [0.021865145978106276, 0, 0.0, 0, 0, 1, 0], [-0.3346925205479582, 23, 30.234921875000147, 11, 12, 0, 1], [-0.06351630133131042, 0, 0.0, 0, 0, 1, 0], [0.014276566204803567, 0, 0.0, 0, 0, 1, 0]], [[0.0, 24, 1.9910965222082542, 1, 8, 0, 1], [0.043766704068557344, 18, 24.675000000000487, 2, 5, 0, 1], [-0.07316974581080972, 32, 0.6164630197644034, 3, 4, 0, 1], [-0.020303531791656476, 0, 0.0, 0, 0, 1, 0], [0.023239801210759206, 0, 0.0, 0, 0, 1, 0], [0.17774697689079907, 18, 33.07506510416715, 6, 7, 0, 0], [0.047867012380670926, 0, 0.0, 0, 0, 1, 0], [-0.004385320066174687, 0, 0.0, 0, 0, 1, 0], [-0.14620318992713846, 26, 3.8376275878064874, 9, 12, 0, 1], [-0.36773190925494637, 3, 1.5, 10, 11, 0, 1], [-0.05275146826568377, 0, 0.0, 0, 0, 1, 0], [0.016342314585752384, 0, 0.0, 0, 0, 1, 0], [0.19864378558758947, 13, 27.68750000000091, 13, 14, 0, 1], [0.04013718568929657, 0, 0.0, 0, 0, 1, 0], [-0.018059279026696306, 0, 0.0, 0, 0, 1, 0]], [[0.0, 44, 0.5, 1, 8, 0, 1], [-0.029711932321602838, 0, 0.0, 2, 5, 0, 1], [-0.12441684422670168, 10, 0.4673790078645831, 3, 4, 0, 1], [-0.02536507124951889, 0, 0.0, 0, 0, 1, 0], [0.020466768314755267, 0, 0.0, 0, 0, 1, 0], [0.07880251119088487, 15, 0.3375467715680298, 6, 7, 0, 1], [0.023801542688034295, 0, 0.0, 0, 0, 1, 0], [-0.02137876527507224, 0, 0.0, 0, 0, 1, 0], [0.22219405117337096, 16, 1.531548648487313, 9, 10, 0, 0], [-0.014331515078198296, 0, 0.0, 0, 0, 1, 0], [0.42217836057584357, 2, 13.8, 11, 12, 0, 1], [0.05482418700234598, 0, 0.0, 0, 0, 1, 0], [0.009893871407005459, 0, 0.0, 0, 0, 1, 0]], [[0.0, 4, 0.8917873545744206, 1, 8, 0, 1], [0.0198025024669005, 12, 0.7164240592595801, 2, 5, 0, 1], [-0.03280769800381506, 4, 0.3109356451909918, 3, 4, 0, 1], [0.005688750268401278, 0, 0.0, 0, 0, 1, 0], [-0.023985463280829507, 0, 0.0, 0, 0, 1, 0], [0.2167574435063712, 16, 1.6291352326924382, 6, 7, 0, 0], [-0.017568052895074026, 0, 0.0, 0, 0, 1, 0], [0.04504061598536463, 0, 0.0, 0, 0, 1, 0], [-0.03303690224782508, 0, 0.0, 0, 0, 1, 0]], [[0.0, 44, 0.5, 1, 8, 0, 1], [-0.028046345196671596, 17, 0.02035263434730531, 2, 5, 0, 0], [-0.18523952060737744, 9, -1.0731059555622924, 3, 4, 0, 0], [0.028495379272865457, 0, 0.0, 0, 0, 1, 0], [-0.031417705496529814, 0, 0.0, 0, 0, 1, 0], [0.031911853582602324, 4, -0.4362606232292609, 6, 7, 0, 0], [0.05004513124515626, 0, 0.0, 0, 0, 1, 0], [-0.0024235102680420628, 0, 0.0, 0, 0, 1, 0], [0.21376548341594193, 24, 0.5471960086193598, 9, 12, 0, 1], [0.3954378266033154, 24, -0.8837890438566283, 10, 11, 0, 0], [0.009082791211548208, 0, 0.0, 0, 0, 1, 0], [0.05235974899040929, 0, 0.0, 0, 0, 1, 0], [-0.01694054934870138, 0, 0.0, 0, 0, 1, 0]], [[0.0, 16, 1.354697052968816, 1, 8, 0, 0], [0.18407875713112368, 33, 36.27006666666573, 2, 5, 0, 1], [0.4373365298509298, 23, 17.184840000000623, 3, 4, 0, 0], [-0.011158641329305517, 0, 0.0, 0, 0, 1, 0], [0.07729267317139905, 0, 0.0, 0, 0, 1, 0], [-0.18344688962727723, 8, 47.32500000000073, 6, 7, 0, 1], [-0.04062052407972546, 0, 0.0, 0, 0, 1, 0], [0.011732358085132785, 0, 0.0, 0, 0, 1, 0], [-0.03169347137284273, 2, 8.075, 9, 10, 0, 0], [0.03433753161545882, 0, 0.0, 0, 0, 1, 0], [-0.06739463302751446, 16, 1.6555086630574238, 11, 12, 0, 0], [-0.026042500480579846, 0, 0.0, 0, 0, 1, 0], [0.0018687900420882118, 0, 0.0, 0, 0, 1, 0]], [[0.0, 33, 13.40435000000025, 1, 6, 0, 0], [-0.20206836616385462, 27, 0.6693723312921541, 2, 5, 0, 1], [0.05643731017935047, 4, -0.22112476660833102, 3, 4, 0, 0], [-0.03914266686927694, 0, 0.0, 0, 0, 1, 0], [0.03357048478677851, 0, 0.0, 0, 0, 1, 0], [-0.05602678249676059, 0, 0.0, 0, 0, 1, 0], [0.03355270486107495, 13, 14.25, 7, 10, 0, 0], [0.3498780587887751, 1, 729.0, 8, 9, 0, 1], [0.003776314140289415, 0, 0.0, 0, 0, 1, 0], [0.07395404619747235, 0, 0.0, 0, 0, 1, 0], [-0.021994231750279945, 33, 21.622716666666292, 11, 12, 0, 0], [-0.030351124272552606, 0, 0.0, 0, 0, 1, 0], [0.006107196214279492, 0, 0.0, 0, 0, 1, 0]], [[0.0, 7, 0.22648811987727835, 1, 8, 0, 1], [-0.06781020703248386, 12, 0.36459261116350794, 2, 5, 0, 1], [0.03063010986791534, 17, 0.43268335315279177, 3, 4, 0, 1], [-0.003997674754291167, 0, 0.0, 0, 0, 1, 0], [0.05214021247833606, 0, 0.0, 0, 0, 1, 0], [-0.36534321856903246, 25, 0.354382398785696, 6, 7, 0, 1], [-0.0502205147958622, 0, 0.0, 0, 0, 1, 0], [0.0108984426215599, 0, 0.0, 0, 0, 1, 0], [0.08798712306300409, 7, 0.5043692010740316, 9, 12, 0, 0], [0.32234385574054475, 32, 0.30100020123912, 10, 11, 0, 0], [0.06297661440286834, 0, 0.0, 0, 0, 1, 0], [0.003439956639129382, 0, 0.0, 0, 0, 1, 0], [-0.02705812939146183, 28, 23.137499999999214, 13, 14, 0, 0], [0.0186252534301609, 0, 0.0, 0, 0, 1, 0], [-0.018498656598426432, 0, 0.0, 0, 0, 1, 0]], [[0.0, 33, 14.44584960937512, 1, 6, 0, 0], [-0.18169343310954883, 30, -0.00219942462308, 2, 3, 0, 0], [0.025387335467942158, 0, 0.0, 0, 0, 1, 0], [-0.3201078242796958, 14, 0.6189679062960578, 4, 5, 0, 0], [-0.06091993522956951, 0, 0.0, 0, 0, 1, 0], [-0.0009985519043844478, 0, 0.0, 0, 0, 1, 0], [0.037551810363223546, 28, 17.862500000000182, 7, 10, 0, 0], [0.3219006254139014, 31, 2.9669809354602146, 8, 9, 0, 0], [-0.014759971311728314, 0, 0.0, 0, 0, 1, 0], [0.04884058050595656, 0, 0.0, 0, 0, 1, 0], [-0.029886334361571832, 33, 21.95006510416685, 11, 12, 0, 0], [-0.04057452732247712, 0, 0.0, 0, 0, 1, 0], [0.004759698194331953, 0, 0.0, 0, 0, 1, 0]], [[0.0, 18, 59.38386666666702, 1, 8, 0, 1], [0.02443950760034771, 18, 29.983528645833452, 2, 5, 0, 1], [-0.042235157132995624, 28, 29.656124999999747, 3, 4, 0, 1], [0.0018905477268673703, 0, 0.0, 0, 0, 1, 0], [-0.035033526667050834, 0, 0.0, 0, 0, 1, 0], [0.18892226097153106, 18, 33.07506510416715, 6, 7, 0, 0], [0.06908392914766388, 0, 0.0, 0, 0, 1, 0], [-0.0001646022926463817, 0, 0.0, 0, 0, 1, 0], [-0.027367895542221257, 0, 0.0, 0, 0, 1, 0]], [[0.0, 21, 3.090686627206385, 1, 8, 0, 1], [0.029869748799330048, 18, 24.675000000000487, 2, 5, 0, 1], [-0.05564054964386451, 23, 26.710078124998837, 3, 4, 0, 1], [0.000321055606561619, 0, 0.0, 0, 0, 1, 0], [-0.04952799332695064, 0, 0.0, 0, 0, 1, 0], [0.1381716726675547, 18, 33.07506510416715, 6, 7, 0, 0], [0.03552884469840183, 0, 0.0, 0, 0, 1, 0], [-0.00350293316851811, 0, 0.0, 0, 0, 1, 0], [-0.21182890107984143, 33, 20.30208333333355, 9, 10, 0, 0], [0.021205848023989404, 0, 0.0, 0, 0, 1, 0], [-0.44410495789034266, 16, 2.2652277555500886, 11, 12, 0, 1], [-0.006547885223290716, 0, 0.0, 0, 0, 1, 0], [-0.06495540183433433, 0, 0.0, 0, 0, 1, 0]], [[0.0, 22, -0.34621791181133144, 1, 8, 0, 0], [-0.17122813938567386, 9, -1.0891519125023044, 2, 5, 0, 0], [0.25775710539901125, 33, 21.527115885416457, 3, 4, 0, 0], [-0.021818294779940867, 0, 0.0, 0, 0, 1, 0], [0.045554038078420525, 0, 0.0, 0, 0, 1, 0], [-0.3640822959408231, 1, 587.0, 6, 7, 0, 0], [0.008966082570815668, 0, 0.0, 0, 0, 1, 0], [-0.05192978407088951, 0, 0.0, 0, 0, 1, 0], [0.033895769281674336, 32, -0.25100570554815854, 9, 12, 0, 0], [0.4496059682020001, 7, 0.4846582544689749, 10, 11, 0, 1], [0.06248208339258196, 0, 0.0, 0, 0, 1, 0], [-0.0020130791799928723, 0, 0.0, 0, 0, 1, 0], [-0.01777416102541702, 4, -0.4362606232292609, 13, 14, 0, 0], [0.03403769584233678, 0, 0.0, 0, 0, 1, 0], [-0.007095691793980919, 0, 0.0, 0, 0, 1, 0]], [[0.0, 25, -0.1874072786110207, 1, 6, 0, 0], [-0.20979527705622072, 22, -0.8536366805352193, 2, 3, 0, 0], [0.024562084491278863, 0, 0.0, 0, 0, 1, 0], [-0.4034932276679209, 16, 1.579575102006025, 4, 5, 0, 0], [-0.0035506546945160452, 0, 0.0, 0, 0, 1, 0], [-0.05208564554054074, 0, 0.0, 0, 0, 1, 0], [0.029769913144057802, 29, -1.359627379069814, 7, 8, 0, 0], [0.05137531567762163, 0, 0.0, 0, 0, 1, 0], [-0.009117597523365968, 1, 583.5, 9, 10, 0, 0], [0.019307760332995003, 0, 0.0, 0, 0, 1, 0], [-0.00674337061390996, 0, 0.0, 0, 0, 1, 0]], [[0.0, 7, 0.20277382954086476, 1, 8, 0, 1], [-0.06807013809945285, 7, 0.009869352424845237, 2, 5, 0, 1], [0.012616374682286123, 26, 3.9534717885684767, 3, 4, 0, 1], [-0.005594997708684404, 0, 0.0, 0, 0, 1, 0], [0.04115003150044401, 0, 0.0, 0, 0, 1, 0], [-0.41188214649536575, 9, 0.7281982019919937, 6, 7, 0, 1], [-0.059455236436032455, 0, 0.0, 0, 0, 1, 0], [0.004827368308446481, 0, 0.0, 0, 0, 1, 0], [0.08436813063428136, 1, 756.5, 9, 12, 0, 1], [-0.023333077733169817, 33, 38.01044921874973, 10, 11, 0, 1], [-0.016854357795668958, 0, 0.0, 0, 0, 1, 0], [0.029713783903299, 0, 0.0, 0, 0, 1, 0], [0.36369090605979476, 29, 3.0426166623372337, 13, 14, 0, 1], [0.0648339530273442, 0, 0.0, 0, 0, 1, 0], [-0.03404796408377814, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 37.724999999999994, 1, 8, 0, 1], [0.021803175526401663, 16, 1.354697052968816, 2, 5, 0, 0], [0.24701760929250563, 15, -0.009949486719956954, 3, 4, 0, 0], [-0.01303793156795349, 0, 0.0, 0, 0, 1, 0], [0.04211927786364311, 0, 0.0, 0, 0, 1, 0], [-0.019858857487501387, 16, 1.8147777391425948, 6, 7, 0, 0], [-0.013562478961967077, 0, 0.0, 0, 0, 1, 0], [0.008681940283021368, 0, 0.0, 0, 0, 1, 0], [-0.029830256243858762, 0, 0.0, 0, 0, 1, 0]], [[0.0, 20, 0.6410138736102772, 1, 8, 0, 1], [0.020564971276971388, 1, 567.0, 2, 5, 0, 0], [0.3363722427094076, 0, 0.0, 3, 4, 0, 1], [0.0028924249313757966, 0, 0.0, 0, 0, 1, 0], [0.051807650710693334, 0, 0.0, 0, 0, 1, 0], [-0.011913137463559476, 28, 52.38127441406232, 6, 7, 0, 1], [0.0022781238294548407, 0, 0.0, 0, 0, 1, 0], [-0.042360426693423776, 0, 0.0, 0, 0, 1, 0], [-0.031070428724531918, 0, 0.0, 0, 0, 1, 0]], [[0.0, 33, 13.40435000000025, 1, 6, 0, 0], [-0.1912566546712423, 27, 0.6693723312921541, 2, 5, 0, 1], [0.0567142996956292, 4, -0.22112476660833102, 3, 4, 0, 0], [-0.03641470963763674, 0, 0.0, 0, 0, 1, 0], [0.03144685821071142, 0, 0.0, 0, 0, 1, 0], [-0.05329406568642534, 0, 0.0, 0, 0, 1, 0], [0.03039019137806606, 13, 14.25, 7, 10, 0, 0], [0.3217196365486337, 28, 16.015624999999545, 8, 9, 0, 0], [0.06049851569736175, 0, 0.0, 0, 0, 1, 0], [-0.0053395841446019845, 0, 0.0, 0, 0, 1, 0], [-0.02102757715498761, 33, 21.622716666666292, 11, 12, 0, 0], [-0.027975504857253215, 0, 0.0, 0, 0, 1, 0], [0.005472118004492887, 0, 0.0, 0, 0, 1, 0]], [[0.0, 2, 14.45, 1, 6, 0, 0], [0.11126560314913027, 19, -0.3928070589606706, 2, 3, 0, 0], [-0.02286479930762674, 0, 0.0, 0, 0, 1, 0], [0.1977834280700442, 32, 0.19109019551238493, 4, 5, 0, 0], [0.06178163362620112, 0, 0.0, 0, 0, 1, 0], [0.0036332269584478123, 0, 0.0, 0, 0, 1, 0], [-0.04865528352975565, 31, 3.2650293608882857, 7, 10, 0, 1], [0.05561140606027132, 31, 3.1542171933979892, 8, 9, 0, 1], [-0.0013304829720511223, 0, 0.0, 0, 0, 1, 0], [0.054526746067784626, 0, 0.0, 0, 0, 1, 0], [-0.18020660368041683, 26, 3.8638750047559105, 11, 12, 0, 1], [-0.031894142273708584, 0, 0.0, 0, 0, 1, 0], [0.0150443198660542, 0, 0.0, 0, 0, 1, 0]], [[0.0, 33, 14.44584960937512, 1, 6, 0, 0], [-0.1727311518191389, 31, 2.8953824475704213, 2, 3, 0, 0], [0.02089391408128196, 0, 0.0, 0, 0, 1, 0], [-0.3375038382203184, 13, 12.475100000000566, 4, 5, 0, 1], [-0.053142216407763336, 0, 0.0, 0, 0, 1, 0], [-0.00030326829843533003, 0, 0.0, 0, 0, 1, 0], [0.03422513753315141, 33, 15.270751953125, 7, 8, 0, 0], [0.05288249428367453, 0, 0.0, 0, 0, 1, 0], [0.00036002657681522243, 21, 3.1167536704455863, 9, 10, 0, 1], [0.003837587383581052, 0, 0.0, 0, 0, 1, 0], [-0.031692381030472776, 0, 0.0, 0, 0, 1, 0]]]

def _depth3_score(f):
    import math
    x=[f.get(k,0.) for k in _DEPTH3_COLUMNS]
    z=_DEPTH3_INTERCEPT
    for tree in _DEPTH3_TREES:
        i=0
        while not tree[i][5]:
            v,k,cut,left,right,leaf,missing=tree[i]
            a=x[k]
            i=left if (missing if math.isnan(a) else a<=cut) else right
        z+=tree[i][0]
    return 1/(1+math.exp(-z))

def _depth3_features(row,d):
    o,h,l,c,t,ix=d
    dt=pd.Timestamp(row['date']+' '+row['signal_time'])
    frame=pd.DataFrame(dict(open=o,high=h,low=l,close=c),
        index=pd.to_datetime([row['date']+' '+v for v in t]))
    a=frame.resample('5min',origin='start_day',offset='15min',label='right',closed='left').agg(
        dict(open='first',high='max',low='min',close='last')).dropna().loc[:dt]
    if a.empty:return None
    o,h,l,c=(a[k].to_numpy() for k in ('open','high','low','close'))
    side=1 if row['side']=='CE' else -1
    setup='CORE_PB2_BOS' if row.get('post_bos_pb2')==True else row['setup']
    setup={'REVERSAL_PULLBACK_RELEASE':'REV_PB_RELEASE','STRUCTURE_REVERSAL':'STRUCT_REV',
        'open_price_pullback_1':'OPEN_PB_1','open_price_pullback_2':'OPEN_PB_2',
        'HTF_OB_SWEEP_PULLBACK':'HTF_OB_TYPE_B'}.get(setup,setup)
    if len(setup)>14:setup=setup[:13]+'~'
    f=dict(side=side,minute=dt.hour*60+dt.minute,
        risk=float(f"{abs(row['entry']-row['sl']):.2f}"),pb=int(row['pullback']))
    f['setup_'+setup]=1.
    for n in (1,2,3,5,8,12):
        k=min(n,len(c));rr=max((h[-k:]-l[-k:]).mean(),.01)
        hi=max(h[-k:]);lo=min(l[-k:])
        f.update({f'net{n}':side*(c[-1]-o[-k])/rr,
            f'body{n}':side*np.mean(c[-k:]-o[-k:])/rr,
            f'width{n}':(hi-lo)/rr,
            f'loc{n}':side*(2*c[-1]-hi-lo)/max(hi-lo,.01),
            f'range{n}':rr})
    return f

def _depth3_decision(row,d):
    f=_depth3_features(row,d)
    if f is None:return False,None,None
    z=_quarter_models(row['date'])['depth3']['model']
    score=_pqs_predict(z,f) if z is not None else _depth3_score(f)
    limit=z['limit'] if z is not None else DEPTH3_THRESHOLD
    return score>=limit and f['range5']<=DEPTH3_VOLATILITY_MAX,score,f['range5']

def _depth3_live_filter(d,base,audit,pos,enabled=True):
    """Keep shadow reservations; veto broker-facing entry using completed bars."""
    if not enabled:return base,audit,pos
    def key(r):return (r['date'],r['entry_time'],r['side'],r['setup'])
    decisions={}
    def check(r):
        k=key(r)
        if k not in decisions:decisions[k]=_depth3_decision(r,d)
        return decisions[k]
    kept=[r for r in base if not check(r)[0]]
    if pos and check(pos['row'])[0]:pos=None
    result=[]
    for r in audit:
        if r.get('decision') in ('ENTER','SWITCH'):
            blocked,score,vol=check(r)
            if blocked:
                r=dict(r,decision='VIRTUAL_DEPTH3',depth3_score=score,depth3_range5=vol)
        result.append(r)
    return kept,result,pos

def _depth3_report_filter(actual,extra,primary,ict,data_map,days):
    blocked=set(); kept=[]; losses=winners=0;delta=0.
    for row in primary+ict:
        day=row['date']
        if day not in days:
            kept.append(row);continue
        reject,score,vol=_depth3_decision(row,data_map[day])
        if not reject:
            kept.append(row);continue
        key=(day,row['entry_time'],row['side'],row['setup'])
        blocked.add(key)
        pnl=float(row['net']);losses+=pnl<0;winners+=pnl>0;delta-=pnl
        print(f"DEPTH3_BLOCK {key} score={score:.8f} range5={vol:.5f} shadow_pnl={pnl:+.2f}",flush=True)
    def filtered(mapping):
        return {day:[r for r in rows if (day,*r[:3]) not in blocked] for day,rows in mapping.items()}
    aa,ee=filtered(actual),filtered(extra)
    removed=sum(map(len,actual.values()))+sum(map(len,extra.values()))-sum(map(len,aa.values()))-sum(map(len,ee.values()))
    if removed!=len(blocked):raise RuntimeError('Depth3 summary/detail mismatch')
    print(f'DEPTH3 | fixed reservations | losses blocked={losses} winners blocked={winners} PnL delta={delta:+.2f}',flush=True)
    return aa,ee,kept


# ---- Unified quarterly champion/challenger (2027 onward) ----
# Historical baseline is intentionally unchanged. No fit in the minute loop.
_QUARTER_OVERRIDE = None
_QUARTER_CACHE = {}
_QUARTER_DAY_PIN = {}
_QUARTER_PIN_MANIFEST = {}
_QUARTER_KEYS = ('ict','pqs','depth3')

def _quarter_path(q):
    return Path(__file__).parent/'ml_quarterly'/f'{q}.json'

def _quarter_start(q):
    if len(q)!=6 or q[4]!='Q' or q[-1] not in '1234' or not q[:4].isdigit():
        raise ValueError('Use YYYYQ1 ... YYYYQ4')
    return pd.Timestamp(year=int(q[:4]),month=1+3*(int(q[-1])-1),day=1)

def _quarter_existing():
    return {k:dict(method='EXISTING',version='LEGACY',model=None) for k in _QUARTER_KEYS}

def _quarter_manifest(day):
    q=_pqs_quarter(day)
    if q<'2027Q1':return None
    for path in sorted(_quarter_path(q).parent.glob('????Q?.json'),reverse=True):
        if path.stem>q or path.stem<'2027Q1':continue
        try:
            stamp=path.stat().st_mtime_ns; cached=_QUARTER_CACHE.get(path)
            if cached and cached[0]==stamp:return cached[1]
            m=json.loads(path.read_text())
            if m['schema']!=1 or m['quarter']!=path.stem or m['end_exclusive']!=_quarter_start(path.stem).strftime('%Y-%m-%d') or m['status']!='VALIDATED':continue
            split=( _quarter_start(path.stem)-pd.DateOffset(months=3)).strftime('%Y-%m-%d')
            if m['validation_start']!=split or set(m['models'])!=set(_QUARTER_KEYS):continue
            for k,v in m['models'].items():
                z=v['model']
                if v['method'] not in ('EXISTING','ROLLING','EXPANDING'):raise ValueError('method')
                if z is None:
                    if v['version']!='LEGACY':raise ValueError('legacy version')
                    continue
                if v['version']>path.stem or v['train_end_exclusive']>split:raise ValueError('future model')
                cols=z['columns']
                expected=list(range(54)) if k=='ict' else (_DEPTH3_COLUMNS if k=='depth3' else _pqs_models()['quarters'][max(_pqs_models()['quarters'])]['columns'])
                if cols!=expected or not z['trees'] or not 0<=z['limit']<=1 or not math.isfinite(z['bias']):raise ValueError('incompatible model')
            _QUARTER_CACHE[path]=(stamp,m)
            return m
        except (OSError,ValueError,KeyError,TypeError,IndexError):
            continue
    return None

def _quarter_models(day):
    if _QUARTER_OVERRIDE is not None:return _QUARTER_OVERRIDE
    if day in _QUARTER_DAY_PIN:return _QUARTER_DAY_PIN[day]
    m=_quarter_manifest(day)
    return m['models'] if m else _quarter_existing()

class _QuarterICTTree:
    n_features_in_=54
    def __init__(self,z):self.z=z
    def predict_proba(self,X):
        p=np.array([_pqs_predict(self.z,dict(enumerate(x))) for x in X])
        return np.column_stack((1-p,p))

def _quarter_ict_bundle(day,legacy):
    z=_quarter_models(day)['ict']['model']
    return (_QuarterICTTree(z),z['limit'],z['n']) if z is not None else legacy

def _quarter_apply_quality(records,base_map,data_map,bundle):
    grouped={}
    for r in records:grouped.setdefault(_pqs_quarter(r[0]),[]).append(r)
    extra={};details=[]
    for q,rr in sorted(grouped.items()):
        a,b=_apply_quality(rr,base_map,data_map,_quarter_ict_bundle(rr[0][0],bundle))
        extra.update(a);details.extend(b)
    return extra,details

def _quarter_tree(clf,columns,limit,n,**metadata):
    return dict(columns=columns,bias=float(clf._baseline_prediction.ravel()[0]),limit=float(limit),n=int(n),
        trees=[[[int(t['is_leaf']),float(t['value']),int(t['feature_idx']),float(t['num_threshold']),int(t['left']),int(t['right']),bool(t['missing_go_to_left'])] for t in p[0].nodes] for p in clf._predictors],**metadata)

def _quarter_stats(rows):
    rr=sorted(rows,key=lambda r:(r['date'],r['exit_time'],r['entry_time']))
    p=np.array([float(r['net']) for r in rr]);eq=np.r_[0.,np.cumsum(p)]
    return dict(trades=len(p),wins=int(sum(p>0)),losses=int(sum(p<0)),pnl=round(float(p.sum()),6),
        pf=float(p[p>0].sum()/max(1e-12,-p[p<0].sum())),dd=round(float(max(np.maximum.accumulate(eq)-eq)),6))

def _quarter_accept(old,new):
    return (new['pnl']>=old['pnl'] and new['wins']>=old['wins'] and new['losses']<old['losses']
        and new['pf']>=old['pf'] and new['dd']<=old['dd'])

def _quarter_evaluate(models,days,dm,bm,details,records,legacy,context,previous,adr,depth=True):
    global _QUARTER_OVERRIDE
    import contextlib
    old=_QUARTER_OVERRIDE;_QUARTER_OVERRIDE=models
    try:
        with open(os.devnull,'w') as dev, contextlib.redirect_stdout(dev):
            rec=[r for r in records if r[0] in days]
            extra,ict=_apply_quality(rec,bm,dm,_quarter_ict_bundle(min(days),legacy))
            aa,primary,_=_pqs_report_filter(bm,dm,copy.deepcopy([r for r in details if r['date'] in days]),context,days)
            aa,primary,_,_=_core7_report_filter(aa,primary,dm,previous,days,CORE7_BACKTEST_ENABLED)
            if V3_FIXED_BACKTEST_ENABLED:aa,primary=_v3_fixed_report_filter(aa,primary,dm,days)
            if P51_ENABLED:aa,primary=_p51_report_filter(aa,primary,dm,previous,days)
            aa,primary=_r14_report_filter(aa,primary,dm,previous,days,adr,extra)
            if depth:
                _,_,rows=_depth3_report_filter(aa,extra,primary,ict,dm,days)
                return rows
            return primary+ict
    finally:_QUARTER_OVERRIDE=old

def _quarter_prepare(day,tasks,paths,workers,legacy,day_overlay=None):
    q=_pqs_quarter(day)
    if q<'2027Q1':return
    path=_quarter_path(q)
    existing=_quarter_manifest(day)
    if existing and existing['quarter']==q:return
    start=_quarter_start(q);end=start.strftime('%Y-%m-%d')
    split=(start-pd.DateOffset(months=3)).strftime('%Y-%m-%d')
    lower=(start-pd.DateOffset(months=18)).strftime('%Y-%m-%d')
    hist=[t for t in tasks if '2023-01-01'<=t[0]<end]
    valid={t[0] for t in hist if t[0]>=split}
    train={t[0] for t in hist if t[0]<split}
    if len(train)<250 or len(valid)<40 or (start-pd.Timestamp(max(valid))).days>7:
        print(f'ML {q}: insufficient completed history; previous models retained',flush=True);return
    legacy_path=Path(__file__).parent/'_ict_quality_model_v30301.joblib'
    backup=path.parent/'legacy_ict_backup.joblib'
    if legacy_path.is_file() and not backup.exists():
        import tempfile,shutil
        path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.tmp');os.close(fd)
        try:
            shutil.copyfile(legacy_path,tmp)
            try:os.link(tmp,backup)
            except FileExistsError:pass
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    print(f'ML {q}: replay {len(hist)} completed sessions; train before {split}, validation {split} to {end} exclusive',flush=True)
    try:
        dm,bm,signals,details=_replay_batch(hist,paths,workers,day_overlay)
        records=_quality_records(dm,bm,signals)
        _quarter_fit_replay(q,hist,dm,bm,details,records,legacy)
    except Exception as exc:
        print(f'ML {q}: preparation failed; previous models retained: {exc}',file=sys.stderr,flush=True)

def _quarter_fit_replay(q,hist,dm,bm,details,records,legacy):
    from sklearn.ensemble import HistGradientBoostingClassifier
    import tempfile,itertools
    start=_quarter_start(q);end=start.strftime('%Y-%m-%d')
    split=(start-pd.DateOffset(months=3)).strftime('%Y-%m-%d')
    lower=(start-pd.DateOffset(months=18)).strftime('%Y-%m-%d')
    assert all('2023-01-01'<=t[0]<end for t in hist)
    valid={t[0] for t in hist if t[0]>=split};train={t[0] for t in hist if t[0]<split}
    previous={d:p for d,_,p in hist};context=_pqs_context_from_tasks(hist);adr=_r14_adr_context(hist)
    prior_day=(start-pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    incumbent=copy.deepcopy(_quarter_models(prior_day))
    pqs_old=incumbent['pqs']['model'] or _pqs_select_legacy(min(prior_day,'2026-12-31'))
    def evaluate(models,days=valid,depth=True):
        return _quarter_evaluate(models,days,dm,bm,details,records,legacy,context,previous,adr,depth)
    baseline_rows=evaluate(incumbent);base=_quarter_stats(baseline_rows)
    if base['trades']<50 or not base['wins'] or not base['losses']:raise ValueError('insufficient realized validation trades')
    print(f'ML {q} EXISTING combined: {base}',flush=True)
    # Fresh labels: ICT candidate outcome, primary PQS outcome, pre-Depth3 combined outcome.
    ict_rows=[(d,list(f),int(y)) for d,_,f,y in records if d in train]
    pqs_rows=[]
    for d in sorted(train):
        if not all(np.isfinite(context[d])):continue
        for r in bm[d]:
            f=_pqs_features(dm[d],r,bm[d],context[d],True)
            pqs_rows.append((d,[float(f.get(c,0.)) for c in pqs_old['columns']],int(r[3]>0)))
    d3_rows=[]
    for r in evaluate(incumbent,{d for d in train if all(np.isfinite(context[d]))},False):
        f=_depth3_features(r,dm[r['date']])
        if f is not None:d3_rows.append((r['date'],[float(f.get(c,0.)) for c in _DEPTH3_COLUMNS],int(r['net']<0)))
    sources=dict(ict=ict_rows,pqs=pqs_rows,depth3=d3_rows)
    options={k:[incumbent[k]] for k in _QUARTER_KEYS}; audit={}
    for k in _QUARTER_KEYS:
        audit[k]={}
        for method,begin in [('ROLLING',lower),('EXPANDING','2023-01-01')]:
            data=[(x,y) for d,x,y in sources[k] if begin<=d<split]
            if len(data)<150 or len({y for x,y in data})<2:
                audit[k][method]={'status':'INSUFFICIENT_TRAINING'};continue
            X=np.array([x for x,y in data]);Y=np.array([y for x,y in data])
            kw=dict(max_iter=35,max_leaf_nodes=8,min_samples_leaf=30,l2_regularization=3,random_state=0)
            if k=='depth3':kw=dict(max_depth=3,max_iter=len(_DEPTH3_TREES),min_samples_leaf=20,l2_regularization=2.,random_state=0)
            clf=HistGradientBoostingClassifier(**kw).fit(X,Y)
            if k=='ict':cols=list(range(54));lim=np.quantile(clf.predict_proba(X)[:,1],.75);meta={}
            elif k=='pqs':cols=pqs_old['columns'];lim=pqs_old['limit'];meta={'strict':pqs_old['strict']}
            else:cols=_DEPTH3_COLUMNS;lim=DEPTH3_THRESHOLD;meta={}
            z=_quarter_tree(clf,cols,lim,len(X),**meta)
            probe=X[:min(50,len(X))]
            if not np.allclose([_pqs_predict(z,dict(zip(cols,x))) for x in probe],clf.predict_proba(probe)[:,1],atol=1e-9):raise ValueError('tree serialization mismatch')
            candidate=dict(method=method,version=q,model=z,train_start=begin,train_end_exclusive=split)
            trial=dict(incumbent);trial[k]=candidate
            m=_quarter_stats(evaluate(trial));ok=_quarter_accept(base,m)
            audit[k][method]=dict(metrics=m,accepted=ok,train_n=len(X))
            print(f'ML {q} {k.upper()} {method}: {m} accepted={ok}',flush=True)
            if ok:options[k].append(candidate)
    chosen=incumbent;best=base
    # Joint guard: independently qualifying candidates may interact. Test all eligible combinations.
    for combo in itertools.product(*(options[k] for k in _QUARTER_KEYS)):
        if all(v is incumbent[k] for k,v in zip(_QUARTER_KEYS,combo)):continue
        trial=dict(zip(_QUARTER_KEYS,combo));m=_quarter_stats(evaluate(trial))
        if _quarter_accept(base,m) and (m['pnl'],m['wins'],-m['losses'],-m['dd'])>(best['pnl'],best['wins'],-best['losses'],-best['dd']):
            chosen=trial;best=m
    # A quarterly snapshot is also saved for a rejection, so it is not retrained every day.
    result=dict(schema=1,quarter=q,status='VALIDATED',end_exclusive=end,validation_start=split,
        baseline=base,selected=best,models=chosen,comparisons=audit)
    path=_quarter_path(q);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.tmp')
    try:
        with os.fdopen(fd,'w') as out:json.dump(result,out,allow_nan=False)
        # Exclusive commit: no overwrite of an already approved quarter.
        try:os.link(tmp,path)
        except FileExistsError:pass
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    print(f'ML {q} saved: {[(k,v["method"],v["version"]) for k,v in chosen.items()]} combined={best}',flush=True)
    return result

def _quarter_prepare_through(day,tasks,paths,workers,legacy,overlay=None):
    if day<'2027-01-01':return
    target=pd.Timestamp(day)
    for start in pd.date_range('2027-01-01',target,freq='QS-JAN'):
        _quarter_prepare(start.strftime('%Y-%m-%d'),tasks,paths,workers,legacy,overlay)


def combined_main():
    import argparse, datetime, joblib, tempfile
    parser=argparse.ArgumentParser(description='Pullback + ICT V38 | old report format + fast selected-date replay')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--year',type=int)
    parser.add_argument('--month',type=int,choices=range(1,13))
    parser.add_argument('--date','--day',dest='date')
    parser.add_argument('--print-trades','--print-entries',action='store_true')
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--live-workbook',type=Path,help='Completed one-day NIFTY Excel source for --date')
    parser.add_argument('--train-model',action='store_true',help='Fit 2023–2025 model and save it; no report')
    parser.add_argument('--prepare-quarter',help='Train/compare all three models offline, e.g. 2027Q1; no trade report')
    parser.add_argument('--retrain',action='store_true',help='Ignore cached model and retrain')
    parser.add_argument('--disable-core7',action='store_true',help='Compare original PQS V3 baseline (CORE7 OFF)')
    parser.add_argument('--disable-p51',action='store_true',help='Compare without P51 post-entry protections')
    parser.add_argument('--disable-v3-fixed',action='store_true',help='Compare original CORE7/PQS V3 baseline without Selective V3')
    parser.add_argument('--disable-depth3',action='store_true',help='Disable frozen Depth3 fixed-reservation screening')
    a=parser.parse_args()
    if a.prepare_quarter:
        try: prepare_date=_quarter_start(a.prepare_quarter).strftime('%Y-%m-%d')
        except ValueError as exc:parser.error(str(exc))
        if prepare_date<'2027-01-01':parser.error('Quarterly selection begins 2027Q1')
    if a.workers<1:parser.error('--workers must be positive')
    from sync_monthly_data import sync_yearly_masters
    sync_yearly_masters(a.data_dir)
    if a.date:
        try: day=datetime.date.fromisoformat(a.date)
        except ValueError:parser.error('--date must be YYYY-MM-DD')
        if a.date!=day.isoformat():parser.error('--date must be YYYY-MM-DD')
        if a.year and a.year!=day.year or a.month and a.month!=day.month:parser.error('Conflicting date filter')
        a.year=day.year;a.month=day.month
    if a.month and not a.year:parser.error('--month requires --year')
    paths=sorted(p for p in a.data_dir.glob('NIFTY_*_1min.csv')
                 if p.stem.split('_')[1].isdigit() and len(p.stem.split('_')[1])==4 and int(p.stem.split('_')[1])>=2023)
    for y in (2023,2024,2025):
        if a.data_dir/f'NIFTY_{y}_1min.csv' not in paths:
            parser.error(f'Missing ICT training history: NIFTY_{y}_1min.csv')
    if a.year and a.year<2023:parser.error('Year must be 2023 or later')
    day_overlay=None;synced_raw=None
    try:
        from sync_monthly_data import sync_december_data,MasterLockedError
        if (a.data_dir/'NIFTY_2026_1min.csv').exists():sync_december_data(a.data_dir)
    except MasterLockedError as exc:
        master_path=a.data_dir/'NIFTY_2026_1min.csv'
        current=pd.read_csv(master_path,usecols=['datetime'],parse_dates=['datetime'])
        current_days=set(current.datetime.dt.strftime('%Y-%m-%d'))
        merged=exc.merged.copy()
        merged['datetime']=pd.to_datetime(merged.datetime,format='mixed',errors='raise')
        day_overlay=merged[~merged.datetime.dt.strftime('%Y-%m-%d').isin(current_days)].copy()
        print('Data sync: master CSV is locked; close it in Excel to save missing dates. Continuing with merged data in memory.',flush=True)
        others=[pd.read_csv(p,float_precision='round_trip') for p in paths if p!=master_path]
        synced_raw=pd.concat([exc.merged,*others],ignore_index=True)
    if a.live_workbook and not a.date:parser.error('--live-workbook requires --date')
    print('Loading complete NIFTY sessions from yearly CSVs...',file=sys.stderr,flush=True)
    if a.date:
        try:live_frame,live_source=_live_day_from_workbook(day,a.data_dir,a.live_workbook)
        except (ValueError,KeyError,OSError) as exc:parser.error(str(exc))
        if live_frame is not None:
            history,_=sessions(paths)
            _quarter_prepare_through(day.isoformat(),history,paths,a.workers,_load_live_quality_model())
            _print_live_day(day,live_frame,live_source,paths)
            return
        try:day_overlay,source=_complete_day_from_workbook(day,a.data_dir,a.live_workbook)
        except (ValueError,KeyError,OSError) as exc:parser.error(str(exc))
        if day_overlay is not None:
            print('Selected completed NIFTY workbook:',source,flush=True)
            raw=(synced_raw.copy() if synced_raw is not None else
                 pd.concat([pd.read_csv(p,usecols=['datetime',*OHLC],float_precision='round_trip') for p in paths],ignore_index=True))
            raw=raw[pd.to_datetime(raw.datetime,format='mixed').dt.date!=day]
            raw=pd.concat([raw,day_overlay],ignore_index=True)
            tasks,excluded=sessions(paths,raw=raw)
        else:tasks,excluded=sessions(paths,raw=synced_raw)
    else:tasks,excluded=sessions(paths,raw=synced_raw)
    def chosen(t):
        d=t[0]
        return (not a.date or d==a.date) and (not a.year or d.startswith(str(a.year))) and (not a.month or int(d[5:7])==a.month)
    selected=[t for t in tasks if chosen(t)]
    if not selected and not (a.train_model or a.prepare_quarter):parser.error('No complete regular sessions in selected date range')
    print(f'Loaded {len(tasks)} complete sessions; selected {len(selected)} for this run.',file=sys.stderr,flush=True)
    fingerprint=_model_fingerprint(paths)
    cache=Path(__file__).parent/'_ict_quality_model_v30301.joblib'
    bundle=None
    if (a.prepare_quarter or any(t[0]>='2027-01-01' for t in selected)) and cache.exists() and not (a.retrain or a.train_model):
        bundle=_load_live_quality_model()
    elif (a.date and day_overlay is not None and day in set(day_overlay.datetime.dt.date)
            and not (a.retrain or a.train_model)):
        bundle=_load_live_quality_model()
        print('Using trusted live ICT quality model for workbook date.',flush=True)
    elif cache.exists() and not (a.retrain or a.train_model):
        try:
            payload=joblib.load(cache)
            if payload.get('fingerprint')==fingerprint:bundle=payload['bundle']
            else:
                # CORE7 changes only post-PQS reporting. Migrate from the exact supplied source backup
                # only when its full source SHA256 and original model fingerprint both match.
                import hashlib
                quarterly_backup=Path(__file__).parent/'backtest_before_unified_quarterly.py'
                if quarterly_backup.is_file() and payload.get('fingerprint')==_model_fingerprint(paths,quarterly_backup):
                    bundle=payload['bundle']
                    print('Preserved verified legacy ICT model.',flush=True)
                workspace_backup=Path(__file__).parent/'backtest_before_workspace_zip.py'
                if bundle is None and workspace_backup.is_file() and payload.get('fingerprint')==_model_fingerprint(paths,workspace_backup):
                    bundle=payload['bundle']
                    print('Preserved verified workspace ZIP legacy ICT model.',flush=True)
                p51_backup=Path(__file__).parent/'backtest_before_p51.py'
                if (p51_backup.is_file() and hashlib.sha256(p51_backup.read_bytes()).hexdigest()=='009db497e755a0e0b2f1ddf158d5c9715b0a4ddfc9cc219275466225a2ebebe0'
                        and payload.get('fingerprint')==_model_fingerprint(paths,p51_backup)):
                    bundle=payload['bundle']
                    joblib.dump({'fingerprint':fingerprint,'bundle':bundle},cache)
                    print('Migrated exact pre-P51 ICT model; no retraining.',flush=True)
                v3_backup=Path(__file__).parent/'backtest_before_selective_v3.py'
                if (bundle is None and v3_backup.is_file() and hashlib.sha256(v3_backup.read_bytes()).hexdigest()=='789ec561b523d04dd607d125fa5e35dd33c181a3d437a280d500b4e7960ba19f'
                        and payload.get('fingerprint')==_model_fingerprint(paths,v3_backup)):
                    bundle=payload['bundle']
                    joblib.dump({'fingerprint':fingerprint,'bundle':bundle},cache)
                    print('Migrated exact pre-Selective-V3 ICT model; no retraining.',flush=True)
                core7_backup=Path(__file__).parent/'backtest_before_core7.py'
                if (bundle is None and core7_backup.is_file() and hashlib.sha256(core7_backup.read_bytes()).hexdigest()=='f110d9db9a96bbac33f5614d64ac46a4866ed9c4443a7737584b12bb506dcf37'
                    and payload.get('fingerprint')==_model_fingerprint(paths,core7_backup)):
                    bundle=payload['bundle']
                    joblib.dump({'fingerprint':fingerprint,'bundle':bundle},cache)
                    print('Migrated exact pre-CORE7 ICT model; no retraining.',flush=True)
                depth3_backup=Path(__file__).parent/'backtest_before_depth3.py'
                if bundle is None and depth3_backup.is_file() and payload.get('fingerprint')==_model_fingerprint(paths,depth3_backup):
                    bundle=payload['bundle']
                    joblib.dump({'fingerprint':fingerprint,'bundle':bundle},cache)
                rollover_backup=Path(__file__).parent/'backtest_before_rollover.py'
                if (bundle is None and rollover_backup.is_file()
                        and hashlib.sha256(rollover_backup.read_bytes()).hexdigest()=='b422e59b52b1ed253224129ee4760735cb4596d4f5c6f4b97e166665b8993817'
                        and payload.get('fingerprint')==_model_fingerprint(paths,rollover_backup)):
                    bundle=payload['bundle']
                    joblib.dump({'fingerprint':fingerprint,'bundle':bundle},cache)
                    print('Migrated unchanged ICT model for rollover update.',flush=True)
                # Users may preserve the precise prior backtest.py before this live-only update.
                backup=Path(__file__).parent/'backtest_before_live.py'
                if bundle is None and backup.is_file() and payload.get('fingerprint')==_model_fingerprint(paths,backup):
                    bundle=payload['bundle']
                    joblib.dump({'fingerprint':fingerprint,'bundle':bundle},cache)
                    print('Migrated compatible model from verified previous script; no retraining.',flush=True)
        except Exception as exc:print('Model cache unreadable; retraining:',exc)
    print('EXPERIMENTAL | historical research | in-sample training years 2023–2025',flush=True)
    print_disabled_entry_types()
    print('Requested report sessions:',len(selected),'Excluded invalid sessions:',excluded,flush=True)
    if bundle is None:
        print('One-time training required: 2023–2025 (model only will be cached).',file=sys.stderr,flush=True)
        selected_days={t[0] for t in selected} if not (a.train_model or a.prepare_quarter) else set()
        batch=[t for t in tasks if t[0]<'2026' or t[0] in selected_days]
        data_map,base_map,ict,details=_replay_batch(batch,paths,a.workers,day_overlay)
        records=_quality_records(data_map,base_map,ict)
        print('Fitting ICT quality model from historical candidates...',file=sys.stderr,flush=True)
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
        if a.train_model and not a.prepare_quarter:return
    else:
        data_map=None
        print('Loaded trained model.',flush=True)
    if a.prepare_quarter:
        _quarter_prepare_through(prepare_date,tasks,paths,a.workers,bundle,day_overlay)
        print_ml_configuration(prepare_date,'PREPARE / BACKTEST',bundle=bundle)
        manifest=_quarter_manifest(prepare_date)
        if not manifest or manifest['quarter']!=a.prepare_quarter:
            raise SystemExit('Quarter not prepared; previous model fallback remains active.')
        return
    quarter_days=sorted({t[0][:4]+'-'+str(1+3*((int(t[0][5:7])-1)//3)).zfill(2)+'-01' for t in selected})
    if quarter_days:
        _quarter_prepare_through(quarter_days[-1],tasks,paths,a.workers,bundle,day_overlay)
    for qday in quarter_days:
        print_ml_configuration(qday,"BACKTEST",CORE7_BACKTEST_ENABLED and not a.disable_core7,P51_ENABLED and not a.disable_p51,V3_FIXED_BACKTEST_ENABLED and not a.disable_v3_fixed,not a.disable_depth3,bundle)
    if data_map is None:
        data_map,base_map,ict,details=_replay_batch(selected,paths,a.workers,day_overlay)
        records=_quality_records(data_map,base_map,ict)
    days={t[0] for t in selected}
    records=[r for r in records if r[0] in days]
    extra,ict_details=_quarter_apply_quality(records,base_map,data_map,bundle)
    # Separate fixed-schedule quality veto: ICT uses the original primary stream.
    actual,actual_details,blocked=_pqs_report_filter(base_map,data_map,details,_pqs_context_from_tasks(tasks),days)
    removed=[r for d in days for r in base_map[d] if (d,*r[:3]) in blocked]
    print('PQS V3 | blocked primary trades:',len(removed),'W:',sum(r[3]>0 for r in removed),'L:',sum(r[3]<0 for r in removed),'fixed-schedule net delta:',round(-sum(r[3] for r in removed),2),flush=True)
    print('Original primary reservations and ICT unchanged; shadow PnL is not reported as actual.',flush=True)
    core7_enabled=CORE7_BACKTEST_ENABLED and not a.disable_core7
    previous_map={day:p for day,_,p in tasks}
    actual,actual_details,core7_blocked,core7_removed=_core7_report_filter(actual,actual_details,data_map,previous_map,days,core7_enabled)
    _core7_print_report(core7_blocked,core7_removed,core7_enabled)
    if V3_FIXED_BACKTEST_ENABLED and not a.disable_v3_fixed:
        actual,actual_details=_v3_fixed_report_filter(actual,actual_details,data_map,days)
    else:
        print('SELECTIVE V3 | OFF',flush=True)
    if P51_ENABLED and not a.disable_p51:
        actual,actual_details=_p51_report_filter(actual,actual_details,data_map,previous_map,days)
    else:print('P51 | OFF',flush=True)
    actual,actual_details=_r14_report_filter(actual,actual_details,data_map,previous_map,days,_r14_adr_context(tasks),extra)
    if not a.disable_depth3:
        actual,extra,combined_details=_depth3_report_filter(actual,extra,actual_details,ict_details,data_map,days)
    else:combined_details=actual_details+ict_details
    _old_style_combined(actual,extra,combined_details,days,a.print_trades)

if __name__=='__main__':
    import contextlib, io, warnings
    cli_args=sys.argv[1:]
    has_date=any(arg in ('--date','--day') or arg.startswith('--date=') or arg.startswith('--day=') for arg in cli_args)
    has_entries=any(arg in ('--print-entries','--print-trades') for arg in cli_args)
    if has_date and has_entries:
        captured=io.StringIO()
        with contextlib.redirect_stdout(captured), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            combined_main()
        report=captured.getvalue()
        start=report.find('ACTUAL EXECUTED TRADES (ONLY FILLED ENTRIES)')
        end=report.find('Terminal report only; the fitted model may be saved locally (no cached trade results).',start)
        if start>=0 and end>=0:
            end=report.find('\n',end)
            config=False
            for line in report[:start].splitlines():
                if line.startswith('========== ML MODEL CONFIGURATION'):config=True
                if config:
                    print(line)
                    if line.startswith('============================================'):config=False
                    continue
                if line.startswith(('RULE_EXIT_BACKTEST','RULE_STATS','R3 PREMIUM COVERAGE','R1-R4 + X1-X6')):print(line)
            print(report[start:end if end>=0 else None].rstrip())
        else:
            print(report,end='')
    else:
        combined_main()
