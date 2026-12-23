"""Dhan option orders driven solely by confirmed NIFTY index signals.

An unresolved request blocks new orders. Never repeat a POST after a timeout.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

API = 'https://api.dhan.co/v2'
MASTER_URL = 'https://images.dhan.co/api-data/api-scrip-master.csv'
# Change this to 0.0 to return to ATM selection. Calls use ATM + offset;
# puts use ATM - offset so both selections are out of the money.
OPTION_OTM_OFFSET_POINTS = 100.0


def refresh_nifty_master(path: Path, session=None):
    """Fetch Dhan's public instrument list and keep only NIFTY index options."""
    client = session or requests.Session()
    response = client.get(MASTER_URL, timeout=45)
    response.raise_for_status()
    frame = pd.read_csv(io.BytesIO(response.content), dtype=str)
    required = {'SEM_EXM_EXCH_ID','SEM_SEGMENT','SEM_INSTRUMENT_NAME','SEM_TRADING_SYMBOL',
                'SEM_OPTION_TYPE','SEM_EXPIRY_DATE','SEM_STRIKE_PRICE','SEM_LOT_UNITS','SEM_SMST_SECURITY_ID'}
    if not required.issubset(frame.columns):
        raise ValueError('Dhan instrument list lacks NIFTY option fields')
    mask = (frame.SEM_EXM_EXCH_ID.eq('NSE') & frame.SEM_SEGMENT.eq('D') &
            frame.SEM_INSTRUMENT_NAME.eq('OPTIDX') & frame.SEM_TRADING_SYMBOL.str.startswith('NIFTY-',na=False) &
            frame.SEM_OPTION_TYPE.isin(['CE','PE']))
    nifty = frame.loc[mask,sorted(required)].copy()
    today = datetime.now(ZoneInfo('Asia/Kolkata')).date()
    if nifty.empty or not (pd.to_datetime(nifty.SEM_EXPIRY_DATE,errors='coerce').dt.date >= today).any():
        raise ValueError('Dhan instrument list has no current NIFTY options')
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.nifty-master-',suffix='.csv',dir=path.parent)
    os.close(fd)
    try:
        nifty.to_csv(temp,index=False)
        os.replace(temp,path)
    finally:
        if os.path.exists(temp): os.unlink(temp)
    return len(nifty)


def resolve_atm(master: Path, spot: float, side: str, day: str):
    if side not in ('CE', 'PE'):
        raise ValueError('Option side must be CE or PE')
    offset = float(OPTION_OTM_OFFSET_POINTS)
    if not math.isfinite(offset) or offset < 0:
        raise ValueError('OPTION_OTM_OFFSET_POINTS must be a non-negative number')
    frame = pd.read_csv(master, dtype=str)
    required = {'SEM_EXM_EXCH_ID','SEM_SEGMENT','SEM_INSTRUMENT_NAME','SEM_TRADING_SYMBOL',
                'SEM_OPTION_TYPE','SEM_EXPIRY_DATE','SEM_STRIKE_PRICE','SEM_LOT_UNITS','SEM_SMST_SECURITY_ID'}
    if not required.issubset(frame.columns):
        raise ValueError('Dhan scrip master missing option contract columns')
    expiry = pd.to_datetime(frame.SEM_EXPIRY_DATE, errors='coerce').dt.date
    strike = pd.to_numeric(frame.SEM_STRIKE_PRICE, errors='coerce')
    mask = (frame.SEM_EXM_EXCH_ID.eq('NSE') & frame.SEM_SEGMENT.eq('D') &
            frame.SEM_INSTRUMENT_NAME.eq('OPTIDX') & frame.SEM_TRADING_SYMBOL.str.startswith('NIFTY-',na=False) &
            frame.SEM_OPTION_TYPE.eq(side) & (expiry >= pd.Timestamp(day).date()))
    eligible = frame.loc[mask].copy()
    if eligible.empty:
        raise ValueError('No current NIFTY option in scrip master; refresh it before live mode')
    eligible['expiry'] = expiry[mask]
    eligible['strike'] = strike[mask]
    nearest = eligible.expiry.min()
    eligible = eligible[eligible.expiry.eq(nearest)].copy()
    eligible['spot_distance'] = (eligible.strike - float(spot)).abs()
    atm_strike = float(eligible.sort_values(['spot_distance','strike']).iloc[0].strike)
    target_strike = atm_strike + offset if side == 'CE' else atm_strike - offset
    eligible['distance'] = (eligible.strike - target_strike).abs()
    row = eligible.sort_values(['distance','strike']).iloc[0]
    lot = float(row.SEM_LOT_UNITS)
    if not lot.is_integer() or lot <= 0 or not str(row.SEM_SMST_SECURITY_ID).isdigit():
        raise ValueError('Invalid NIFTY option lot or security ID')
    return {'security_id': str(row.SEM_SMST_SECURITY_ID), 'symbol': str(row.SEM_TRADING_SYMBOL),
            'quantity': int(lot), 'strike': float(row.strike), 'expiry': str(nearest), 'side': side}


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.order-', suffix='.json', dir=path.parent)
    os.close(fd)
    try:
        Path(temp).write_text(json.dumps(value, indent=2), encoding='utf-8')
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


class Broker:
    def __init__(self, client_id: str, token: str, master: Path, state: Path, session=None):
        if not client_id or not token:
            raise ValueError('Live mode requires DHAN_TRADE_CLIENT_ID and DHAN_TRADE_ACCESS_TOKEN')
        if not master.is_file():
            raise ValueError('Dhan option scrip master missing')
        self.client_id, self.master, self.path = client_id, master, state
        self.http = session or requests.Session()
        self.http.headers.update({'access-token':token,'Content-Type':'application/json','Accept':'application/json'})

    def _request(self, method, path, **kwargs):
        response = self.http.request(method, API + path, timeout=12, **kwargs)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, dict) and data.get('status') == 'failure':
            raise RuntimeError(f'Dhan rejected {method} {path}')
        return data

    def _position_qty(self, security_id):
        positions = self._request('GET','/positions')
        if not isinstance(positions,list):
            raise RuntimeError('Cannot reconcile broker positions')
        matches = [p for p in positions if str(p.get('securityId')) == security_id and
                   p.get('exchangeSegment') == 'NSE_FNO' and p.get('productType') == 'INTRADAY']
        if len(matches)>1:
            raise RuntimeError('Ambiguous broker position')
        return int(matches[0]['netQty']) if matches else 0

    def _unresolved_orders(self, security_id):
        orders = self._request('GET','/orders')
        if not isinstance(orders,list):
            raise RuntimeError('Cannot reconcile broker orders')
        terminal = {'REJECTED','CANCELLED','TRADED','EXPIRED'}
        unresolved = []
        for order in orders:
            if (str(order.get('securityId')) == security_id and
                    order.get('exchangeSegment') == 'NSE_FNO' and
                    order.get('productType') == 'INTRADAY' and
                    str(order.get('orderStatus','')).upper() not in terminal):
                unresolved.append({key: order.get(key) for key in
                                   ('orderId','orderStatus','transactionType','remainingQuantity')
                                   if order.get(key) is not None})
        return unresolved

    def _order_by_correlation(self, correlation):
        response = self.http.request('GET',API+'/orders/external/'+correlation,timeout=12)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()

    def _trade_fill(self, order_id):
        """Return completed fill details when Dhan has recorded trade rows."""
        try:
            response = self._request('GET', '/trades/'+str(order_id))
        except Exception:
            # Order state remains useful if Dhan's trade book is temporarily
            # unavailable. The alert will report the fill time as unavailable.
            return None
        rows = response.get('data') if isinstance(response, dict) and 'data' in response else response
        if isinstance(rows, dict):
            rows = [rows]
        if not isinstance(rows, list):
            return None
        rows = [row for row in rows if isinstance(row, dict)]
        if not rows:
            return None
        try:
            fills = [(int(float(row.get('tradedQuantity') or row.get('filledQty') or 0)),
                      float(row.get('tradedPrice') or row.get('averageTradedPrice') or 0))
                     for row in rows]
        except (TypeError, ValueError):
            return None
        quantity = sum(qty for qty, _ in fills)
        notional = sum(qty * price for qty, price in fills)
        # Dhan describes exchangeTime as when the order reached the exchange,
        # not when it traded. On a completed trade row, updateTime is the
        # closest provider timestamp available for the final order activity.
        stamps = [row.get('updateTime') for row in rows]
        stamps = [stamp for stamp in stamps if stamp]
        if quantity <= 0 or not stamps:
            return None
        return {'last_trade_update_at': max(stamps), 'quantity': quantity,
                'average_price': notional / quantity if notional > 0 else None}

    def _record_order(self, state, order):
        if not isinstance(order, dict):
            return
        for source, target in (('orderId','dhan_order_id'),
                               ('orderStatus','dhan_order_status'),
                               ('createTime','dhan_order_created_at'),
                               ('exchangeTime','dhan_order_exchange_at'),
                               ('updateTime','dhan_order_updated_at'),
                               ('omsErrorCode','dhan_order_error_code'),
                               ('omsErrorDescription','dhan_order_error')):
            if order.get(source) is not None:
                state[target] = order[source]
        if (str(order.get('orderStatus','')).upper() == 'TRADED' and
                state.get('dhan_order_id') and not state.get('dhan_fill')):
            fill = self._trade_fill(state['dhan_order_id'])
            if fill is not None:
                state['dhan_fill'] = fill

    def _state(self):
        return json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {'status':'FLAT'}

    def reconcile(self):
        state = self._state()
        status = state['status']
        if status == 'FLAT':
            return state
        contract = state['contract']
        order = self._order_by_correlation(state['correlation'])
        if order:
            self._record_order(state, order)
        quantity = self._position_qty(contract['security_id'])
        order_status = str((order or {}).get('orderStatus') or state.get('dhan_order_status') or '').upper()
        state['last_reconciled_at'] = datetime.now(ZoneInfo('Asia/Kolkata')).isoformat(timespec='seconds')
        state['last_broker_net_qty'] = quantity
        state['last_broker_order_status'] = order_status or 'UNAVAILABLE'
        if quantity == 0:
            unresolved = self._unresolved_orders(contract['security_id'])
            if not unresolved:
                previous_state = status
                if previous_state in ('EXIT_PENDING','EXIT_UNVERIFIED') and order_status == 'TRADED':
                    reason = 'BOT_EXIT_CONFIRMED'
                elif previous_state in ('OPEN','OPEN_UNVERIFIED','EXIT_PENDING','EXIT_UNVERIFIED'):
                    reason = 'POSITION_CLOSED_OUTSIDE_BOT'
                else:
                    reason = 'BROKER_POSITION_FLAT'
                state = {'status':'FLAT',
                         'last_reconciled_at':datetime.now(ZoneInfo('Asia/Kolkata')).isoformat(timespec='seconds'),
                         'last_reconcile_reason':reason,
                         'previous_status':previous_state,
                         'previous_identity':state.get('identity'),
                         'previous_order_id':state.get('dhan_order_id'),
                         'previous_order_status':order_status,
                         'previous_order_error_code':state.get('dhan_order_error_code'),
                         'previous_order_error':state.get('dhan_order_error')}
                atomic_json(self.path,state)
                return state
            state['last_reconcile_reason'] = 'POSITION_ZERO_WITH_UNRESOLVED_ORDERS'
            state['unresolved_orders'] = unresolved
        if quantity == 0 and state.get('unresolved_orders'):
            state['last_reconcile_reason'] = 'POSITION_ZERO_WITH_UNRESOLVED_ORDERS'
        elif status in ('ENTRY_PENDING','OPEN_UNVERIFIED'):
            if order and str(order.get('orderStatus','')).upper() == 'TRADED' and quantity == contract['quantity']:
                state['status'] = 'OPEN'
                state['last_reconcile_reason'] = 'BROKER_POSITION_OPEN'
        elif status == 'OPEN' and quantity != contract['quantity']:
            state['last_reconcile_reason'] = 'BROKER_POSITION_QUANTITY_MISMATCH'
            atomic_json(self.path,state)
            raise RuntimeError('Broker position changed outside bot; manual inspection required')
        else:
            state['last_reconcile_reason'] = ('BROKER_POSITION_OPEN' if quantity else
                                              'BROKER_ORDER_NOT_FINAL')
        if 'unresolved_orders' not in state:
            state.pop('unresolved_orders', None)
        atomic_json(self.path,state)
        return state

    def refresh_order_details(self):
        """Refresh displayed order/fill timing without changing position state."""
        state = self._state()
        if state['status'] == 'FLAT':
            return state
        order = self._order_by_correlation(state['correlation'])
        if order:
            self._record_order(state, order)
            atomic_json(self.path, state)
        return state

    def index_position(self):
        """Return the local stop snapshot without adding broker calls to exit checks."""
        state = self._state()
        if state.get('status') not in ('OPEN', 'OPEN_UNVERIFIED'):
            return None
        return state.get('index_position')

    def update_index_position(self, position, checked_through):
        """Persist the model stop so a fetched candle can be checked immediately."""
        if not position or not isinstance(position.get('row'), dict):
            return
        row = position['row']
        identity = '|'.join(str(row.get(k, '')) for k in ('date','entry_time','side','setup'))
        state = self._state()
        if state.get('identity') != identity or state.get('status') not in ('OPEN', 'OPEN_UNVERIFIED'):
            return
        fields = ('date','signal_time','entry_time','side','setup','reference','entry','sl')
        saved_row = {key: row[key] for key in fields if key in row}
        saved_row = {key: value.item() if hasattr(value, 'item') else value
                     for key, value in saved_row.items()}
        state['index_position'] = {
            'row': saved_row,
            'stop': float(position.get('stop', row['sl'])),
            'stop_reason': str(position.get('stop_reason') or 'SL'),
            'peak': float(position.get('peak', 0.0)),
            'mae': float(position.get('mae', 0.0)),
            'checked_through': str(checked_through)}
        atomic_json(self.path, state)


    def _submit(self, state, transaction):
        correlation = state['correlation']
        existing = self._order_by_correlation(correlation)
        if existing is None:
            payload = {'dhanClientId':self.client_id,'correlationId':correlation,
                       'transactionType':transaction,'exchangeSegment':'NSE_FNO','productType':'INTRADAY',
                       'orderType':'MARKET','validity':'DAY','securityId':state['contract']['security_id'],
                       'quantity':state['contract']['quantity'],'disclosedQuantity':0,'price':0,
                       'triggerPrice':0,'afterMarketOrder':False}
            # State is already durable. A network error leaves it unresolved;
            # the next cycle reconciles rather than blindly submitting again.
            return self._request('POST','/orders',json=payload)
        return existing

    def handle(self, result, event):
        state = self.reconcile()
        action = event['action']
        identity = '|'.join(str(event.get(k,'')) for k in ('date','entry_time','side','setup'))
        if action == 'BUY_OPTION':
            if state['status'] != 'FLAT':
                if state.get('identity') == identity and state['status'] == 'OPEN':
                    return state
                raise RuntimeError('Broker position or order unresolved; new entry blocked')
            contract = resolve_atm(self.master,float(event['entry']),event['side'],event['date'])
            if self._position_qty(contract['security_id']) != 0:
                raise RuntimeError('Existing option position blocks new entry')
            correlation = 'PB'+hashlib.sha256(identity.encode()).hexdigest()[:25]
            state = {'status':'ENTRY_PENDING','identity':identity,'contract':contract,'correlation':correlation}
            atomic_json(self.path,state)
            try:
                state['order_request_started_at'] = datetime.now(ZoneInfo('Asia/Kolkata')).isoformat(timespec='seconds')
                atomic_json(self.path,state)
                order = self._submit(state,'BUY')
            except Exception:
                raise RuntimeError('Entry order state uncertain; inspect Dhan before continuing') from None
            state['order_response_received_at'] = datetime.now(ZoneInfo('Asia/Kolkata')).isoformat(timespec='seconds')
            self._record_order(state, order)
            state['status'] = 'OPEN_UNVERIFIED'
            atomic_json(self.path,state)
            return state
        if action == 'EXIT':
            if state['status'] == 'FLAT':
                return {**state,'ignored':True}
            if state.get('identity') != identity:
                # Prefix replay reports earlier completed trades again. Their
                # exits must not block the current position's matching exit.
                return {**state,'ignored':True}
            if state['status'] != 'OPEN':
                raise RuntimeError('Broker entry unresolved; exit requires manual inspection')
            quantity = self._position_qty(state['contract']['security_id'])
            if quantity == 0:
                atomic_json(self.path,{'status':'FLAT'})
                return {'status':'FLAT'}
            if quantity != state['contract']['quantity']:
                raise RuntimeError('Broker quantity differs from one lot; manual inspection required')
            state['status']='EXIT_PENDING'
            state['correlation']='PX'+hashlib.sha256(identity.encode()).hexdigest()[:25]
            state['order_request_started_at'] = datetime.now(ZoneInfo('Asia/Kolkata')).isoformat(timespec='seconds')
            state.pop('order_response_received_at', None)
            state.pop('dhan_order_id', None)
            state.pop('dhan_order_status', None)
            state.pop('dhan_order_created_at', None)
            state.pop('dhan_order_exchange_at', None)
            state.pop('dhan_order_updated_at', None)
            state.pop('dhan_fill', None)
            atomic_json(self.path,state)
            try:
                order = self._submit(state,'SELL')
            except Exception:
                raise RuntimeError('Exit order state uncertain; inspect Dhan immediately') from None
            state['order_response_received_at'] = datetime.now(ZoneInfo('Asia/Kolkata')).isoformat(timespec='seconds')
            self._record_order(state, order)
            state['status']='EXIT_UNVERIFIED'
            atomic_json(self.path,state)
            return state
        return state


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Refresh local NIFTY option contract master')
    parser.add_argument('--refresh-master',type=Path,required=True)
    args=parser.parse_args()
    count=refresh_nifty_master(args.refresh_master)
    print(f'Local NIFTY option contracts refreshed: {count}')
