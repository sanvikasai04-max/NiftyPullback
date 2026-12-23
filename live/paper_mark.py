"""Best-effort Dhan option marks; never controls signals or orders."""
import json
import math
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from broker import atomic_json, resolve_atm

IST = ZoneInfo('Asia/Kolkata')
QUOTE_URL = 'https://api.dhan.co/v2/marketfeed/quote'


def format_ist(value):
    if not value:
        return 'not available'
    stamp = datetime.fromisoformat(str(value))
    stamp = stamp.replace(tzinfo=IST) if stamp.tzinfo is None else stamp.astimezone(IST)
    return stamp.strftime('%Y-%m-%d %H:%M:%S IST')


def option_quote(security_id, client_id, token, session=None):
    client = session or requests.Session()
    response = client.post(QUOTE_URL, json={'NSE_FNO': [int(security_id)]},
                           headers={'access-token': token, 'client-id': client_id,
                                    'Accept': 'application/json', 'Content-Type': 'application/json'},
                           timeout=4)
    response.raise_for_status()
    payload = response.json()
    if payload.get('status') != 'success':
        raise ValueError('Dhan quote request was not successful')
    data = payload['data']['NSE_FNO'][str(security_id)]
    depth = data.get('depth') or {}
    def price(side):
        levels = depth.get(side) or []
        value = float(levels[0]['price']) if levels else 0.0
        return value if math.isfinite(value) and value > 0 else None
    seen = datetime.now(IST)
    return {'bid': price('buy'), 'ask': price('sell'), 'seen_at': seen.isoformat(timespec='seconds')}


class PaperMarker:
    def __init__(self, master, state_path, client_id, token, session=None, broker_state=None):
        self.master, self.path = Path(master), Path(state_path)
        self.client_id, self.token = client_id, token
        self.session = session
        self.broker_state = Path(broker_state) if broker_state else None

    def mark(self, result):
        position = result.get('position')
        mode = result.get('execution_mode')
        if not position or mode not in ('paper', 'live'):
            return None
        row = position['row']
        identity = '|'.join(str(row.get(k,'')) for k in ('date','entry_time','side','setup'))
        if any(e['action'] == 'EXIT' and
               '|'.join(str(e.get(k,'')) for k in ('date','entry_time','side','setup')) == identity
               for e in result.get('actions',[])):
            return None
        if not self.client_id or not self.token:
            raise ValueError('option mark needs Dhan data credentials')
        contract = None
        broker = {}
        if mode == 'live':
            broker = json.loads(self.broker_state.read_text(encoding='utf-8')) if self.broker_state and self.broker_state.is_file() else {}
            if broker.get('identity') != identity or broker.get('status') not in ('OPEN', 'OPEN_UNVERIFIED'):
                return None
            contract = broker['contract']
        elif not self.master.is_file():
            raise ValueError('paper option mark needs live/broker_data/nifty_options.csv')
        state = json.loads(self.path.read_text(encoding='utf-8')) if self.path.is_file() else {}
        if state.get('identity') != identity:
            state = {'identity': identity,
                     'contract': contract or resolve_atm(self.master, float(row['entry']), row['side'], row['date']),
                     'first_ask': None,
                     'entry_timing': {
                         'nifty_file_updated_at': result.get('source_updated_at'),
                         'nifty_data_read_at': result.get('source_read_at'),
                         'entry_finalized_at': result.get('signal_detected_at') or result.get('confirmed_at')}}
            atomic_json(self.path, state)
        quote = option_quote(state['contract']['security_id'], self.client_id, self.token, self.session)
        if state['first_ask'] is None and quote['ask'] is not None:
            state['first_ask'] = quote['ask']
            state['first_seen_at'] = quote['seen_at']
            atomic_json(self.path, state)
        spot = float(result['mark_spot'])
        direction = 1 if row['side'] == 'CE' else -1
        move = direction * (spot - float(row['entry']))
        best = float(position.get('peak', 0.0))
        entry_ask, bid = state['first_ask'], quote['bid']
        lines = [f'{mode.upper()} MARK | NIFTY Pullback',
                 f'{"BUY" if direction == 1 else "SELL"} · {row["setup"]}',
                 f'Entry candle · {row.get("date", "unknown")} {row.get("entry_time", "unknown")} IST',
                 f'NIFTY file updated · {format_ist(state.get("entry_timing", {}).get("nifty_file_updated_at"))} (local save)',
                 f'NIFTY data read · {format_ist(state.get("entry_timing", {}).get("nifty_data_read_at"))}',
                 f'Entry finalized · {format_ist(state.get("entry_timing", {}).get("entry_finalized_at"))}',
                 f'NIFTY last close · {spot:.2f} | Entry {float(row["entry"]):.2f} | SL {float(position["stop"]):.2f}',
                 f'Move · {move:+.2f} pts | Best {best:+.2f} pts',
                 f'Option · {state["contract"]["symbol"]} | Qty {state["contract"]["quantity"]}']
        if entry_ask is not None and bid is not None:
            change = bid - entry_ask
            lines += [f'Premium · First observed ask {entry_ask:.2f} → Now bid {bid:.2f} | '
                      f'{change:+.2f} pts ({change / entry_ask:+.1%})',
                      f'Option move · Rs {change * state["contract"]["quantity"]:+.2f} gross']
        else:
            lines.append('Premium · bid/ask unavailable; option P/L unavailable')
        lines += [f'Quote seen · {datetime.fromisoformat(quote["seen_at"]):%H:%M:%S} IST',
                  'Quote time is response receipt; provider timestamp unavailable.']
        if mode == 'live':
            lines += [f'Broker request started · {format_ist(broker.get("order_request_started_at"))}',
                      f'Broker response received · {format_ist(broker.get("order_response_received_at"))}',
                      f'Dhan order · {broker.get("dhan_order_status") or "status unavailable"}' +
                      (f' | ID {broker["dhan_order_id"]}' if broker.get('dhan_order_id') else '')]
            if broker.get('dhan_order_created_at'):
                lines.append(f'Dhan order created · {format_ist(broker["dhan_order_created_at"])}')
            if broker.get('dhan_order_exchange_at'):
                lines.append(f'Dhan reached exchange · {format_ist(broker["dhan_order_exchange_at"])}')
            fill = broker.get('dhan_fill')
            if str(broker.get('dhan_order_status') or '').upper() == 'TRADED':
                if fill:
                    lines.append(f'Dhan fill confirmed · Dhan trade update {format_ist(fill.get("last_trade_update_at"))}' +
                                 (f' | Qty {int(fill["quantity"])}' if fill.get('quantity') is not None else '') +
                                 (f' | Avg {float(fill["average_price"]):.2f}' if fill.get('average_price') is not None else ''))
                else:
                    lines.append('Dhan fill confirmed · trade timestamp unavailable')
            else:
                lines.append('Dhan fill · not confirmed at alert time')
        return {'text': '\n'.join(lines),
                'positive': bid >= entry_ask if entry_ask is not None and bid is not None else move >= 0,
                'seen_at': quote['seen_at'], 'identity': identity,
                'broker_status': broker.get('dhan_order_status') if mode == 'live' else None}
