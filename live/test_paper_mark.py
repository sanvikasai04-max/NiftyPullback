"""Paper premium marks use Dhan depth; no network or broker orders."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from paper_mark import PaperMarker


class QuoteSession:
    def __init__(self):
        self.bids = iter([92.0, 123.05])
        self.calls = []

    def post(self, url, json, headers, timeout):
        self.calls.append((url, json, timeout))
        bid = next(self.bids)
        class Response:
            def raise_for_status(self): pass
            def json(self):
                return {'status':'success','data':{'NSE_FNO':{'12345':{
                    'depth':{'buy':[{'price':bid}], 'sell':[{'price':93.4}]}}}}}
        return Response()


class PaperMarkTests(unittest.TestCase):
    def test_first_ask_and_current_bid_are_separate_quotes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            master = root/'nifty_options.csv'
            pd.DataFrame([{'SEM_EXM_EXCH_ID':'NSE','SEM_SEGMENT':'D',
                'SEM_INSTRUMENT_NAME':'OPTIDX','SEM_TRADING_SYMBOL':'NIFTY-Dec2026-25550-PE',
                'SEM_OPTION_TYPE':'PE','SEM_EXPIRY_DATE':'2026-12-29',
                'SEM_STRIKE_PRICE':'25550','SEM_LOT_UNITS':'65',
                'SEM_SMST_SECURITY_ID':'12345'}]).to_csv(master,index=False)
            session = QuoteSession()
            marker = PaperMarker(master,root/'paper_mark.json','client','token',session)
            result = {'execution_mode':'paper','mark_spot':25429.65,'actions':[],
                'position':{'row':{'date':'2026-12-22','entry_time':'09:24',
                    'side':'PE','setup':'CORE','entry':25484.7},
                    'stop':25511.9,'peak':69.25}}
            first = marker.mark(result)
            second = marker.mark(result)
            self.assertIn('First observed ask 93.40 → Now bid 123.05',second['text'])
            self.assertIn('Rs +1927.25 gross',second['text'])
            self.assertIn('Move · +55.05 pts | Best +69.25 pts',second['text'])
            self.assertEqual(json.loads((root/'paper_mark.json').read_text())['first_ask'],93.4)
            self.assertEqual(len(session.calls),2)
            self.assertEqual(session.calls[0][1],{'NSE_FNO':[12345]})
            self.assertFalse(first['positive'])
            self.assertTrue(second['positive'])

    def test_live_mark_uses_broker_contract_and_stops_after_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            broker_path = root/'broker.json'
            broker = {'status':'OPEN','identity':'2026-12-22|09:24|PE|CORE',
                      'contract':{'security_id':'12345','symbol':'NIFTY-Dec2026-25550-PE',
                                  'quantity':65}}
            broker_path.write_text(json.dumps(broker),encoding='utf-8')
            session = QuoteSession()
            marker = PaperMarker(root/'missing_master.csv',root/'live_mark.json',
                                 'client','token',session,broker_state=broker_path)
            result = {'execution_mode':'live','mark_spot':25429.65,'actions':[],
                'position':{'row':{'date':'2026-12-22','entry_time':'09:24',
                    'side':'PE','setup':'CORE','entry':25484.7},
                    'stop':25511.9,'peak':69.25}}
            self.assertIn('LIVE MARK',marker.mark(result)['text'])
            broker['status'] = 'EXIT_UNVERIFIED'
            broker_path.write_text(json.dumps(broker),encoding='utf-8')
            self.assertIsNone(marker.mark(result))
            self.assertEqual(len(session.calls),1)


if __name__ == '__main__':
    unittest.main()
