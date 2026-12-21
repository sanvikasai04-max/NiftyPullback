"""Offline checks for NIFTY-only collection and broker order transitions."""
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

import broker
import shared_file_monitor as monitor

FETCH_PATH = Path(__file__).parent/'nifty_fetch/fetch.py'
spec = importlib.util.spec_from_file_location('nifty_fetch', FETCH_PATH)
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)
sys.modules['fetch'] = fetch
from nifty_fetch.eod_compare import run as run_eod_compare, notify_once, telegram_message


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def intraday_minute_data(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class MuxTests(unittest.TestCase):
    def test_private_workbook_only_saves_ohlc_and_preserves_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            reference = base/'reference'
            output = base/'private'/'nifty_2026_dec_1min.xlsx'
            reference.mkdir()
            source = reference/output.name
            pd.DataFrame([{'datetime':'2026-12-21 09:15','open':100,'high':101,'low':99,'close':100,
                           'volume':42}]).to_excel(source,sheet_name='1min',index=False)
            before = source.read_bytes()
            stamp = int(pd.Timestamp('2026-12-21 09:16',tz='Asia/Kolkata').timestamp())
            client = FakeClient({'status':'success','data':{'timestamp':[stamp],
                'open':[100],'high':[102],'low':[99],'close':[101],'volume':[500]}})
            saved_events=[]
            count = fetch.fetch_once(client,reference,output,datetime(2026,12,21,9,17,tzinfo=ZoneInfo('Asia/Kolkata')),
                                     on_saved=lambda event,**fields:saved_events.append((event,fields,output.is_file())))
            self.assertEqual(count,1)
            self.assertEqual(source.read_bytes(),before)
            saved = pd.read_excel(output)
            self.assertEqual(saved.columns.tolist(),fetch.COLUMNS)
            self.assertEqual(saved.datetime.dt.strftime('%H:%M').tolist(),['09:15','09:16'])
            self.assertEqual(client.calls[0]['security_id'],'13')
            self.assertEqual(client.calls[0]['interval'],1)
            self.assertFalse(client.calls[0]['oi'])
            self.assertEqual(len(saved_events),1)
            self.assertEqual(saved_events[0][0],'CANDLE_SAVED')
            self.assertEqual(saved_events[0][1]['candle_time'],'2026-12-21 09:16:00')
            self.assertTrue(saved_events[0][2])

    def test_dated_fetch_log_records_candle(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(fetch,'LOG_DIR',Path(folder)):
            fetch.log_event('CANDLE_SAVED',candle_time='2026-12-21 09:16:00',
                            open=100.,high=101.,low=99.,close=100.,workbook='private.xlsx')
            logs=list(Path(folder).glob('nifty_fetch_*.jsonl'))
            self.assertEqual(len(logs),1)
            entry=json.loads(logs[0].read_text(encoding='utf-8'))
            self.assertEqual(entry['event'],'CANDLE_SAVED')
            self.assertEqual(entry['candle_time'],'2026-12-21 09:16:00')
            self.assertEqual(entry['close'],100.)

    def test_failed_fetch_never_creates_private_workbook(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            output = base/'private'/'nifty_2026_dec_1min.xlsx'
            client = FakeClient({'status':'failure','data':{}})
            with self.assertRaises(RuntimeError):
                fetch.fetch_once(client,base,output,datetime(2026,12,21,9,17,tzinfo=ZoneInfo('Asia/Kolkata')))
            self.assertFalse(output.exists())

    def test_private_seed_supplies_history_without_data_workbook(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)
            output=base/'nifty_2026_dec_1min.xlsx'
            private_seed=base/('seed_'+output.name)
            pd.DataFrame([{'datetime':'2026-12-18 15:29','open':100,'high':101,
                           'low':99,'close':100}]).to_excel(private_seed,sheet_name='1min',index=False)
            frame=fetch.seed(base/'missing_data_folder',output)
            self.assertEqual(len(frame),1)
            self.assertEqual(frame.close.iloc[0],100)

    def test_monday_request_starts_with_first_missing_monday_minute(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            output = base/'nifty_2026_dec_1min.xlsx'
            pd.DataFrame([{'datetime':'2026-12-18 15:29','open':100,'high':101,
                           'low':99,'close':100}]).to_excel(output,sheet_name='1min',index=False)
            client = FakeClient({'status':'success','data':{'timestamp':[],
                'open':[],'high':[],'low':[],'close':[]}})
            diagnostics = {}
            count = fetch.fetch_once(client,base,output,
                datetime(2026,12,21,14,43,tzinfo=ZoneInfo('Asia/Kolkata')),
                diagnostics=diagnostics)
            self.assertEqual(count,0)
            self.assertEqual(client.calls[0]['from_date'],'2026-12-21 09:14:00')
            self.assertEqual(diagnostics['first_needed'],'2026-12-21 09:15:00')
            self.assertEqual(diagnostics['api_rows'],0)
            self.assertEqual(diagnostics['in_range_rows'],0)

    def test_eod_snapshot_compares_each_minute_without_changing_live_workbook(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            live_path = base/'nifty_2026_dec_1min.xlsx'
            labels = pd.date_range('2026-12-21 09:15', '2026-12-21 15:10', freq='min')
            frame = pd.DataFrame({'datetime':labels, 'open':100., 'high':101.,
                                  'low':99., 'close':100.})
            frame.loc[1,'close'] = 100.5
            frame = frame[frame.datetime != labels[2]]
            frame.to_excel(live_path,sheet_name='1min',index=False)
            original = live_path.read_bytes()
            stamps = [int(t.tz_localize('Asia/Kolkata').timestamp()) for t in labels]
            client = FakeClient({'status':'success','data':{'timestamp':stamps,
                'open':[100.]*len(labels),'high':[101.]*len(labels),
                'low':[99.]*len(labels),'close':[100.]*len(labels)}})
            temp_path = base/'temp.xlsx'
            report_path = base/'eod_report.csv'
            result = run_eod_compare(client,labels[0].date(),live_path,temp_path,report_path)
            self.assertEqual(result['checked_minutes'],356)
            self.assertEqual(result['matches'],354)
            self.assertEqual(result['mismatches'],2)
            report = pd.read_csv(report_path)
            self.assertEqual(report.loc[1,'result'],'PRICE_MISMATCH')
            self.assertEqual(report.loc[1,'different_fields'],'CLOSE')
            self.assertEqual(report.loc[2,'result'],'MISSING_LIVE')
            self.assertEqual(result['price_mismatches'],1)
            self.assertEqual(result['missing_minutes'],1)
            self.assertEqual(result['bad_minutes'],['09:16','09:17'])
            self.assertEqual(len(pd.read_excel(temp_path)),356)
            self.assertEqual(live_path.read_bytes(),original)
            self.assertEqual(client.calls[0]['from_date'],'2026-12-21 09:14:00')
            self.assertFalse(client.calls[0]['oi'])
            self.assertIn('Matched: 354/356',telegram_message(result))
            messages=[]
            self.assertTrue(notify_once(result,base/'state',sender=messages.append))
            self.assertFalse(notify_once(result,base/'state',sender=messages.append))
            self.assertEqual(len(messages),1)

    def test_dhan_failure_detail_is_useful_without_leaking_token(self):
        response={'status':'failure','remarks':{'error_code':'DH-905',
                  'error_message':'Invalid token abcdefghijklmnopqrstuvwxyz1234567890'}}
        with self.assertRaises(fetch.DhanCandleError) as raised:
            fetch.parse_rows(response,pd.Timestamp('2026-12-21 09:15'),pd.Timestamp('2026-12-21 09:16'))
        self.assertIn('DH-905',str(raised.exception))
        self.assertNotIn('abcdefghijklmnopqrstuvwxyz1234567890',str(raised.exception))

    def test_2027_rollover_creates_new_workbook_and_private_december_history(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)
            reference=base/'reference'
            private=base/'private'
            reference.mkdir()
            december=reference/'nifty_2026_dec_1min.xlsx'
            pd.DataFrame([{'datetime':'2026-12-31 15:29','open':100,'high':101,
                           'low':99,'close':100,'volume':1}]).to_excel(december,sheet_name='1min',index=False)
            original=december.read_bytes()
            stamp=int(pd.Timestamp('2027-01-04 09:15',tz='Asia/Kolkata').timestamp())
            client=FakeClient({'status':'success','data':{'timestamp':[stamp],
                'open':[101],'high':[102],'low':[100],'close':[101]}})
            january=private/'nifty_2027_jan_1min.xlsx'
            count=fetch.fetch_once(client,reference,january,datetime(2027,1,4,9,16,tzinfo=ZoneInfo('Asia/Kolkata')))
            self.assertEqual(count,1)
            self.assertTrue(january.is_file())
            self.assertTrue((private/'nifty_2026_dec_1min.xlsx').is_file())
            self.assertEqual({p.name for p in monitor.select_files(private,None,datetime(2027,1,4).date())},
                             {'nifty_2026_dec_1min.xlsx','nifty_2027_jan_1min.xlsx'})
            self.assertEqual(december.read_bytes(),original)

    def test_catch_up_fills_missing_0915_without_changing_existing_prices(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)
            output=base/'nifty_2026_dec_1min.xlsx'
            pd.DataFrame([{'datetime':'2026-12-21 09:16','open':100,'high':102,
                           'low':99,'close':101}]).to_excel(output,sheet_name='1min',index=False)
            stamps=[int(pd.Timestamp(f'2026-12-21 09:{m:02d}',tz='Asia/Kolkata').timestamp())
                    for m in (15,16,17)]
            client=FakeClient({'status':'success','data':{'timestamp':stamps,
                'open':[98,999,101],'high':[99,1000,103],
                'low':[97,998,100],'close':[98,999,102]}})
            count=fetch.fetch_once(client,base,output,datetime(2026,12,21,9,18,tzinfo=ZoneInfo('Asia/Kolkata')))
            saved=pd.read_excel(output)
            self.assertEqual(count,2)
            self.assertEqual(saved.datetime.dt.strftime('%H:%M').tolist(),['09:15','09:16','09:17'])
            self.assertEqual(saved.loc[1,'close'],101)
            self.assertTrue(client.calls[0]['from_date'].endswith('09:14:00'))

    def test_existing_reference_is_copied_privately_when_already_current(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)
            reference=base/'reference'
            reference.mkdir()
            output=base/'private'/'nifty_2026_dec_1min.xlsx'
            source=reference/output.name
            pd.DataFrame([{'datetime':'2026-12-21 09:15','open':100,'high':101,
                           'low':99,'close':100,'volume':20}]).to_excel(source,sheet_name='1min',index=False)
            original=source.read_bytes()
            client=FakeClient({'status':'success','data':{'timestamp':[],
                'open':[],'high':[],'low':[],'close':[]}})
            count=fetch.fetch_once(client,reference,output,datetime(2026,12,21,9,16,tzinfo=ZoneInfo('Asia/Kolkata')))
            self.assertEqual(count,0)
            self.assertTrue(output.is_file())
            self.assertEqual(pd.read_excel(output).columns.tolist(),fetch.COLUMNS)
            self.assertEqual(source.read_bytes(),original)

    def test_atm_nearest_expiry_and_one_exchange_lot(self):
        with tempfile.TemporaryDirectory() as folder:
            master = Path(folder)/'master.csv'
            rows=[]
            for strike in (100,150):
                for expiry in ('2026-12-22','2026-12-29'):
                    rows.append(dict(SEM_EXM_EXCH_ID='NSE',SEM_SEGMENT='D',SEM_INSTRUMENT_NAME='OPTIDX',
                        SEM_TRADING_SYMBOL=f'NIFTY-{expiry}-{strike}-CE',SEM_OPTION_TYPE='CE',
                        SEM_EXPIRY_DATE=expiry,SEM_STRIKE_PRICE=str(strike),SEM_LOT_UNITS='65',
                        SEM_SMST_SECURITY_ID=str(strike+int(expiry[-2:]))))
            pd.DataFrame(rows).to_csv(master,index=False)
            contract=broker.resolve_atm(master,141,'CE','2026-12-21')
            self.assertEqual((contract['strike'],contract['expiry'],contract['quantity']),
                             (150.,'2026-12-22',65))

    def test_master_refresh_keeps_only_nifty_options_locally(self):
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'nifty_options.csv'
            tomorrow=(pd.Timestamp.now(tz='Asia/Kolkata')+pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            rows=[dict(SEM_EXM_EXCH_ID='NSE',SEM_SEGMENT='D',SEM_INSTRUMENT_NAME='OPTIDX',
                SEM_TRADING_SYMBOL=f'{symbol}-TEST',SEM_OPTION_TYPE='CE',SEM_EXPIRY_DATE=tomorrow,
                SEM_STRIKE_PRICE='100',SEM_LOT_UNITS='65',SEM_SMST_SECURITY_ID='123')
                for symbol in ('NIFTY','BANKNIFTY')]
            response=type('Response',(),{'content':pd.DataFrame(rows).to_csv(index=False).encode(),
                'raise_for_status':lambda self:None})()
            session=type('Session',(),{'get':lambda self,url,timeout:response})()
            count=broker.refresh_nifty_master(target,session)
            self.assertEqual(count,1)
            saved=pd.read_csv(target)
            self.assertEqual(saved.SEM_TRADING_SYMBOL.tolist(),['NIFTY-TEST'])

    def test_live_entry_and_index_exit_are_durable_and_not_duplicated(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)
            master=base/'master.csv'
            master.write_text('master')
            bot=broker.Broker('test-client','test-token',master,base/'state.json')
            contract={'security_id':'123','symbol':'NIFTY-TEST','quantity':65,'strike':100.,
                      'expiry':'2026-12-22','side':'CE'}
            entry={'action':'BUY_OPTION','date':'2026-12-21','entry_time':'10:00','side':'CE',
                   'setup':'ICT_IDLE','entry':101.}
            exit_event={**entry,'action':'EXIT'}
            with patch.object(broker,'resolve_atm',return_value=contract), \
                 patch.object(bot,'_position_qty',side_effect=[0,65,65,65,65]), \
                 patch.object(bot,'_order_by_correlation',return_value={'orderStatus':'TRADED'}), \
                 patch.object(bot,'_submit',return_value={'orderId':'1'}) as submit:
                first=bot.handle({},entry)
                self.assertEqual(first['status'],'OPEN_UNVERIFIED')
                again=bot.handle({},entry)
                self.assertEqual(again['status'],'OPEN')
                historic={**exit_event,'entry_time':'09:30'}
                self.assertEqual(bot.handle({},historic)['status'],'OPEN')
                out=bot.handle({},exit_event)
                self.assertEqual(out['status'],'EXIT_UNVERIFIED')
                self.assertEqual(submit.call_count,2)
                self.assertEqual([c.args[1] for c in submit.call_args_list],['BUY','SELL'])

    def test_uncertain_entry_blocks_repeat_buy(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)
            master=base/'master.csv'
            master.write_text('master')
            bot=broker.Broker('test-client','test-token',master,base/'state.json')
            entry={'action':'BUY_OPTION','date':'2026-12-21','entry_time':'10:00','side':'CE',
                   'setup':'ICT_IDLE','entry':101.}
            contract={'security_id':'123','symbol':'NIFTY-TEST','quantity':65,'strike':100.,
                      'expiry':'2026-12-22','side':'CE'}
            with patch.object(broker,'resolve_atm',return_value=contract), \
                 patch.object(bot,'_position_qty',return_value=0), \
                 patch.object(bot,'_order_by_correlation',return_value=None), \
                 patch.object(bot,'_submit',side_effect=TimeoutError('unknown')) as submit:
                with self.assertRaisesRegex(RuntimeError,'uncertain'):
                    bot.handle({},entry)
                self.assertEqual(json.loads((base/'state.json').read_text())['status'],'ENTRY_PENDING')
                with self.assertRaisesRegex(RuntimeError,'unresolved'):
                    bot.handle({},entry)
                self.assertEqual(submit.call_count,1)


if __name__ == '__main__':
    unittest.main()
