"""No network calls: feed boundaries, timing and durable alert de-duplication."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import logging
import json
import tempfile
import unittest
import io
from contextlib import redirect_stdout
from unittest.mock import patch
import pandas as pd
import shared_file_monitor as monitor


def bars(day, periods=375):
    ts = pd.date_range(day+' 09:15', periods=periods, freq='min')
    return pd.DataFrame({'datetime': ts, 'open': 100., 'high': 102., 'low': 98., 'close': 101.})


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.previous = bars('2026-12-10')
        self.today = bars('2026-12-11', 14)
        self.raw = pd.concat([self.previous, self.today], ignore_index=True)
        self.now = datetime(2026, 12, 11, 9, 28, 5, tzinfo=monitor.IST)

    def test_session_boundaries_in_ist(self):
        for h, m, expected in [(9,13,'waiting'), (9,14,'monitoring'), (15,29,'monitoring'), (15,30,'closed')]:
            self.assertEqual(monitor.session_phase(self.now.replace(hour=h, minute=m)), expected)
        self.assertEqual(monitor.session_phase(self.now.replace(day=12)), 'closed')
        self.assertEqual(monitor.session_phase(self.now.replace(day=12), True), 'monitoring')

    def test_utc_server_clock_and_reference_workbook_dates(self):
        self.assertEqual(monitor.session_phase(datetime(2026,12,14,3,44,tzinfo=timezone.utc)), 'monitoring')
        self.assertEqual(monitor.session_phase(datetime(2026,12,14,10,0,tzinfo=timezone.utc)), 'closed')
        workbook = monitor.parse_times(pd.Series(['01-12-2026 09:15','14-12-2026 09:16']))
        self.assertEqual(workbook.iloc[0],pd.Timestamp('2026-12-01 09:15'))
        self.assertEqual(workbook.iloc[1],pd.Timestamp('2026-12-14 09:16'))
        utc = monitor.parse_times(pd.Series(['2026-12-14T03:45:00+00:00']))
        self.assertEqual(utc.iloc[0],pd.Timestamp('2026-12-14 09:15'))

    def test_month_rollover_selects_only_current_and_previous_workbooks(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ('nifty_2027_jan_1min.xlsx','nifty_2026_dec_1min.xlsx',
                         'nifty_2026_nov_1min.xlsx','vix_2027_5min.csv'):
                (root/name).touch()
            selected=monitor.select_files(root,None,datetime(2027,1,4).date())
            self.assertEqual({p.name for p in selected},{'nifty_2027_jan_1min.xlsx','nifty_2026_dec_1min.xlsx'})

    def test_opening_decision_excludes_latest_hlc_and_forming_candle(self):
        def fake(closed, opening, previous, profile, options):
            self.assertEqual(closed.datetime.iloc[-1], pd.Timestamp('2026-12-11 09:26'))
            self.assertEqual(opening, {'datetime': pd.Timestamp('2026-12-11 09:27'), 'open': 100.})
            self.assertEqual(previous, (102., 98., 101.))
            return {'profile': profile, 'as_of': str(opening['datetime']), 'actions': [], 'position': None}
        with patch.object(monitor.adapter, 'decision', side_effect=fake) as engine:
            monitor.evaluate(self.raw, self.now, 'SMC56')
            changed = self.raw.copy()
            changed.loc[changed.datetime >= '2026-12-11 09:27', ['high','low','close']] = [999., 1., 900.]
            monitor.evaluate(changed, self.now, 'SMC56')
            self.assertEqual(engine.call_count, 2)

    def test_completed_exit_is_recovered_and_deduplicated(self):
        event = {'action':'EXIT','signal_time':'09:20','entry_time':'09:21',
                 'exit_time':'09:26','side':'PE','setup':'CORE','entry':100.,
                 'sl':110.,'exit_price':90.,'net':8.,'mfe':12.}
        response = {'profile':'SMC56','as_of':'2026-12-11 09:27:00',
                    'actions':[], 'completed_exits':[event]}
        with patch.object(monitor.adapter,'decision',return_value=response):
            result = monitor.evaluate(self.raw,self.now,'SMC56')
        self.assertEqual(result['actions'],[event])
        with tempfile.TemporaryDirectory() as folder:
            ledger = monitor.AlertLedger(Path(folder)/'state.sqlite3')
            sent = []
            logger = logging.getLogger('exit_recovery')
            monitor.deliver(result,ledger,sent.append,logger)
            ledger.db.close()
            ledger = monitor.AlertLedger(Path(folder)/'state.sqlite3')
            monitor.deliver(result,ledger,sent.append,logger)
            ledger.db.close()
        self.assertEqual(len(sent),1)
        self.assertIn('+10.00 gross | +8.00 net pts',sent[0])
        self.assertIn('+12.00 NIFTY pts',sent[0])

    def test_latest_completed_nifty_candle_checks_active_exit(self):
        exit_event = {'action':'EXIT','signal_time':'09:20','entry_time':'09:21',
                      'exit_time':'09:27','side':'CE','setup':'CORE','entry':100.,
                      'sl':90.,'exit_price':95.,'net':-7.}
        calls = []
        def decide(closed, opening, previous, profile, options):
            calls.append((closed, opening))
            return {'profile':profile, 'as_of':str(opening['datetime']),
                    'actions':[], 'position':{'row':{} } if len(calls) == 1 else None,
                    'completed_exits':[] if len(calls) == 1 else [exit_event]}
        with patch.object(monitor.adapter, 'decision', side_effect=decide):
            result = monitor.evaluate(self.raw, self.now, 'SMC56')
        self.assertEqual(result['actions'], [exit_event])
        self.assertEqual(calls[1][0].datetime.iloc[-1], pd.Timestamp('2026-12-11 09:27'))
        self.assertEqual(calls[1][1]['open'], float(self.today.close.iloc[-1]))

    def test_recovered_exit_precedes_same_minute_entry(self):
        entry = {'action':'BUY_OPTION','signal_time':'09:26','entry_time':'09:27',
                 'side':'CE','setup':'CORE','entry':100.,'sl':90.}
        exit_event = dict(entry,action='EXIT',side='PE',signal_time='09:20',
                          entry_time='09:21',exit_time='09:27',exit_price=110.,net=-12.)
        response = {'profile':'SMC56','as_of':'2026-12-11 09:27:00',
                    'actions':[entry], 'completed_exits':[exit_event]}
        with patch.object(monitor.adapter,'decision',return_value=response):
            result = monitor.evaluate(self.raw,self.now,'SMC56')
        self.assertEqual(result['actions'],[exit_event,entry])

    def test_entry_risk_and_directional_exit_pnl(self):
        result = {'profile':'SMC56','as_of':'2026-12-14 11:00:00',
                  'confirmed_at':self.now.isoformat()}
        event = {'action':'BUY_OPTION','signal_time':'10:53','entry_time':'10:54',
                 'side':'PE','setup':'SMC_NEW_DOUBLE','entry':25881.95,'sl':25893.25}
        message = monitor.alert_text(result,event)
        self.assertIn('Risk  : 11.30 pts',message)
        self.assertIn('SELL | PE',message)
        self.assertIn('SHADOW_INDEX',message)
        self.assertNotIn('PAPER_FILLED',message)
        event.update(action='EXIT',exit_time='10:59',exit_price=25893.25,net=-13.30)
        self.assertIn('-11.30 gross | -13.30 net pts',monitor.alert_text(result,event))
        event.update(side='CE',entry=100.,sl=90.,exit_price=120.,net=18.)
        self.assertIn('+20.00 gross | +18.00 net pts',monitor.alert_text(result,event))

    def test_stale_and_missing_live_candles_are_blocked(self):
        with self.assertRaisesRegex(monitor.FeedError, 'Stale'):
            monitor.evaluate(self.raw[self.raw.datetime < '2026-12-11 09:27'], self.now, 'SMC56')
        missing = self.raw[self.raw.datetime != '2026-12-11 09:15']
        with self.assertRaisesRegex(monitor.FeedError, 'gaps'):
            monitor.evaluate(missing, self.now, 'SMC56', self.raw)

    def test_history_can_supply_previous_day_only(self):
        without_previous_open = self.raw[self.raw.datetime != '2026-12-10 09:15']
        with patch.object(monitor.adapter, 'decision', return_value={'profile':'SMC56','as_of':'2026-12-11 09:27','actions':[]}):
            result = monitor.evaluate(without_previous_open, self.now, 'SMC56', self.previous)
            self.assertEqual(result['source_latest'], '2026-12-11 09:27:00')

    def test_incomplete_previous_day_uses_no_previous_context(self):
        previous = bars('2026-12-10', 349)
        raw = pd.concat([previous, self.today], ignore_index=True)
        def decide(closed, opening, prior, profile, options):
            self.assertIsNone(prior)
            return {'profile':profile, 'as_of':str(opening['datetime']),
                    'actions':[{'action':'BUY_OPTION','signal_time':'09:26',
                                'entry_time':'09:27','side':'PE','setup':'CORE',
                                'entry':100.,'sl':110.}]}
        with patch.object(monitor.adapter, 'decision', side_effect=decide):
            result = monitor.evaluate(raw, self.now, 'SMC56')
        self.assertEqual(result['actions'][0]['action'], 'BUY_OPTION')
        self.assertEqual(result['previous_context'],
                         'UNAVAILABLE latest_prior=2026-12-10 candles=349/375')

    def test_pqs_context_uses_complete_live_workbook_history(self):
        dates = pd.bdate_range(end='2026-12-18', periods=20)
        history = pd.concat([bars(str(day.date())) for day in dates[:15]], ignore_index=True)
        workbook = pd.concat([*(bars(str(day.date())) for day in dates[15:]),
                              bars('2026-12-21', 349), bars('2026-12-22', 14)], ignore_index=True)
        context = monitor.live_pqs_context(workbook, history, datetime(2026,12,22).date())
        self.assertEqual(context, (4., 4.))
        def decide(closed, opening, previous, profile, options, pqs_context=None):
            self.assertEqual(pqs_context, (4., 4.))
            return {'profile':profile, 'as_of':str(opening['datetime']), 'actions':[]}
        with patch.object(monitor.adapter, 'decision', side_effect=decide):
            monitor.evaluate(workbook, datetime(2026,12,22,9,28,5,tzinfo=monitor.IST), 'SMC56', history)

    def test_csv_and_xlsx_dates_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            csv = Path(folder)/'data.csv'
            xlsx = Path(folder)/'data.xlsx'
            self.raw.to_csv(csv,index=False)
            text = self.raw.copy()
            text['datetime'] = text.datetime.dt.strftime('%d-%m-%Y %H:%M')
            text.to_excel(xlsx,sheet_name='1min',index=False)
            pd.testing.assert_frame_equal(monitor.SharedFeed().read([csv]), monitor.SharedFeed().read([xlsx]))
            with self.assertRaisesRegex(monitor.FeedError,'Duplicate'):
                monitor.SharedFeed().read([csv,xlsx])

    def test_restart_deduplication_and_ambiguous_timeout(self):
        result = {'profile':'SMC56','as_of':'2026-12-11 09:27:00','confirmed_at':self.now.isoformat(),
                  'actions':[{'action':'BUY_OPTION','signal_time':'09:26','entry_time':'09:27',
                              'side':'CE','setup':'CORE','entry':100.,'sl':90.}]}
        logger = logging.getLogger('monitor_test')
        logger.addHandler(logging.NullHandler())
        for fails in (False,True):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'state.sqlite3'
                calls = []
                def sender(text):
                    calls.append(text)
                    if fails:
                        raise TimeoutError('potentially accepted')
                ledger = monitor.AlertLedger(path)
                monitor.deliver(result,ledger,sender,logger)
                ledger.db.close()
                restarted = monitor.AlertLedger(path)
                monitor.deliver(result,restarted,sender,logger)
                self.assertEqual(len(calls),1)
                self.assertEqual(restarted.db.execute('SELECT status FROM alerts').fetchone()[0],
                                 'delivery_unknown' if fails else 'sent')
                restarted.db.close()
        monitor.deliver(result,None,lambda _:self.fail('dry run sent Telegram'),logger,dry_run=True)

    def test_missing_startup_file_retries_after_one_minute_and_resumes(self):
        start = self.now.replace(hour=9, minute=27)
        class Clock(datetime):
            value = start
            @classmethod
            def now(cls, tz=None):
                return cls.value.astimezone(tz) if tz else cls.value.replace(tzinfo=None)
        delivered, waits = [], []
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'not_created_yet.csv'
            def sleep(seconds):
                waits.append(seconds)
                if delivered:
                    Clock.value = start.replace(hour=15, minute=30, second=0)
                else:
                    Clock.value += timedelta(seconds=seconds)
                    if Clock.value >= start+timedelta(minutes=1) and not path.exists():
                        self.raw.to_csv(path,index=False)
            def decide(closed, opening, previous, profile, options):
                return {'profile': profile, 'as_of': str(opening['datetime']), 'actions': []}
            def deliver(*args):
                delivered.append((Clock.value,args[0]))
            args = ['shared_file_monitor.py','--file',str(path),'--dry-run',
                    '--log-dir',str(Path(folder)/'logs'),'--poll','1','--fetch-second','0']
            with patch.object(monitor, 'datetime', Clock), patch.object(monitor.time,'sleep',side_effect=sleep), \
                 patch.object(monitor,'load_previous',return_value=None), \
                 patch.object(monitor.adapter,'decision',side_effect=decide), \
                 patch.object(monitor,'deliver',side_effect=deliver), patch('sys.argv',args), redirect_stdout(io.StringIO()):
                monitor.main()
            for handler in monitor.logging.getLogger('nifty_pullback_monitor').handlers[:]:
                handler.close()
                monitor.logging.getLogger('nifty_pullback_monitor').removeHandler(handler)
        self.assertEqual(len(delivered),1)
        self.assertEqual(delivered[0][0],start+timedelta(minutes=1))
        self.assertEqual(sum(waits[:-1]),60)
        self.assertIn('source_read_at',delivered[0][1])
        self.assertEqual(delivered[0][1]['signal_detected_at'],'2026-12-11T09:28:05+05:30')

    def test_telegram_has_separate_second_precision_timestamps(self):
        result = {'profile':'SMC56','as_of':'2026-12-11 09:27:00',
                  'confirmed_at':'2026-12-11T09:28:06+05:30',
                  'signal_detected_at':'2026-12-11T09:28:06+05:30',
                  'source_read_at':'2026-12-11T09:28:05+05:30',
                  'source_updated_at':'2026-12-11T09:28:02+05:30'}
        event = {'action':'BUY_OPTION','signal_time':'09:26','entry_time':'09:27',
                 'side':'CE','setup':'CORE','entry':100.,'sl':90.}
        message = monitor.alert_text(result,event,'2026-12-11T09:28:07+05:30')
        for label,stamp in [('Data file updated','09:28:02'),('Data read','09:28:05'),
                            ('Signal detected','09:28:06'),('Telegram send started','09:28:07')]:
            self.assertIn(f'{label}: 2026-12-11 {stamp} IST',message)

    def test_dated_telegram_text_log_contains_message_and_outcomes(self):
        result = {'profile':'SMC56','as_of':'2026-12-11 09:27:00',
                  'confirmed_at':self.now.isoformat(),
                  'actions':[{'action':'BUY_OPTION','signal_time':'09:26','entry_time':'09:27',
                              'side':'CE','setup':'CORE','entry':100.,'sl':90.}]}
        logger = logging.getLogger('telegram_audit_test')
        logger.addHandler(logging.NullHandler())
        class Clock(datetime):
            @classmethod
            def now(cls,tz=None):
                value=datetime(2026,12,14,9,28,7,tzinfo=monitor.IST)
                return value.astimezone(tz) if tz else value.replace(tzinfo=None)
        with tempfile.TemporaryDirectory() as folder, patch.object(monitor,'datetime',Clock):
            logs=Path(folder)/'logs'
            ledger=monitor.AlertLedger(Path(folder)/'alerts.sqlite3')
            audit=monitor.TelegramAudit(logs)
            entry_audit=monitor.EntryAudit(logs/'entries')
            sent=[]
            monitor.deliver(result,ledger,sent.append,logger,audit=audit,entry_audit=entry_audit)
            # Simulate a new logger/monitor instance appending after restart.
            restarted=monitor.TelegramAudit(logs)
            monitor.deliver(result,ledger,sent.append,logger,audit=restarted,entry_audit=entry_audit)
            text=(logs/'telegram_2026-12-14.txt').read_text(encoding='utf-8')
            self.assertEqual(len(sent),1)
            self.assertIn(sent[0],text)
            self.assertIn('[2026-12-14 09:28:07 IST]',text)
            self.assertIn('TELEGRAM_SENT',text)
            self.assertIn('DUPLICATE_SUPPRESSED',text)
            self.assertEqual(text.count('] SIGNAL_DETECTED |'),1)
            entries=(logs/'entries'/'entries_2026-12-14.jsonl').read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(entries),1)
            entry=json.loads(entries[0])
            self.assertEqual(entry['status'],'SIGNAL_DETECTED')
            self.assertEqual(entry['event']['action'],'BUY_OPTION')
            other=dict(result,actions=[dict(result['actions'][0],signal_time='09:30')])
            def fails(_):
                raise TimeoutError('sensitive-network-value')
            monitor.deliver(other,ledger,fails,logger,audit=audit)
            monitor.deliver(other,None,lambda _:self.fail('dry run sent'),logger,dry_run=True,audit=audit)
            text=(logs/'telegram_2026-12-14.txt').read_text(encoding='utf-8')
            self.assertIn('DELIVERY_UNKNOWN',text)
            self.assertIn('DRY_RUN_NOT_SENT',text)
            self.assertNotIn('sensitive-network-value',text)
            ledger.db.close()

    def test_telegram_send_precedes_optional_entry_and_message_logs(self):
        result={'profile':'SMC56','as_of':'2026-12-11 09:27:00',
                'confirmed_at':self.now.isoformat(),
                'actions':[{'action':'BUY_OPTION','signal_time':'09:26','entry_time':'09:27',
                            'side':'CE','setup':'CORE','entry':100.,'sl':90.}]}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            audit=monitor.TelegramAudit(root/'telegram')
            entries=monitor.EntryAudit(root/'entries')
            ledger=monitor.AlertLedger(root/'state.sqlite3')
            logger=logging.getLogger('log_order_test')
            logger.addHandler(logging.NullHandler())
            sent=[]
            def sender(message):
                self.assertFalse(list((root/'telegram').glob('telegram_*.txt')))
                self.assertFalse(list((root/'entries').glob('entries_*.jsonl')))
                sent.append(message)
            monitor.deliver(result,ledger,sender,logger,audit=audit,entry_audit=entries)
            self.assertEqual(len(sent),1)
            self.assertEqual(len(list((root/'telegram').glob('telegram_*.txt'))),1)
            self.assertEqual(len(list((root/'entries').glob('entries_*.jsonl'))),1)
            ledger.db.close()

    def test_startup_entry_and_exit_alerts_are_sent_and_logged(self):
        result={'profile':'SMC56','as_of':'2026-12-11 09:40:00','confirmed_at':self.now.isoformat(),
                'actions':[
                    {'action':'BUY_OPTION','signal_time':'09:26','entry_time':'09:27',
                     'side':'CE','setup':'CORE','entry':100.,'sl':90.},
                    {'action':'EXIT','signal_time':'09:26','entry_time':'09:27','exit_time':'09:40',
                     'side':'CE','setup':'CORE','entry':100.,'sl':90.,'exit_price':120.,'reason':'TEST_EXIT','net':18.}]}
        with tempfile.TemporaryDirectory() as folder:
            audit=monitor.TelegramAudit(Path(folder)/'logs')
            ledger=monitor.AlertLedger(Path(folder)/'state.sqlite3')
            logger=logging.getLogger('startup_test')
            logger.addHandler(logging.NullHandler())
            sent=[]
            monitor.announce_start(ledger,sent.append,logger,audit,'SMC56','shared.xlsx')
            monitor.deliver(result,ledger,sent.append,logger,audit=audit)
            self.assertEqual(len(sent),3)
            self.assertIn('PULLBACK + ICT STARTED | PAPER',sent[0])
            self.assertIn('entries and exits',sent[0])
            self.assertIn('ENTRY | NIFTY Pullback',sent[1])
            self.assertIn('EXIT | NIFTY Pullback',sent[2])
            self.assertIn('NIFTY : 100.00',sent[2])
            self.assertIn('100.00 \u2192 120.00',sent[2])
            self.assertIn('Reason: TEST_EXIT',sent[2])
            text=''.join(p.read_text(encoding='utf-8') for p in (Path(folder)/'logs').glob('telegram_*.txt'))
            for message in sent:
                self.assertIn(message,text)
            self.assertIn('STARTUP_SENT',text)
            monitor.announce_start(None,lambda _:self.fail('dry startup sent Telegram'),logger,audit,'SMC56','file',dry_run=True)
            ledger.db.close()


if __name__ == '__main__':
    unittest.main()
