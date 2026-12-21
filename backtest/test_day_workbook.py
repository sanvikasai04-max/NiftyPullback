"""Completed monthly workbook input for a dated replay."""
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from backtest.backtest import _complete_day_from_workbook


class CompletedDayWorkbookTests(unittest.TestCase):
    def test_complete_day_is_read_without_modifying_workbook(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'nifty_2026_dec_1min.xlsx'
            labels = pd.date_range('2026-12-21 09:15', periods=375, freq='min')
            pd.DataFrame({'datetime': labels, 'open': 100., 'high': 101.,
                          'low': 99., 'close': 100.}).to_excel(path, sheet_name='1min', index=False)
            original = path.read_bytes()
            frame, source = _complete_day_from_workbook(date(2026, 12, 21), root)
            self.assertEqual(source, path)
            self.assertEqual(len(frame), 375)
            self.assertEqual(frame.datetime.iloc[-1], pd.Timestamp('2026-12-21 15:29'))
            self.assertEqual(path.read_bytes(), original)

    def test_missing_minute_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'nifty_2026_dec_1min.xlsx'
            labels = pd.date_range('2026-12-21 09:15', periods=375, freq='min').delete(20)
            pd.DataFrame({'datetime': labels, 'open': 100., 'high': 101.,
                          'low': 99., 'close': 100.}).to_excel(path, sheet_name='1min', index=False)
            frame, details = _complete_day_from_workbook(date(2026, 12, 21), root)
            self.assertIsNone(frame)
            self.assertIn('09:35', details[0])


if __name__ == '__main__':
    unittest.main()
