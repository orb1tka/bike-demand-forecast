import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from forecast import REPORT, TEST_START, evaluate, features, metrics


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pred = pd.read_csv(
            REPORT / "backtest.csv",
            index_col="hour_start",
            parse_dates=["hour_start", "fit_before"],
        )

    def test_future_changes_do_not_change_today(self):
        index = pd.date_range("2012-01-01", periods=24 * 45, freq="h")
        series = pd.DataFrame(
            {"count": np.arange(len(index)), "workingday": 1, "holiday": 0}, index=index
        )
        day = "2012-02-08"
        before = features(series).loc[day]
        series.loc[day:, "count"] = 100_000
        assert_frame_equal(before, features(series).loc[day])

    def test_missing_hour_is_not_zero(self):
        index = pd.date_range("2012-01-01", periods=3 * 24, freq="h")
        series = pd.DataFrame({"count": 10.0, "workingday": 1, "holiday": 0}, index=index)
        series.iloc[3, 0] = np.nan
        x = features(series)
        self.assertTrue(pd.isna(x.lag_24.iloc[27]))
        self.assertEqual(x.mean_1d.iloc[27], 10)

    def test_rolling_fits(self):
        self.assertTrue((self.pred.index >= self.pred.fit_before).all())
        self.assertEqual(self.pred.fit_before.nunique(), 6)
        self.assertEqual(len(self.pred), 184 * 24)
        self.assertTrue(self.pred.index.is_unique)

    def test_test_set_cannot_change_selection_or_intervals(self):
        changed = self.pred.copy()
        changed.loc[TEST_START:, "actual"] = 0
        name, _, a, _ = evaluate(self.pred)
        name2, _, b, _ = evaluate(changed)
        self.assertEqual(name, name2)
        assert_frame_equal(a[["low", "high", "forecast"]], b[["low", "high", "forecast"]])

    def test_recompute_holdout(self):
        name, _, test, cov = evaluate(self.pred)
        results = metrics(test)
        published = pd.read_csv(REPORT / "metrics.csv").query('split=="test"').set_index("model")
        self.assertEqual(name, "four_weeks")
        self.assertEqual(test.actual.isna().sum(), 40)
        self.assertTrue((results.n == 2168).all())
        np.testing.assert_allclose(results.mae, published.loc[results.index, "mae"], atol=1e-6)
        self.assertTrue(
            ((test.low >= 0) & (test.forecast >= test.low) & (test.forecast <= test.high)).all()
        )
        self.assertAlmostEqual(cov, 0.8303, places=4)
