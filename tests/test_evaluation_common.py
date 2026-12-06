"""Check the shared evaluation helpers on synthetic data."""

import unittest

import numpy as np
import pandas as pd

from evaluation.common.metrics import (
    moving_block_bootstrap_se,
    newey_west_se,
    paired_comparison,
    reading,
)
from evaluation.common.realized_vol import forward_realized_vol


class TestMetrics(unittest.TestCase):
    def test_newey_west_lag_zero_is_iid_se(self):
        x = np.random.default_rng(0).normal(size=500)
        self.assertAlmostEqual(newey_west_se(x, lag=0), x.std() / np.sqrt(x.size), places=12)

    def test_newey_west_grows_with_positive_autocorrelation(self):
        rng = np.random.default_rng(1)
        e = rng.normal(size=2000)
        ar = np.empty_like(e)
        ar[0] = e[0]
        for t in range(1, e.size):
            ar[t] = 0.8 * ar[t - 1] + e[t]
        self.assertGreater(newey_west_se(ar, lag=21), 2 * newey_west_se(ar, lag=0))

    def test_bootstrap_close_to_iid_se_for_iid_data(self):
        x = np.random.default_rng(2).normal(size=1000)
        iid = x.std(ddof=1) / np.sqrt(x.size)
        self.assertAlmostEqual(moving_block_bootstrap_se(x, block=5, reps=3000), iid, delta=0.25 * iid)

    def test_bootstrap_is_reproducible(self):
        x = np.random.default_rng(3).normal(size=300)
        self.assertEqual(moving_block_bootstrap_se(x), moving_block_bootstrap_se(x))

    def test_paired_comparison_sign_and_nan_handling(self):
        rng = np.random.default_rng(4)
        b = rng.normal(size=400)
        a = b + 0.5 + rng.normal(scale=0.1, size=400)
        a[10] = np.nan
        result = paired_comparison(a, b)
        self.assertEqual(result["n_dates"], 399)
        self.assertGreater(result["mean_difference"], 0.4)
        self.assertEqual(result["reading"], "clear difference")

    def test_paired_comparison_requires_alignment(self):
        with self.assertRaises(ValueError):
            paired_comparison(np.zeros(5), np.zeros(6))

    def test_reading_thresholds(self):
        self.assertEqual(reading(0.5), "no detectable difference")
        self.assertEqual(reading(-1.5), "weak evidence")
        self.assertEqual(reading(2.5), "clear difference")


class TestForwardRealizedVol(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2024-01-01", periods=60)
        returns = np.random.default_rng(5).normal(scale=0.01, size=60)
        self.table = pd.DataFrame({"date": dates, "log_return": returns})

    def test_matches_brute_force(self):
        forward = forward_realized_vol(self.table, window=21)
        r = self.table["log_return"].to_numpy()
        for t in (0, 10, 37):
            expected = np.std(r[t + 1 : t + 22], ddof=1) * np.sqrt(252)
            self.assertAlmostEqual(forward.iloc[t], expected, places=12)

    def test_incomplete_window_is_nan(self):
        forward = forward_realized_vol(self.table, window=21)
        self.assertTrue(forward.iloc[-21:].isna().all())
        self.assertTrue(np.isfinite(forward.iloc[-22]))

    def test_uses_only_future_returns(self):
        changed = self.table.copy()
        changed.loc[5, "log_return"] = 0.5  # a shock on day 5
        before = forward_realized_vol(self.table)
        after = forward_realized_vol(changed)
        self.assertEqual(before.iloc[5], after.iloc[5])
        self.assertNotEqual(before.iloc[4], after.iloc[4])


if __name__ == "__main__":
    unittest.main()
