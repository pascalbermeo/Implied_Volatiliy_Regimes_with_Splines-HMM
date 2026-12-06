"""Check diagnostic aggregations and boundary bins independently of fitting."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from splines.review_pilots import error_metrics, grouped_errors, load_pilots, prepare_errors


class PilotReviewTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame({
            "date": pd.to_datetime(["2015-09-01", "2015-09-02", "2015-09-02", "2015-09-02"]),
            "implied_volatility": [0.2] * 4,
            "predicted_iv": [0.21, 0.17, 0.17, 0.17],
            "training_mean_iv": [0.22] * 4,
            "log_moneyness": [-0.3, -0.1, 0, 0.3],
            "maturity_years": np.array([7, 14, 30, 365]) / 365,
            "locally_supported": [False, True, True, True],
        })

    def test_pooled_and_equal_date_metrics_have_distinct_weights(self):
        result = error_metrics(prepare_errors(self.sample()))
        self.assertAlmostEqual(result["rmse"], np.sqrt((0.01**2 + 3 * 0.03**2) / 4))
        self.assertAlmostEqual(result["mean_daily_rmse"], 0.02)
        self.assertAlmostEqual(result["mae"], 0.025)
        self.assertAlmostEqual(result["bias"], -0.02)
        self.assertAlmostEqual(result["baseline_rmse"], 0.02)
        self.assertAlmostEqual(result["support_fraction"], 0.75)

    def test_group_shares_reconcile_and_zero_error_is_defined(self):
        frame = prepare_errors(self.sample())
        result = grouped_errors(frame, ["locally_supported"])
        self.assertEqual(result["n_options"].sum(), 4)
        self.assertAlmostEqual(result["sse_share"].sum(), 1)
        self.assertAlmostEqual(result["option_share"].sum(), 1)
        unsupported = result.loc[~result["locally_supported"]].iloc[0]
        self.assertAlmostEqual(unsupported["sse_share"], 1 / 28)
        frame["squared_error"] = 0.0
        self.assertTrue(grouped_errors(frame, ["locally_supported"])["sse_share"].eq(0).all())

    def test_bin_boundaries_preserve_all_observations(self):
        frame = prepare_errors(self.sample())
        self.assertEqual(frame["maturity_bucket"].astype(str).tolist(), ["7–14", "7–14", "15–30", "181–365"])
        self.assertFalse(frame["moneyness_bucket"].isna().any())
        invalid = self.sample()
        invalid.loc[0, "log_moneyness"] = -0.301
        with self.assertRaises(ValueError):
            prepare_errors(invalid)
        invalid = self.sample()
        invalid.loc[0, "predicted_iv"] = np.nan
        with self.assertRaises(ValueError):
            prepare_errors(invalid)

    def test_development_scope_is_checked_before_loading(self):
        with self.assertRaises(ValueError):
            load_pilots({"existing_month": "2024-01", "additional_months": []}, Path("/not/a/pilot/folder"))
        with self.assertRaises(ValueError):
            load_pilots({"existing_month": "2015-09", "additional_months": ["2015-09"]}, Path("/not/a/pilot/folder"))


if __name__ == "__main__":
    unittest.main()
