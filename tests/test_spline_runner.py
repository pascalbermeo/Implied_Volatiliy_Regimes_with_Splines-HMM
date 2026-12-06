"""Exercise saved-model reconstruction, holdout isolation, and date retention."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

from splines.fit_surfaces import holdout_mask
from splines.run_splines import run_pilot


class PilotRunnerTests(unittest.TestCase):
    def test_persisted_predictions_exclude_heldout_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            (inputs / "options").mkdir(parents=True)
            (inputs / "quality").mkdir()
            x, maturity = np.meshgrid(np.linspace(-0.3, 0.3, 50), np.array([7, 15, 30, 60, 90, 120, 180, 270, 365]) / 365)
            x, maturity = x.ravel(), maturity.ravel()
            frame = pd.DataFrame({
                "secid": 108105, "date": pd.Timestamp("2015-09-01"),
                "optionid": np.arange(len(x)), "split": "development",
                "fit_eligible": True, "log_moneyness": x, "maturity_years": maturity,
                "implied_volatility": 0.2 - 0.1*x + 0.2*x*x + 0.05*maturity,
            })
            path = inputs / "options" / "2015-09.parquet"
            frame.to_parquet(path, index=False)
            pd.DataFrame({
                "date": ["2015-09-01", "2015-09-02"], "month": "2015-09",
                "split": "development", "fit_eligible_rows": [len(frame), 0],
            }).to_csv(inputs / "quality" / "daily_summary.csv", index=False)
            first = root / "first"
            second = root / "second"
            with redirect_stdout(io.StringIO()):
                run_pilot(output_dir=first, input_dir=inputs)
            before = pd.read_parquet(first / "heldout_predictions.parquet")
            mask = holdout_mask(frame)
            self.assertSetEqual(set(before.optionid), set(frame.loc[mask, "optionid"]))
            frame.loc[mask, "implied_volatility"] += 0.05
            frame.to_parquet(path, index=False)
            with redirect_stdout(io.StringIO()):
                run_pilot(output_dir=second, input_dir=inputs)
            after = pd.read_parquet(second / "heldout_predictions.parquet")
            np.testing.assert_array_equal(before.optionid, after.optionid)
            np.testing.assert_allclose(before.predicted_iv, after.predicted_iv, rtol=0, atol=0)
            np.testing.assert_allclose(before.training_mean_iv, after.training_mean_iv, rtol=0, atol=0)
            features = pd.read_parquet(first / "daily_features.parquet")
            changed_features = pd.read_parquet(second / "daily_features.parquet")
            self.assertGreater(abs(features.at[0, "atm_level"] - changed_features.at[0, "atm_level"]), 1e-4)
            self.assertEqual(len(features), 2)
            self.assertEqual(features.at[1, "fit_status"], "no_eligible_data")
            self.assertTrue(pd.isna(features.at[1, "atm_level"]))
            with np.load(first / "surface_fits.npz", allow_pickle=False) as saved:
                coefficients = saved["score_coefficients"][0]
                degree = int(saved["degree"])
                basis_x = BSpline(saved["knots_x"], np.eye(coefficients.shape[0]), degree, extrapolate=False)(before.log_moneyness)
                basis_t = BSpline(saved["knots_t"], np.eye(coefficients.shape[1]), degree, extrapolate=False)(before.maturity_years)
                reconstructed = np.einsum("ij,jk,ik->i", basis_x, coefficients, basis_t)
                np.testing.assert_allclose(reconstructed, before.predicted_iv, rtol=1e-12, atol=1e-12)
                self.assertTrue(np.isnan(saved["score_coefficients"][1]).all())
            metadata = json.loads((first / "run.json").read_text())
            self.assertEqual(metadata["status"], "complete_with_failures")
            self.assertEqual(metadata["model_roles"]["score"], "excludes heldout observations")
            with self.assertRaises(FileExistsError):
                run_pilot(output_dir=first, input_dir=inputs)

    def test_rejects_validation_and_evaluation_before_reading_data(self):
        for month in ("2015-08", "2024-01", "2025-01", "2015-9"):
            with self.subTest(month=month), self.assertRaises(ValueError):
                run_pilot(month=month, input_dir=Path("/not/a/data/directory"))


if __name__ == "__main__":
    unittest.main()
