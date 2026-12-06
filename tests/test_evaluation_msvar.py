"""Checks for the MS-VAR evaluation code (no 2025 data is read)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.common.metrics import newey_west_se
from evaluation.msvar.evaluate_msvar import (
    FOCAL,
    PARAMETER_SETS,
    REFERENCE,
    SPEC_PATH,
    episodes,
    hac_ols,
    load_inputs,
    paired_differences,
    protocol_spec_hash,
    read_until,
    window_end,
)
from evaluation.msvar.run_evaluation import guard
from hmm.fit_hmm import sha256_file

CLEAN = {"dirty": False, "uncommitted_paths": []}


class TestWindow(unittest.TestCase):
    def test_window_end(self):
        self.assertEqual(window_end("validation"), pd.Timestamp("2024-12-31"))
        self.assertIsNone(window_end("evaluation"))
        with self.assertRaises(ValueError):
            window_end("development")

    def test_read_until_filters_inside_reader(self):
        dates = pd.bdate_range("2024-12-20", "2025-01-10")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.parquet"
            pd.DataFrame({"date": dates, "x": np.arange(len(dates))}).to_parquet(path)
            table = read_until(path, pd.Timestamp("2024-12-31"))
        self.assertLessEqual(table["date"].max(), pd.Timestamp("2024-12-31"))
        self.assertEqual(len(table), int((dates <= "2024-12-31").sum()))

    def test_protocol_records_frozen_spec_hash(self):
        self.assertEqual(protocol_spec_hash(), sha256_file(SPEC_PATH))

    def test_validation_inputs_stop_at_2024(self):
        inputs = load_inputs("validation")
        self.assertLessEqual(inputs.frame["date"].max(), pd.Timestamp("2024-12-31"))
        self.assertFalse(inputs.frame["split"].eq("evaluation").any())
        self.assertLessEqual(inputs.underlying["date"].max(), pd.Timestamp("2024-12-31"))
        self.assertEqual(set(inputs.models), set(PARAMETER_SETS))


class TestStatistics(unittest.TestCase):
    def test_hac_intercept_matches_newey_west(self):
        x = np.random.default_rng(0).normal(size=400).cumsum() * 0.01 + np.random.default_rng(1).normal(size=400)
        for lag in (0, 21):
            beta, cov, n = hac_ols(x, np.ones(len(x)), lag=lag)
            self.assertAlmostEqual(beta[0], x.mean())
            self.assertAlmostEqual(np.sqrt(cov[0, 0]), newey_west_se(x, lag=lag), places=10)

    def test_episodes(self):
        dates = pd.Series(pd.bdate_range("2024-01-01", periods=6))
        runs = episodes(np.array([0, 0, 1, 1, 1, 0]), dates)
        self.assertEqual(runs["days"].tolist(), [2, 3, 1])
        self.assertEqual(runs["state"].tolist(), [0, 1, 0])

    def test_paired_differences_sign(self):
        dates = pd.bdate_range("2024-01-01", periods=120)
        rng = np.random.default_rng(2)
        rows = []
        for cid, shift in ((FOCAL, 1.0), (REFERENCE, 0.0)):
            for label in PARAMETER_SETS:
                rows.append(pd.DataFrame({"candidate_id": cid, "parameter_set": label, "date": dates,
                                          "split": "validation", "emission": True,
                                          "predictive_loglik": shift + rng.normal(scale=0.1, size=len(dates))}))
        table = paired_differences(pd.concat(rows), "validation")
        primary = table[table["role"].eq("primary")].iloc[0]
        self.assertGreater(primary["mean_difference"], 0.9)
        self.assertEqual(primary["reading"], "clear difference")


class TestGuard(unittest.TestCase):
    def test_evaluation_needs_flag_and_clean_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eval_v1"
            with self.assertRaises(SystemExit):
                guard("evaluation", out, False, CLEAN)
            with self.assertRaises(SystemExit):
                guard("evaluation", out, True, {"dirty": True, "uncommitted_paths": ["x"]})
            guard("evaluation", out, True, CLEAN)  # allowed once approved and clean

    def test_dry_run_naming_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                guard("validation", Path(tmp) / "eval_v2", False, CLEAN)
            existing = Path(tmp) / "dry"
            existing.mkdir()
            with self.assertRaises(SystemExit):
                guard("validation", existing, False, CLEAN)


if __name__ == "__main__":
    unittest.main()
