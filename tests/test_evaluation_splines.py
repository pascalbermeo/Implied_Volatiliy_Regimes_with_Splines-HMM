"""Check the spline evaluation's streamed aggregation on synthetic predictions."""

import unittest

import numpy as np
import pandas as pd

from evaluation.splines.evaluate_splines import (
    compare_with_published,
    daily_errors,
    finish,
    split_metrics,
    sufficient_statistics,
)
from splines.review_pilots import prepare_errors


def synthetic_predictions(seed=0, n_dates=6, per_date=40):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-12-23", periods=n_dates)
    rows = []
    for i, date in enumerate(dates):
        days = rng.integers(7, 366, size=per_date)
        iv = rng.uniform(0.1, 0.4, size=per_date)
        rows.append(pd.DataFrame({
            "date": date, "split": "validation" if i < n_dates // 2 else "evaluation",
            "log_moneyness": rng.uniform(-0.3, 0.3, size=per_date), "maturity_years": days / 365,
            "implied_volatility": iv, "predicted_iv": iv + rng.normal(scale=0.004, size=per_date),
            "training_mean_iv": iv.mean(), "locally_supported": rng.random(per_date) > 0.1,
            "model_role": "score",
        }))
    errors = prepare_errors(pd.concat(rows, ignore_index=True))
    errors["short"] = errors["maturity_years"].le(30 / 365 + 1e-12)
    return errors


class TestSplineAggregation(unittest.TestCase):
    def test_streamed_sums_equal_direct_metrics(self):
        errors = synthetic_predictions()
        # Stream in two chunks, as the evaluation streams months.
        cut = errors["date"].unique()[2]
        chunks = [errors[errors["date"] <= cut], errors[errors["date"] > cut]]
        stats = pd.concat([sufficient_statistics(c, ["split"]) for c in chunks])
        daily = pd.concat([daily_errors(c) for c in chunks])
        metrics = split_metrics(stats, daily).set_index("split")
        for split, part in errors.groupby("split"):
            e = part["predicted_iv"] - part["implied_volatility"]
            self.assertAlmostEqual(metrics.at[split, "pooled_rmse"], np.sqrt((e ** 2).mean()), places=14)
            self.assertAlmostEqual(metrics.at[split, "pooled_mae"], e.abs().mean(), places=14)
            per_date = part.assign(sq=e ** 2).groupby("date")["sq"].mean()
            self.assertAlmostEqual(metrics.at[split, "mean_daily_rmse"], np.sqrt(per_date).mean(), places=14)
            short = part["maturity_years"].le(30 / 365 + 1e-12)
            self.assertAlmostEqual(metrics.at[split, "short_rmse"], np.sqrt((e[short] ** 2).mean()), places=14)
            base = part["training_mean_iv"] - part["implied_volatility"]
            self.assertAlmostEqual(metrics.at[split, "constant_baseline_rmse"], np.sqrt((base ** 2).mean()),
                                   places=14)
            self.assertEqual(metrics.at[split, "n_heldout"], len(part))

    def test_bucket_counts_add_up(self):
        errors = synthetic_predictions(1)
        table = finish(sufficient_statistics(errors, ["split", "maturity_bucket", "moneyness_bucket"]),
                       ["split", "maturity_bucket", "moneyness_bucket"])
        self.assertEqual(table["n_heldout"].sum(), len(errors))

    def test_published_comparison_flags_differences(self):
        errors = synthetic_predictions(2)
        metrics = split_metrics(sufficient_statistics(errors, ["split"]), daily_errors(errors))
        metrics.insert(1, "n_dates", metrics["n_score_ok"])
        published = metrics.copy()
        self.assertTrue(compare_with_published(metrics, published)["match"].all())
        published.loc[0, "pooled_rmse"] *= 1 + 1e-6
        comparison = compare_with_published(metrics, published)
        self.assertEqual(comparison.loc[~comparison["match"], "metric"].tolist(), ["pooled_rmse"])


if __name__ == "__main__":
    unittest.main()
