"""Check the Gaussian HMM evaluation on synthetic data only (no real 2024/2025 rows are read)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

from evaluation.common.metrics import newey_west_se
from evaluation.gaussian_hmm.evaluate_hmm import (
    PRIMARY,
    SENSITIVITY,
    VAR1,
    VAR_ID,
    EvaluationInputs,
    FocalModel,
    episodes,
    evaluate,
    fit_var1,
    hac_ols,
    k4_stability_table,
    ordering_check,
    read_saved,
    var1_k_step,
    var1_predictive_loglik,
    var1_stationary,
    verify_saved_outputs,
    wald_test,
    window_end,
    window_inputs,
)
from evaluation.gaussian_hmm.run_evaluation import guard
from hmm.fit_hmm import FEATURE_COLUMNS
from hmm.gaussian_hmm import HMMParams, log_likelihood
from hmm.infer_regimes import predictive_loglik_table, regime_table

SCALER = {"mean": [-2.0, 0.9, 7.0, 0.06], "std": [0.4, 0.2, 6.5, 0.1]}
TRANSFORM = {"log_atm_level": True, "standardization": SCALER}
SPLIT_SIZES = {"development": 320, "validation": 120, "evaluation": 80}
MISSING_ROW = 50


def hmm_params(K, shift=0.0):
    """A persistent K-state HMM on 4 standardized features, states ordered by feature 0."""
    means = np.zeros((K, 4))
    means[:, 0] = np.linspace(-1.2, 1.5, K) + shift
    means[:, 1] = np.linspace(0.3, -0.3, K)
    means[:, 3] = np.linspace(0.5, -0.8, K)
    stay = 0.95 if K > 1 else 1.0
    transition = np.full((K, K), (1 - stay) / max(K - 1, 1))
    np.fill_diagonal(transition, stay)
    covariances = np.array([0.25 * np.eye(4) + 0.05 for _ in range(K)])
    return HMMParams(np.full(K, 1 / K), transition, means, covariances)


def simulate_world(seed=0):
    """Feature table (dates, splits, raw features with one missing date) and an underlying table."""
    rng = np.random.default_rng(seed)
    T = sum(SPLIT_SIZES.values())
    truth = hmm_params(3)
    states = np.empty(T, dtype=int)
    states[0] = 0
    for t in range(1, T):
        states[t] = rng.choice(3, p=truth.transition[states[t - 1]])
    X = np.empty((T, 4))
    level = np.zeros(4)
    for t in range(T):  # emission plus persistence, so the VAR(1) has something to find
        level = 0.6 * level + rng.multivariate_normal(np.zeros(4), 0.05 * np.eye(4))
        X[t] = truth.means[states[t]] + level
    raw = X * np.array(SCALER["std"]) + np.array(SCALER["mean"])
    raw[:, 0] = np.exp(raw[:, 0])
    dates = pd.bdate_range("2015-09-01", periods=T + 30)
    frame = pd.DataFrame({"date": dates[30:],
                          "split": np.repeat(list(SPLIT_SIZES), list(SPLIT_SIZES.values())),
                          "fit_status": "ok"})
    for j, name in enumerate(FEATURE_COLUMNS):
        frame[name] = raw[:, j]
    frame.loc[MISSING_ROW, FEATURE_COLUMNS] = np.nan
    frame.loc[MISSING_ROW, "fit_status"] = "unsupported_features"

    vol = np.r_[np.full(30, 0.01), np.array([0.006, 0.01, 0.02])[states]]
    returns = rng.normal(scale=vol)
    underlying = pd.DataFrame({"date": dates, "log_return": returns,
                               "split": ["lookback"] * 30 + frame["split"].tolist()})
    underlying["realized_volatility_21d"] = underlying["log_return"].rolling(21).std(ddof=1) * np.sqrt(252)
    return frame, underlying


def synthetic_model_sets():
    return {
        SENSITIVITY: {"K1_full": hmm_params(1), "K2_full": hmm_params(2), "K3_full": hmm_params(3),
                      "K4_full": hmm_params(4)},
        PRIMARY: {"K1_full": hmm_params(1, 0.05), "K2_full": hmm_params(2, 0.05),
                  "K3_full": hmm_params(3, 0.05), "K4_full": hmm_params(4, 0.05)},
    }


def synthetic_focal():
    k3 = FocalModel("K3_full", "pre-registered", {PRIMARY: "primary", SENSITIVITY: "sensitivity"},
                    ("K1_full", "K2_full", VAR_ID), ("calm", "elevated", "stressed"),
                    ((0,), (1,), (2,)), ((0,), (1,), (2,)))
    k4 = FocalModel("K4_full", "exploratory", {PRIMARY: "further view", SENSITIVITY: "exploratory"},
                    ("K1_full", "K3_full", VAR_ID), ("calm", "uneasy", "recovery", "stress"),
                    ((0,), (1,), (2,), (3,)), ((0, 1), (2,), (3,)), stress_exit=(3, 2))
    return k3, k4


def synthetic_inputs(target_split="validation", world=None):
    frame, underlying = world if world is not None else simulate_world()
    frame_w, X, underlying_w = window_inputs(frame, underlying, target_split, TRANSFORM)
    statuses = {"K1_full": "comparison", "K2_full": "comparison", "K3_full": "pre-registered",
                "K4_full": "exploratory", VAR_ID: "reference"}
    dev = frame_w["split"].eq("development").to_numpy()
    references = {("K3_full", SENSITIVITY): log_likelihood(X[dev], hmm_params(3))}
    return EvaluationInputs(frame=frame_w, X=X, underlying=underlying_w, model_sets=synthetic_model_sets(),
                            focal=synthetic_focal(), target_split=target_split, scaler=SCALER,
                            statuses=statuses, fit_references=references)


class TestWindow(unittest.TestCase):
    def test_window_end_and_truncation(self):
        frame, underlying = simulate_world()
        end = window_end(frame, "validation")
        self.assertEqual(end, frame.loc[frame["split"].eq("validation"), "date"].max())
        frame_w, X, underlying_w = window_inputs(frame, underlying, "validation", TRANSFORM)
        self.assertNotIn("evaluation", set(frame_w["split"]))
        self.assertEqual(len(X), SPLIT_SIZES["development"] + SPLIT_SIZES["validation"])
        self.assertLessEqual(underlying_w["date"].max(), end)
        self.assertTrue(np.isnan(X[MISSING_ROW]).all())

    def test_rejects_bad_target_and_unordered_splits(self):
        frame, _ = simulate_world()
        with self.assertRaises(ValueError):
            window_end(frame, "development")
        shuffled = frame.copy()
        shuffled.loc[0, "split"] = "evaluation"
        with self.assertRaises(ValueError):
            window_end(shuffled, "validation")

    def test_read_saved_never_loads_later_splits(self):
        table = pd.DataFrame({"date": pd.bdate_range("2024-12-27", periods=6),
                              "split": ["validation"] * 3 + ["evaluation"] * 3, "value": np.arange(6.0)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "saved.parquet"
            table.to_parquet(path, index=False)
            loaded = read_saved(path, "validation")
            self.assertEqual(set(loaded["split"]), {"validation"})
            self.assertEqual(len(read_saved(path, "evaluation")), 6)


class TestVAR1(unittest.TestCase):
    def setUp(self):
        self.A = np.array([[0.7, 0.1], [0.0, 0.5]])
        self.c = np.array([0.2, -0.1])
        self.S = np.array([[0.5, 0.1], [0.1, 0.3]])
        rng = np.random.default_rng(1)
        X = np.zeros((6000, 2))
        for t in range(1, len(X)):
            X[t] = self.c + self.A @ X[t - 1] + rng.multivariate_normal(np.zeros(2), self.S)
        self.X = X

    def test_recovers_parameters(self):
        model = fit_var1(self.X, np.ones(len(self.X), dtype=bool))
        np.testing.assert_allclose(model.transition, self.A, atol=0.04)
        np.testing.assert_allclose(model.intercept, self.c, atol=0.04)
        np.testing.assert_allclose(model.sigma, self.S, atol=0.04)
        self.assertEqual(model.n_parameters, 2 + 4 + 3)

    def test_excludes_pairs_touching_missing_and_respects_fit_rows(self):
        X = self.X.copy()
        X[100] = np.nan
        model = fit_var1(X, np.ones(len(X), dtype=bool))
        self.assertEqual(model.n_pairs, len(X) - 1 - 2)
        rows = np.arange(len(X)) < 1000
        self.assertEqual(fit_var1(X, rows).n_pairs, 999 - 2)

    def test_predictive_densities(self):
        model = VAR1(self.c, self.A, self.S, 0)
        X = self.X[:20].copy()
        X[10] = np.nan
        ll = var1_predictive_loglik(X, model)
        self.assertTrue(np.isnan(ll[10]))
        one_step = multivariate_normal(self.c + self.A @ X[4], self.S).logpdf(X[5])
        self.assertAlmostEqual(ll[5], one_step, places=10)
        mean2 = self.c + self.A @ self.c + self.A @ self.A @ X[9]
        cov2 = self.S + self.A @ self.S @ self.A.T
        self.assertAlmostEqual(ll[11], multivariate_normal(mean2, cov2).logpdf(X[11]), places=10)
        mu, gamma = var1_stationary(model)
        np.testing.assert_allclose(gamma, self.A @ gamma @ self.A.T + self.S, atol=1e-12)
        self.assertAlmostEqual(ll[0], multivariate_normal(mu, gamma).logpdf(X[0]), places=10)

    def test_k_step_matches_iteration(self):
        model = VAR1(self.c, self.A, self.S, 0)
        mean, cov = var1_k_step(model, np.array([1.0, -1.0]), 3)
        A2 = self.A @ self.A
        np.testing.assert_allclose(mean, self.c + self.A @ self.c + A2 @ self.c + A2 @ self.A @ [1.0, -1.0])
        np.testing.assert_allclose(cov, self.S + self.A @ self.S @ self.A.T + A2 @ self.S @ A2.T)


class TestStatistics(unittest.TestCase):
    def test_hac_intercept_equals_newey_west(self):
        rng = np.random.default_rng(2)
        e = rng.normal(size=800)
        y = np.empty_like(e)
        y[0] = e[0]
        for t in range(1, y.size):
            y[t] = 0.8 * y[t - 1] + e[t]
        beta, cov, n, _ = hac_ols(y, np.ones(y.size))
        self.assertAlmostEqual(beta[0], y.mean(), places=12)
        self.assertAlmostEqual(np.sqrt(cov[0, 0]), newey_west_se(y, 21), places=12)
        self.assertEqual(n, y.size)

    def test_hac_coefficients_equal_ols_on_complete_rows(self):
        rng = np.random.default_rng(3)
        X = np.column_stack([np.ones(300), rng.normal(size=300)])
        y = X @ [1.0, 2.0] + rng.normal(size=300)
        y[[5, 77]] = np.nan
        beta, _, n, r2 = hac_ols(y, X)
        keep = np.isfinite(y)
        expected, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        np.testing.assert_allclose(beta, expected, atol=1e-10)
        self.assertEqual(n, 298)
        self.assertGreater(r2, 0.5)

    def test_wald(self):
        cov = np.diag([1.0, 0.01, 0.01])
        self.assertLess(wald_test(np.array([0.0, 1.0, 1.0]), cov, [1, 2])["p_value"], 1e-6)
        self.assertGreater(wald_test(np.array([5.0, 0.0, 0.01]), cov, [1, 2])["p_value"], 0.9)

    def test_ordering_check(self):
        groups = ((0, 1), (2,), (3,))
        self.assertTrue(ordering_check({0: 1, 1: 2, 2: 3, 3: 4}, groups)["holds"])
        self.assertTrue(ordering_check({0: 2, 1: 1, 2: 3, 3: 4}, groups)["holds"])  # order within a group is free
        self.assertFalse(ordering_check({0: 1, 1: 3.5, 2: 3, 3: 4}, groups)["holds"])
        result = ordering_check({0: 1, 2: 3, 3: 4}, groups)
        self.assertTrue(result["holds"])
        self.assertEqual(result["states_absent"], [1])
        self.assertIsNone(ordering_check({0: 1, 1: 2, 3: 4}, groups)["holds"])

    def test_episodes(self):
        runs = episodes([0, 0, 1, 1, 1, 0, 2], pd.bdate_range("2024-01-01", periods=7))
        self.assertEqual(runs["state"].tolist(), [0, 1, 0, 2])
        self.assertEqual(runs["length"].tolist(), [2, 3, 1, 1])
        self.assertEqual(runs["censored_start"].tolist(), [True, False, False, False])
        self.assertEqual(runs["censored_end"].tolist(), [False, False, False, True])
        self.assertEqual(runs["start"].iloc[1], "2024-01-03")


class TestEvaluateSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = synthetic_inputs("validation")
        cls.result = evaluate(cls.inputs)
        cls.tables = cls.result["tables"]

    def test_no_output_reaches_past_the_target_split(self):
        end = self.result["window_end"]
        for name, table in self.tables.items():
            for column in ("date", "period_end", "start", "end"):
                if column in table:
                    self.assertLessEqual(pd.to_datetime(table[column]).max(), end, f"{name}.{column}")
            if "split" in table:
                self.assertNotIn("evaluation", set(table["split"]), name)
        self.assertLessEqual(self.result["dated_regimes"]["date"].max(), end)

    def test_rejects_untruncated_inputs(self):
        frame, underlying = simulate_world()
        inputs = synthetic_inputs("validation")
        inputs.underlying = underlying  # still holds evaluation-period returns
        with self.assertRaises(ValueError):
            evaluate(inputs)

    def test_results_ignore_later_data(self):
        frame, underlying = simulate_world()
        changed_frame, changed_underlying = frame.copy(), underlying.copy()
        later = changed_frame["split"].eq("evaluation")
        changed_frame.loc[later, "atm_level"] *= 3
        changed_underlying.loc[changed_underlying["split"].eq("evaluation"), "log_return"] *= 5
        other = evaluate(synthetic_inputs("validation", (changed_frame, changed_underlying)))["tables"]
        for name in ("paired_differences", "forward_rv_by_state", "retrospective_profile", "fit_criteria"):
            pd.testing.assert_frame_equal(self.tables[name], other[name], check_exact=True)

    def test_paired_differences(self):
        paired = self.tables["paired_differences"]
        self.assertEqual(len(paired), 2 * 3 + 2 * 3)  # two focal models x two parameter sets x three comparators
        self.assertEqual(int(paired["primary_comparison"].sum()), 1)
        primary = paired[paired["primary_comparison"]].iloc[0]
        self.assertEqual((primary["model"], primary["comparator"], primary["parameter_set"]),
                         ("K3_full", "K1_full", PRIMARY))
        self.assertTrue((paired["n_dates"] == SPLIT_SIZES["validation"]).all())
        daily = self.tables["predictive_loglik_daily"]
        target = daily[daily["split"].eq("validation") & daily["parameter_set"].eq(PRIMARY)]
        wide = target.pivot(index="date", columns="model", values="loglik")
        self.assertAlmostEqual(primary["mean_difference"], (wide["K3_full"] - wide["K1_full"]).mean(), places=12)

    def test_predictive_tables_consistent(self):
        by_split = self.tables["predictive_loglik_by_split"]
        monthly = self.tables["predictive_loglik_monthly"]
        target = by_split[by_split["target_split"]].set_index(["model", "parameter_set"])["total"]
        months = monthly.groupby(["model", "parameter_set"])["total"].sum()
        pd.testing.assert_series_equal(target.sort_index(), months.sort_index(), check_names=False)
        dev = by_split[by_split["split"].eq("development")]
        self.assertTrue((dev["n_dates"] == SPLIT_SIZES["development"] - 1).all())  # one missing date
        self.assertTrue(by_split.loc[by_split["split"].eq("validation") & by_split["parameter_set"].eq(PRIMARY),
                                     "in_fit_sample"].all())
        self.assertFalse(by_split.loc[by_split["split"].eq("validation")
                                      & by_split["parameter_set"].eq(SENSITIVITY), "in_fit_sample"].any())

    def test_fit_criteria(self):
        fit = self.tables["fit_criteria"].set_index(["model", "parameter_set"])
        row = fit.loc[("K3_full", SENSITIVITY)]
        self.assertTrue(row["matches_saved"])
        self.assertEqual(row["n_observed_dates"], SPLIT_SIZES["development"] - 1)
        self.assertEqual(row["n_parameters"], 50)
        self.assertAlmostEqual(row["bic"], -2 * row["loglik"] + 50 * np.log(row["n_observed_dates"]))
        self.assertEqual(fit.loc[(VAR_ID, PRIMARY), "n_parameters"], 30)
        var = self.tables["var1_parameters"].set_index("parameter_set")
        self.assertEqual(var.at[SENSITIVITY, "n_pairs"], SPLIT_SIZES["development"] - 1 - 2)

    def test_regime_behaviour(self):
        shares = self.tables["regime_shares_target"]
        totals = shares.groupby(["model", "parameter_set", "inference"])["share"].sum()
        np.testing.assert_allclose(totals.to_numpy(), 1.0)
        self.assertEqual(set(shares["inference"]),
                         {"filtered (real-time)", "smoothed (retrospective)", "Viterbi (retrospective)"})
        checks = self.tables["atm_order_check_target"]
        self.assertEqual(len(checks), 4)
        durations = self.tables["regime_durations_target"]
        k3 = durations[durations["model"].eq("K3_full") & durations["parameter_set"].eq(SENSITIVITY)]
        np.testing.assert_allclose(k3["expected_duration_model"], 20.0)
        switches = self.tables["regime_switches_target"]
        self.assertTrue((switches["n_episodes"] == switches["n_switches"] + 1).all())

    def test_forward_rv(self):
        by_state = self.tables["forward_rv_by_state"]
        target = by_state[by_state["period"].eq("validation") & by_state["model"].eq("K3_full")
                          & by_state["parameter_set"].eq(SENSITIVITY)]
        panel = self.result["rv_panel"]
        valid = panel["split"].eq("validation") & panel["rv_forward"].notna()
        self.assertEqual(target["n_dates"].sum(), valid.sum())
        self.assertEqual(valid.sum(), SPLIT_SIZES["validation"] - 21)  # window ends with the target split
        dated = self.result["dated"][(SENSITIVITY, "K3_full")]
        joined = dated.assign(rv=panel["rv_forward"])
        joined = joined[joined["split"].eq("validation") & joined["rv"].notna()]
        for _, row in target.iterrows():
            if row["n_dates"]:
                self.assertAlmostEqual(row["mean"], joined.loc[joined["filtered_state"].eq(row["state"]), "rv"].mean())
        regression = self.tables["forward_rv_regression"]
        k4 = regression[regression["model"].eq("K4_full") & regression["period"].eq("full window")
                        & regression["parameter_set"].eq(PRIMARY)]
        self.assertEqual(len(k4), 3 + 3)  # intercept, log ATM, trailing RV, three state probabilities
        self.assertEqual(len(self.tables["forward_rv_regression_tests"]), 2 * 2 * 2)

    def test_retrospective(self):
        transitions = self.tables["transition_matrix"]
        k3 = transitions[transitions["model"].eq("K3_full") & transitions["parameter_set"].eq(SENSITIVITY)]
        self.assertEqual(len(k3), 9)
        self.assertEqual(k3["viterbi_count"].sum(), len(self.inputs.frame) - 1)
        checks = self.tables["transition_checks"]
        self.assertEqual(set(checks["model"]), {"K4_full"})
        self.assertAlmostEqual(checks.iloc[0]["model_share_of_exits"], 1 / 3)
        runs = self.tables["episodes_retrospective"]
        mine = runs[runs["model"].eq("K3_full") & runs["parameter_set"].eq(PRIMARY)]
        self.assertEqual(mine["length"].sum(), len(self.inputs.frame))
        self.assertEqual(mine["n_missing_dates"].sum(), 1)
        profile = self.tables["retrospective_profile"]
        self.assertTrue(profile["inference"].str.contains("retrospective|real-time").all())


class TestVerifySavedOutputs(unittest.TestCase):
    """The saved-output check reads only window rows and catches a changed value."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        frame, underlying = simulate_world()
        cls.world = (frame, underlying)
        X_full = window_inputs(frame, underlying, "evaluation", TRANSFORM)[1]
        cls.runs = []
        for name, models in (("run_a", ["K1_full", "K2_full", "K3_full"]), ("run_b", ["K4_full"])):
            run_dir = Path(cls.tmp.name) / name
            run_dir.mkdir()
            regimes, predictive = [], []
            for parameter_set, model_set in synthetic_model_sets().items():
                chosen = {m: model_set[m] for m in models}
                for model, params in chosen.items():
                    table = regime_table(frame, X_full, params, model)
                    table.insert(1, "parameter_set", parameter_set)
                    regimes.append(table)
                table = predictive_loglik_table(frame, X_full, chosen)
                table.insert(0, "parameter_set", parameter_set)
                predictive.append(table)
            pd.concat(regimes).to_parquet(run_dir / "regimes.parquet", index=False)
            pd.concat(predictive).to_parquet(run_dir / "predictive_loglik.parquet", index=False)
            cls.runs.append((run_dir, models))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check(self, target_split):
        inputs = synthetic_inputs(target_split, self.world)
        return verify_saved_outputs(inputs, evaluate(inputs)["dated"], self.runs)

    def test_validation_window_passes_and_skips_retrospective(self):
        results = self.check("validation")
        self.assertEqual(len(results), 8)
        self.assertTrue(all(r["passed"] for r in results))
        self.assertTrue(all("retrospective_comparison" in r for r in results))

    def test_full_window_compares_retrospective(self):
        results = self.check("evaluation")
        self.assertTrue(all(r["passed"] for r in results))
        self.assertTrue(all(r["viterbi_agreement"] == 1.0 for r in results))

    def test_detects_a_changed_value(self):
        run_dir = self.runs[0][0]
        path = run_dir / "predictive_loglik.parquet"
        original = pd.read_parquet(path)
        changed = original.copy()
        changed.loc[changed["split"].eq("validation").idxmax(), "K3_full"] += 0.1
        changed.to_parquet(path, index=False)
        try:
            results = self.check("validation")
        finally:
            original.to_parquet(path, index=False)
        failed = {(r["model"], r["parameter_set"]) for r in results if not r["passed"]}
        self.assertEqual(failed, {("K3_full", SENSITIVITY)})  # the first saved block is no_refit


class TestStabilityAndRunner(unittest.TestCase):
    def test_k4_stability_table(self):
        rows = []
        for year in (2018, 2019, 2020, 2021, 2022, 2023, 2024):
            for k, name in enumerate(("calm", "uneasy", "recovery", "stress")):
                good = name == "calm" or year == 2022
                rows.append({"end_year": year, "fit": "best", "state": k, "state_name": name,
                             "atm_level": 0.1 + 0.05 * k, "downside_skew": 1.0, "curvature": 5.0,
                             "term_structure": -0.05 if name == "stress" and year == 2022 else 0.01,
                             "expected_duration_days": 30.0, "share": 0.25,
                             "recall_vs_spec": 0.9 if good else 0.3, "precision_vs_spec": 0.9,
                             "realized_vol_21d": 0.1})
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame(rows).to_csv(Path(tmp) / "states.csv", index=False)
            detail, summary, verdict = k4_stability_table(Path(tmp))
        counts = summary.set_index("state_name")["recurring_windows"]
        self.assertEqual(counts["calm"], 4)
        self.assertEqual(counts["stress"], 1)
        self.assertFalse(verdict["k4_defensible"])
        self.assertEqual(len(detail), 28)

    def test_guard(self):
        clean = {"dirty": False, "uncommitted_paths": []}
        dirty = {"dirty": True, "uncommitted_paths": ["x.py"]}
        with tempfile.TemporaryDirectory() as tmp:
            new = Path(tmp) / "eval_v1"
            with self.assertRaises(SystemExit):
                guard("evaluation", new, open_holdout=False, git=clean)
            with self.assertRaises(SystemExit):
                guard("evaluation", new, open_holdout=True, git=dirty)
            guard("evaluation", new, open_holdout=True, git=clean)
            with self.assertRaises(SystemExit):
                guard("validation", new, open_holdout=False, git=dirty)  # dry runs must not look official
            dry = Path(tmp) / "validation_dry"
            guard("validation", dry, open_holdout=False, git=dirty)
            dry.mkdir()
            with self.assertRaises(SystemExit):
                guard("validation", dry, open_holdout=False, git=dirty)
            (Path(tmp) / "other.partial").mkdir()
            with self.assertRaises(SystemExit):
                guard("validation", Path(tmp) / "other", open_holdout=False, git=dirty)


if __name__ == "__main__":
    unittest.main()
