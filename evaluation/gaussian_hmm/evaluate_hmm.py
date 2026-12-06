"""Evaluate the Gaussian HMM regime models (docs/evaluation_protocol.md §5-§8, Amendment 1 A1.8).

Two models are evaluated (A1.8):

- K3_full, pre-registered. Parameter sets from results/hmm/refit_v1/:
  `refit_dev_val` is primary (D1 = b), `no_refit` is the sensitivity analysis.
  Comparison models K1, K2 and K5 come from the same files; their development
  fits are the hmm_v3 ones. A Gaussian VAR(1) reference (D2) is fitted here.
- K4_full, labelled exploratory. Development parameters from the draft spec
  v2 (`no_refit`) and, as a further view, the refit preview in
  results/hmm/refit_v2_preview/ (`refit_dev_val`). Its instability
  (results/hmm/stability_v1/) is reported alongside.

Analyses, all restricted to the evaluation window that ends on the last date of
the target split:
- §5 one-step predictive log-likelihood: per split, per month, per date, and
  paired daily differences against K1, K2, K5 and VAR(1) with Newey-West
  (lag 21) SEs, the moving-block bootstrap and the pre-specified reading;
- S1 descriptive fit criteria (log-likelihood, AIC, BIC on the fit sample);
- S2 filtered regime behaviour in the target split, with the ATM-order check;
- S3 forward 21-day realized volatility by filtered state, with HAC SEs, the
  ordering check and the D4 regression;
- S4 retrospective profiles, transitions and Viterbi episodes.

Integrity: the window never extends past the target split. The features and
the underlying history are truncated at its last date before any recursion
runs, and saved HMM outputs are read with a row filter on `split`, so rows of
later splits are never loaded. The default target is the 2025 evaluation
split, which the runner opens only with an explicit flag (A1.8: held until the
regime-switching VAR(1) spec is frozen). Use `--target-split validation` for
dry runs.

Parameters are read, never refitted. The VAR(1) reference is estimated by
least squares, because the protocol places its fit in the evaluation stage.
Dated quantities are recomputed from the saved parameters on the window and
checked against the saved dated outputs where these are comparable.
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats
from scipy.linalg import solve_discrete_lyapunov

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.common.metrics import NW_LAG, paired_comparison
from evaluation.common.realized_vol import WINDOW as RV_WINDOW
from evaluation.common.realized_vol import forward_realized_vol
from hmm.fit_hmm import (
    FEATURE_COLUMNS,
    apply_scaler,
    expected_durations,
    load_features,
    load_models,
    raw_matrix,
    sha256_file,
)
from hmm.gaussian_hmm import (
    HMMParams,
    emission_log_density,
    forward,
    log_likelihood,
    n_free_parameters,
    smoothed_posteriors,
    viterbi,
)

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("development", "validation", "evaluation")
TARGET_SPLITS = ("validation", "evaluation")
PRIMARY, SENSITIVITY = "refit_dev_val", "no_refit"
PARAMETER_SETS = (PRIMARY, SENSITIVITY)
FIT_SPLITS = {SENSITIVITY: ("development",), PRIMARY: ("development", "validation")}
VAR_ID = "VAR1"
COMPARISON_MODELS = ("K1_full", "K2_full", "K5_full")
PARAMETER_NAMES = ("start", "transition", "means", "covariances")
SAVED_OUTPUT_ATOL = 1e-8

INFERENCE = {
    "predictive": "one-step predictive (prospective)",
    "filtered": "filtered (real-time)",
    "smoothed": "smoothed (retrospective)",
    "viterbi": "Viterbi (retrospective)",
    "fit": "in-sample fit (descriptive)",
    "parameters": "model parameters (retrospective)",
}


@dataclass(frozen=True)
class Sources:
    """Every input path, relative to the repository root unless absolute."""

    k3_spec: Path = ROOT / "results/hmm/frozen_spec.json"
    k4_spec: Path = ROOT / "results/hmm/frozen_spec_v2_draft.json"
    k3_run: Path = ROOT / "results/hmm/refit_v1"
    k4_run: Path = ROOT / "results/hmm/refit_v2_preview"
    development_run: Path = ROOT / "results/hmm/hmm_v3"
    k4_comparison_run: Path = ROOT / "results/hmm/hmm_v4"
    stability: Path = ROOT / "results/hmm/stability_v1"
    k_checks: Path = ROOT / "results/hmm/k_checks_v1"
    features: Path = ROOT / "results/splines/daily_features.parquet"
    underlying: Path = ROOT / "data/processed/underlying_daily.parquet"
    spline_evaluation: Path = ROOT / "results/evaluation/splines/eval_v1"
    surface_fits: Path = ROOT / "results/splines/full_study_v1/surface_fits.npz"
    spline_spec: Path = ROOT / "results/splines/frozen_spec.json"
    options_dir: Path = ROOT / "data/processed/options"
    protocol: Path = ROOT / "docs/evaluation_protocol.md"


@dataclass(frozen=True)
class FocalModel:
    """A model whose regimes are interpreted (S2-S4) and compared (§5)."""

    model: str
    status: str
    parameter_roles: dict
    comparators: tuple
    state_names: tuple
    atm_order: tuple  # groups of states expected in ascending ATM level
    rv_order: tuple  # groups of states expected in ascending forward realized vol
    stress_exit: tuple | None = None  # (state, expected main destination), A1.6


@dataclass
class EvaluationInputs:
    """Everything the evaluation needs, already truncated to the window."""

    frame: pd.DataFrame  # date, split and raw features, one row per trading date
    X: np.ndarray  # standardized features; NaN rows are missing dates
    underlying: pd.DataFrame  # date, log_return, realized_volatility_21d
    model_sets: dict  # parameter_set -> {model id -> HMMParams}
    focal: tuple  # FocalModel entries
    target_split: str
    scaler: dict
    log_atm: bool = True
    statuses: dict = field(default_factory=dict)  # model id -> status label
    parameter_roles: dict = field(default_factory=dict)  # model id -> {parameter_set: role}
    spec_profiles: dict = field(default_factory=dict)  # model id -> spec profile (S2 comparison)
    fit_references: dict = field(default_factory=dict)  # (model, parameter_set) -> saved log-lik


# ---------------------------------------------------------------- generic helpers


def window_end(frame: pd.DataFrame, target_split: str) -> pd.Timestamp:
    """Last date of the target split; the splits must be contiguous and in order."""
    if target_split not in TARGET_SPLITS:
        raise ValueError(f"target split must be one of {TARGET_SPLITS}, not {target_split!r}.")
    order = frame["split"].map({s: i for i, s in enumerate(SPLITS)})
    if order.isna().any() or not order.is_monotonic_increasing:
        raise ValueError("Splits must appear in chronological order: development, validation, evaluation.")
    return pd.Timestamp(frame.loc[frame["split"].eq(target_split), "date"].max())


def allowed_splits(target_split: str) -> list:
    """Splits that end on or before the target split's last date."""
    return list(SPLITS[: SPLITS.index(target_split) + 1])


def truncate(table: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Rows dated on or before `end`, in date order."""
    return table.loc[table["date"].le(end)].sort_values("date").reset_index(drop=True)


def window_inputs(full: pd.DataFrame, underlying: pd.DataFrame, target_split: str, transform: dict):
    """Truncate features and underlying at the target split's last date, then standardize.

    Everything downstream sees only these rows, so no quantity can depend on a
    later date.
    """
    end = window_end(full, target_split)
    frame = truncate(full, end)
    if not frame["split"].isin(allowed_splits(target_split)).all():
        raise ValueError("Window contains a split later than the target split.")
    X = apply_scaler(raw_matrix(frame, bool(transform["log_atm_level"])), transform["standardization"])
    return frame, X, truncate(underlying, end)


def period_label(dates) -> tuple:
    dates = pd.to_datetime(pd.Series(dates))
    if dates.empty:
        return None, None
    return str(dates.min().date()), str(dates.max().date())


def label(table: pd.DataFrame, model, status, parameter_set, role, inference, period, dates) -> pd.DataFrame:
    """Prefix the columns every output carries: model, inference method and period."""
    start, end = period_label(dates)
    front = {"model": model, "model_status": status, "parameter_set": parameter_set,
             "parameter_role": role, "inference": inference, "period": period,
             "period_start": start, "period_end": end}
    table = table.copy()
    for i, (name, value) in enumerate(front.items()):
        table.insert(i, name, value)
    return table


def feature_unit_means(params: HMMParams, scaler: dict, log_atm: bool) -> np.ndarray:
    """State means back in feature units (ATM level as a decimal IV)."""
    raw = params.means * np.asarray(scaler["std"]) + np.asarray(scaler["mean"])
    if log_atm:
        raw[:, 0] = np.exp(raw[:, 0])
    return raw


def describe_order(groups, names) -> str:
    parts = []
    for group in groups:
        labels = [names[s] if s < len(names) else str(s) for s in group]
        parts.append(labels[0] if len(labels) == 1 else "{" + ", ".join(labels) + "}")
    return " < ".join(parts)


def ordering_check(means: dict, groups) -> dict:
    """Whether group means rise strictly from one group to the next.

    Each group may hold several states whose relative order is not specified
    (e.g. {calm, uneasy} < recovery < stress). States without observations are
    skipped; a group with none of its states observed makes the check not
    assessable (holds = None).
    """
    present = [[s for s in g if s in means and np.isfinite(means[s])] for g in groups]
    absent = [s for g in groups for s in g if s not in means or not np.isfinite(means[s])]
    if any(not g for g in present):
        return {"holds": None, "states_absent": absent}
    holds = all(max(means[s] for s in present[i]) < min(means[s] for s in present[i + 1])
                for i in range(len(present) - 1))
    return {"holds": bool(holds), "states_absent": absent}


def episodes(states, dates) -> pd.DataFrame:
    """Runs of consecutive equal states; the first and last runs are censored by the sample."""
    states = np.asarray(states)
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    if states.size == 0:
        return pd.DataFrame(columns=["episode", "state", "start", "end", "length",
                                     "censored_start", "censored_end"])
    breaks = np.flatnonzero(np.diff(states) != 0) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, states.size] - 1
    return pd.DataFrame({
        "episode": np.arange(1, starts.size + 1),
        "state": states[starts].astype(int),
        "start": dates.iloc[starts].dt.date.astype(str).to_numpy(),
        "end": dates.iloc[ends].dt.date.astype(str).to_numpy(),
        "length": ends - starts + 1,
        "censored_start": starts == 0,
        "censored_end": ends == states.size - 1,
    })


def hac_ols(y, X, lag: int = NW_LAG):
    """OLS with a Newey-West (Bartlett) covariance; lags count rows of the date grid.

    Rows with a missing value are excluded but keep their place in time, so a
    lag of k always means k trading dates. With only an intercept, the
    standard error equals evaluation.common.metrics.newey_west_se.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if valid.sum() <= X.shape[1]:
        raise ValueError("Too few complete rows for the regression.")
    Xv = np.where(valid[:, None], X, 0.0)
    yv = np.where(valid, y, 0.0)
    xtx = Xv.T @ Xv
    beta = np.linalg.solve(xtx, Xv.T @ yv)
    resid = (yv - Xv @ beta) * valid
    scores = Xv * resid[:, None]
    meat = scores.T @ scores
    for k in range(1, min(lag, len(y) - 1) + 1):
        gamma = scores[k:].T @ scores[:-k]
        meat += (1 - k / (lag + 1)) * (gamma + gamma.T)
    bread = np.linalg.inv(xtx)
    cov = bread @ meat @ bread
    y_valid = y[valid]
    r2 = 1 - float(resid[valid] @ resid[valid]) / float(((y_valid - y_valid.mean()) ** 2).sum())
    return beta, cov, int(valid.sum()), r2


def wald_test(beta, cov, index) -> dict:
    """Joint Wald test that the indexed coefficients are zero (HAC covariance)."""
    index = list(index)
    if not index:
        return {"wald_statistic": np.nan, "df": 0, "p_value": np.nan}
    theta = beta[index]
    statistic = float(theta @ np.linalg.solve(cov[np.ix_(index, index)], theta))
    return {"wald_statistic": statistic, "df": len(index), "p_value": float(stats.chi2.sf(statistic, len(index)))}


# ---------------------------------------------------------------- VAR(1) reference (D2)


@dataclass(frozen=True)
class VAR1:
    """y_t = c + A y_{t-1} + e_t, e_t ~ N(0, sigma), on standardized features."""

    intercept: np.ndarray
    transition: np.ndarray
    sigma: np.ndarray
    n_pairs: int

    @property
    def n_parameters(self) -> int:
        d = len(self.intercept)
        return d + d * d + d * (d + 1) // 2


def fit_var1(X: np.ndarray, fit_rows: np.ndarray) -> VAR1:
    """Least squares on consecutive pairs inside the fit rows.

    Pairs that touch a missing date are excluded, so no two dates separated by a
    missing date are treated as one daily step. The innovation covariance is the
    conditional MLE (residual cross-products divided by the number of pairs).
    """
    observed = ~np.isnan(X).any(axis=1)
    usable = fit_rows & observed
    t = np.arange(1, len(X))
    pairs = t[usable[t] & usable[t - 1]]
    if pairs.size <= X.shape[1] + 1:
        raise ValueError("Too few complete pairs to fit the VAR(1).")
    Z = np.column_stack([np.ones(pairs.size), X[pairs - 1]])
    Y = X[pairs]
    coef, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    resid = Y - Z @ coef
    return VAR1(coef[0], coef[1:].T, resid.T @ resid / pairs.size, int(pairs.size))


def var1_stationary(model: VAR1):
    """Unconditional mean and covariance, or None if the VAR is not stable."""
    if np.max(np.abs(np.linalg.eigvals(model.transition))) >= 1:
        return None
    d = len(model.intercept)
    mean = np.linalg.solve(np.eye(d) - model.transition, model.intercept)
    return mean, solve_discrete_lyapunov(model.transition, model.sigma)


def var1_k_step(model: VAR1, y_last: np.ndarray, k: int):
    """Mean and covariance of y_{t+k} given y_t (k = 2 after one missing date)."""
    A, c, S = model.transition, model.intercept, model.sigma
    mean = y_last.copy()
    cov = np.zeros_like(S)
    for _ in range(k):
        mean = c + A @ mean
        cov = A @ cov @ A.T + S
    return mean, cov


def var1_predictive_loglik(X: np.ndarray, model: VAR1) -> np.ndarray:
    """log p(y_t | y_1..y_{t-1}) per row; NaN on missing rows.

    The first observed date uses the stationary distribution; a date after k-1
    missing dates uses the k-step predictive distribution (two-step after one).
    """
    observed = ~np.isnan(X).any(axis=1)
    out = np.full(len(X), np.nan)
    stationary = var1_stationary(model)
    last = None
    for t in np.flatnonzero(observed):
        if last is None:
            if stationary is None:
                last = t
                continue
            mean, cov = stationary
        else:
            mean, cov = var1_k_step(model, X[last], t - last)
        out[t] = stats.multivariate_normal(mean, cov).logpdf(X[t])
        last = t
    return out


# ---------------------------------------------------------------- dated quantities


def hmm_dated(frame: pd.DataFrame, X: np.ndarray, params: HMMParams) -> pd.DataFrame:
    """Per-date predictive log-likelihood, filtered/smoothed probabilities and Viterbi state."""
    observed = ~np.isnan(X).any(axis=1)
    log_alpha, log_c = forward(emission_log_density(X, params), params)
    filtered = np.exp(log_alpha)
    smoothed, _, _ = smoothed_posteriors(X, params)
    out = frame[["date", "split"]].copy().reset_index(drop=True)
    out["observed"] = observed
    out["loglik"] = np.where(observed, log_c, np.nan)
    for k in range(params.n_states):
        out[f"filtered_p{k}"] = filtered[:, k]
    for k in range(params.n_states):
        out[f"smoothed_p{k}"] = smoothed[:, k]
    out["filtered_state"] = filtered.argmax(axis=1)
    out["smoothed_state"] = smoothed.argmax(axis=1)
    out["viterbi_state"] = viterbi(X, params)
    return out


def fit_rows(frame: pd.DataFrame, parameter_set: str) -> np.ndarray:
    rows = frame["split"].isin(FIT_SPLITS[parameter_set]).to_numpy()
    if not rows[: rows.sum()].all():
        raise ValueError("Fit splits must form the leading block of the window.")
    return rows


def compute_dated(inputs: EvaluationInputs):
    """Dated tables for every model and parameter set, plus the fitted VAR(1)s."""
    dated, var_models = {}, {}
    for parameter_set, models in inputs.model_sets.items():
        for model, params in models.items():
            dated[(parameter_set, model)] = hmm_dated(inputs.frame, inputs.X, params)
        var = fit_var1(inputs.X, fit_rows(inputs.frame, parameter_set))
        var_models[parameter_set] = var
        table = inputs.frame[["date", "split"]].copy().reset_index(drop=True)
        table["observed"] = ~np.isnan(inputs.X).any(axis=1)
        table["loglik"] = var1_predictive_loglik(inputs.X, var)
        dated[(parameter_set, VAR_ID)] = table
    return dated, var_models


# ---------------------------------------------------------------- §5 predictive log-likelihood


def predictive_daily(inputs, dated) -> pd.DataFrame:
    rows = []
    for (parameter_set, model), table in dated.items():
        part = table[["date", "split", "observed", "loglik"]].copy()
        part.insert(0, "model", model)
        part.insert(1, "parameter_set", parameter_set)
        rows.append(part)
    out = pd.concat(rows, ignore_index=True)
    out.insert(2, "model_status", out["model"].map(inputs.statuses))
    out.insert(3, "inference", INFERENCE["predictive"])
    return out


def predictive_by_split(inputs, daily) -> pd.DataFrame:
    observed = daily[daily["observed"]]
    grouped = observed.groupby(["model", "parameter_set", "split"], sort=False)["loglik"]
    out = grouped.agg(n_dates="count", total="sum", mean_per_date="mean").reset_index()
    out["split"] = pd.Categorical(out["split"], SPLITS, ordered=True)
    out = out.sort_values(["parameter_set", "model", "split"]).reset_index(drop=True)
    out["split"] = out["split"].astype(str)
    out["in_fit_sample"] = [s in FIT_SPLITS[p] for s, p in zip(out["split"], out["parameter_set"])]
    out["target_split"] = out["split"].eq(inputs.target_split)
    out.insert(1, "model_status", out["model"].map(inputs.statuses))
    out.insert(3, "inference", INFERENCE["predictive"])
    return out


def predictive_monthly(inputs, daily) -> pd.DataFrame:
    target = daily[daily["observed"] & daily["split"].eq(inputs.target_split)].copy()
    target["month"] = target["date"].dt.strftime("%Y-%m")
    out = (target.groupby(["model", "parameter_set", "month"], sort=False)["loglik"]
           .agg(n_dates="count", total="sum", mean_per_date="mean").reset_index())
    out.insert(1, "model_status", out["model"].map(inputs.statuses))
    out.insert(3, "inference", INFERENCE["predictive"])
    out.insert(4, "period", inputs.target_split)
    return out.sort_values(["parameter_set", "model", "month"]).reset_index(drop=True)


def paired_differences(inputs, daily) -> pd.DataFrame:
    """d_t = l_t(focal) - l_t(comparator) on target-split dates, both under one parameter set."""
    target = daily[daily["observed"] & daily["split"].eq(inputs.target_split)]
    wide = target.pivot_table(index=["parameter_set", "date"], columns="model", values="loglik")
    rows = []
    for focal in inputs.focal:
        for parameter_set in inputs.model_sets:
            if focal.model not in inputs.model_sets[parameter_set]:
                continue
            panel = wide.loc[parameter_set]
            for comparator in focal.comparators:
                if comparator not in panel.columns:
                    continue
                result = paired_comparison(panel[focal.model].to_numpy(), panel[comparator].to_numpy())
                rows.append({
                    "model": focal.model, "model_status": focal.status,
                    "comparator": comparator, "comparator_status": inputs.statuses.get(comparator),
                    "parameter_set": parameter_set,
                    "parameter_role": focal.parameter_roles.get(parameter_set),
                    "primary_comparison": bool(focal.status == "pre-registered" and parameter_set == PRIMARY
                                               and comparator == "K1_full"),
                    "inference": INFERENCE["predictive"], "period": inputs.target_split,
                    "period_start": str(panel.index.min().date()), "period_end": str(panel.index.max().date()),
                    **result,
                    "se_method": f"Newey-West Bartlett lag {NW_LAG}; bootstrap: moving blocks of 21, 4000 reps, seed 6416",
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- S1 fit criteria


def fit_criteria(inputs, dated, var_models) -> pd.DataFrame:
    rows = []
    d = inputs.X.shape[1]
    for parameter_set, models in inputs.model_sets.items():
        rows_fit = fit_rows(inputs.frame, parameter_set)
        X_fit = inputs.X[rows_fit]
        n_obs = int((~np.isnan(X_fit).any(axis=1)).sum())
        entries = [(m, log_likelihood(X_fit, p), n_free_parameters(p.n_states, d, "full"))
                   for m, p in models.items()]
        var_ll = float(np.nansum(dated[(parameter_set, VAR_ID)]["loglik"].to_numpy()[rows_fit]))
        entries.append((VAR_ID, var_ll, var_models[parameter_set].n_parameters))
        for model, ll, k in entries:
            reference = inputs.fit_references.get((model, parameter_set))
            rows.append({
                "model": model, "model_status": inputs.statuses.get(model), "parameter_set": parameter_set,
                "parameter_role": inputs.parameter_roles.get(model, {}).get(parameter_set),
                "inference": INFERENCE["fit"], "fit_sample": " + ".join(FIT_SPLITS[parameter_set]),
                "n_observed_dates": n_obs, "n_parameters": k, "loglik": ll, "loglik_per_date": ll / n_obs,
                "aic": -2 * ll + 2 * k, "bic": -2 * ll + k * np.log(n_obs),
                "saved_loglik": reference,
                "matches_saved": None if reference is None else bool(abs(ll - reference) < 1e-6),
            })
    out = pd.DataFrame(rows)
    out["note"] = np.where(out["model"].eq(VAR_ID),
                           "VAR(1) by least squares on pairs; log-lik is the sum of one-step predictive "
                           "densities (stationary start, two-step after the missing date)",
                           "HMM log-likelihood of the fit sample from the forward recursion")
    return out


# ---------------------------------------------------------------- S2 regime behaviour in the target split


def state_name(focal, k) -> str:
    return focal.state_names[k] if k < len(focal.state_names) else f"state_{k}"


def regime_behaviour(inputs, dated):
    """Shares, switches, durations, feature means and the ATM-order check (target split)."""
    shares, switches, durations, means, checks = [], [], [], [], []
    features = inputs.frame[["date", *FEATURE_COLUMNS]]
    for focal in inputs.focal:
        profile = inputs.spec_profiles.get(focal.model, {})
        for parameter_set, models in inputs.model_sets.items():
            if focal.model not in models:
                continue
            params = models[focal.model]
            role = focal.parameter_roles.get(parameter_set)
            table = dated[(parameter_set, focal.model)]
            target = table[table["split"].eq(inputs.target_split) & table["observed"]].reset_index(drop=True)
            dates = target["date"]
            K = params.n_states
            model_durations = expected_durations(np.diag(params.transition))
            spec_durations = profile.get("expected_durations", [np.nan] * K)

            for method in ("filtered", "smoothed", "viterbi"):
                counts = target[f"{method}_state"].value_counts().reindex(range(K), fill_value=0)
                part = pd.DataFrame({"state": range(K), "state_name": [state_name(focal, k) for k in range(K)],
                                     "n_dates": counts.to_numpy(), "share": counts.to_numpy() / len(target)})
                shares.append(label(part, focal.model, focal.status, parameter_set, role, INFERENCE[method],
                                    inputs.target_split, dates))
                runs = episodes(target[f"{method}_state"].to_numpy(), dates)
                switches.append(label(pd.DataFrame([{"n_dates": len(target), "n_switches": len(runs) - 1,
                                                     "n_episodes": len(runs)}]),
                                      focal.model, focal.status, parameter_set, role, INFERENCE[method],
                                      inputs.target_split, dates))
                if method != "filtered":
                    continue
                rows = []
                for k in range(K):
                    mine = runs[runs["state"].eq(k)]
                    complete = mine[~mine["censored_start"] & ~mine["censored_end"]]
                    rows.append({"state": k, "state_name": state_name(focal, k), "n_episodes": len(mine),
                                 "mean_length": mine["length"].mean() if len(mine) else np.nan,
                                 "median_length": mine["length"].median() if len(mine) else np.nan,
                                 "max_length": mine["length"].max() if len(mine) else np.nan,
                                 "n_uncensored": len(complete),
                                 "mean_length_uncensored": complete["length"].mean() if len(complete) else np.nan,
                                 "expected_duration_model": model_durations[k],
                                 "expected_duration_spec": spec_durations[k]})
                durations.append(label(pd.DataFrame(rows), focal.model, focal.status, parameter_set, role,
                                       INFERENCE[method], inputs.target_split, dates))

            joined = target[["date", "filtered_state"]].merge(features, on="date", how="left")
            grouped = joined.groupby("filtered_state")[list(FEATURE_COLUMNS)]
            observed_means = grouped.mean().reindex(range(K))
            counts = joined["filtered_state"].value_counts().reindex(range(K), fill_value=0)
            model_means = feature_unit_means(params, inputs.scaler, inputs.log_atm)
            spec_means = profile.get("means")
            rows = []
            for k in range(K):
                row = {"state": k, "state_name": state_name(focal, k), "n_dates": int(counts[k])}
                for j, feature in enumerate(FEATURE_COLUMNS):
                    row[f"{feature}_target_mean"] = observed_means.at[k, feature]
                    row[f"{feature}_model_mean"] = model_means[k, j]
                    row[f"{feature}_spec_development_mean"] = (spec_means[k][j] if spec_means is not None
                                                               else np.nan)
                rows.append(row)
            means.append(label(pd.DataFrame(rows), focal.model, focal.status, parameter_set, role,
                               INFERENCE["filtered"], inputs.target_split, dates))

            atm = {k: observed_means.at[k, "atm_level"] for k in range(K) if counts[k] > 0}
            check = ordering_check(atm, focal.atm_order)
            checks.append(label(pd.DataFrame([{
                "check": "ATM level by filtered state (S2; A1.5 for K4)",
                "expected_order": describe_order(focal.atm_order, focal.state_names),
                "observed_means": json.dumps({state_name(focal, k): round(float(v), 6) for k, v in atm.items()}),
                "holds": check["holds"], "states_absent": json.dumps([state_name(focal, k) for k in check["states_absent"]]),
            }]), focal.model, focal.status, parameter_set, role, INFERENCE["filtered"], inputs.target_split, dates))
    return {
        "regime_shares_target": pd.concat(shares, ignore_index=True),
        "regime_switches_target": pd.concat(switches, ignore_index=True),
        "regime_durations_target": pd.concat(durations, ignore_index=True),
        "regime_feature_means_target": pd.concat(means, ignore_index=True),
        "atm_order_check_target": pd.concat(checks, ignore_index=True),
    }


# ---------------------------------------------------------------- S3 forward realized volatility


def forward_rv_panel(inputs) -> pd.DataFrame:
    """Window dates with forward RV, trailing RV, log ATM and the return of each date."""
    rv = forward_realized_vol(inputs.underlying).rename("rv_forward").reset_index()
    panel = inputs.frame[["date", "split", "atm_level"]].merge(rv, on="date", how="left")
    panel = panel.merge(inputs.underlying[["date", "realized_volatility_21d"]], on="date", how="left")
    panel["log_atm_level"] = np.log(panel["atm_level"])
    return panel


def forward_rv_analysis(inputs, dated):
    """S3: forward RV by filtered state (full window and target split) and the D4 regression."""
    panel = forward_rv_panel(inputs)
    by_state, ordering, coefficients, tests = [], [], [], []
    periods = {"full window": np.ones(len(panel), dtype=bool),
               inputs.target_split: panel["split"].eq(inputs.target_split).to_numpy()}
    for focal in inputs.focal:
        for parameter_set, models in inputs.model_sets.items():
            if focal.model not in models:
                continue
            K = models[focal.model].n_states
            role = focal.parameter_roles.get(parameter_set)
            table = dated[(parameter_set, focal.model)]
            if not table["date"].reset_index(drop=True).equals(panel["date"]):
                raise ValueError("Dated outputs and the realized-volatility panel are not aligned by date.")
            state = np.where(table["observed"], table["filtered_state"], -1)
            probs = table[[f"filtered_p{k}" for k in range(K)]].to_numpy()
            rv = np.where(state >= 0, panel["rv_forward"].to_numpy(), np.nan)
            for period, rows in periods.items():
                y, s = rv[rows], state[rows]
                dates = panel.loc[rows & np.isfinite(rv), "date"]
                present = [k for k in range(K) if np.isfinite(y[s == k]).any()]
                dummies = np.column_stack([(s == k).astype(float) for k in present])
                beta, cov, n, _ = hac_ols(y, dummies)
                stats_rows = []
                for j, k in enumerate(present):
                    values = y[(s == k) & np.isfinite(y)]
                    stats_rows.append({"state": k, "state_name": state_name(focal, k), "n_dates": values.size,
                                       "mean": beta[j], "median": float(np.median(values)),
                                       "newey_west_se": float(np.sqrt(cov[j, j]))})
                for k in set(range(K)) - set(present):
                    stats_rows.append({"state": k, "state_name": state_name(focal, k), "n_dates": 0,
                                       "mean": np.nan, "median": np.nan, "newey_west_se": np.nan})
                part = pd.DataFrame(stats_rows).sort_values("state")
                part["units"] = "annualized decimal volatility"
                by_state.append(label(part, focal.model, focal.status, parameter_set, role,
                                      INFERENCE["filtered"], period, dates))

                means = dict(zip(present, beta))
                check = ordering_check(means, focal.rv_order)
                high, low = focal.rv_order[-1][-1], focal.rv_order[0][0]
                if high in present and low in present:
                    contrast = np.zeros(len(present))
                    contrast[present.index(high)], contrast[present.index(low)] = 1.0, -1.0
                    estimate, se = float(contrast @ beta), float(np.sqrt(contrast @ cov @ contrast))
                else:
                    estimate = se = np.nan
                ordering.append(label(pd.DataFrame([{
                    "check": "forward 21-day RV by filtered state (S3; A1.5 for K4)",
                    "expected_order": describe_order(focal.rv_order, focal.state_names),
                    "observed_means": json.dumps({state_name(focal, k): round(float(v), 6) for k, v in means.items()}),
                    "holds": check["holds"],
                    "states_absent": json.dumps([state_name(focal, k) for k in check["states_absent"]]),
                    "contrast": f"{state_name(focal, high)} - {state_name(focal, low)}",
                    "contrast_estimate": estimate,
                    "contrast_newey_west_se": se,
                }]), focal.model, focal.status, parameter_set, role, INFERENCE["filtered"], period, dates))

                # D4: RV_fwd(t) on log ATM IV(t), trailing 21-day RV(t) and filtered probabilities.
                design = [np.ones(rows.sum()), panel.loc[rows, "log_atm_level"].to_numpy(),
                          panel.loc[rows, "realized_volatility_21d"].to_numpy()]
                names = ["intercept", "log_atm_level", "trailing_rv_21d"]
                for k in range(1, K):
                    design.append(probs[rows, k])
                    names.append(f"filtered_p{k} ({state_name(focal, k)})")
                X = np.column_stack(design)
                beta, cov, n, r2 = hac_ols(y, X)
                se = np.sqrt(np.diag(cov))
                coefficients.append(label(pd.DataFrame({
                    "term": names, "estimate": beta, "newey_west_se": se, "t_ratio": beta / se,
                    "reference_state": state_name(focal, 0), "n_dates": n,
                }), focal.model, focal.status, parameter_set, role, INFERENCE["filtered"], period, dates))
                tests.append(label(pd.DataFrame([{
                    "test": "filtered state probabilities jointly zero (D4)", "n_dates": n, "r_squared": r2,
                    **wald_test(beta, cov, range(3, len(names))),
                }]), focal.model, focal.status, parameter_set, role, INFERENCE["filtered"], period, dates))
    return {
        "forward_rv_by_state": pd.concat(by_state, ignore_index=True),
        "forward_rv_ordering": pd.concat(ordering, ignore_index=True),
        "forward_rv_regression": pd.concat(coefficients, ignore_index=True),
        "forward_rv_regression_tests": pd.concat(tests, ignore_index=True),
    }, panel


# ---------------------------------------------------------------- S4 retrospective interpretation


def retrospective(inputs, dated):
    """Profiles by state (Viterbi, smoothed; filtered alongside), transitions and episodes."""
    profiles, transitions, checks, episode_tables = [], [], [], []
    joined_base = inputs.frame[["date", *FEATURE_COLUMNS]].merge(
        inputs.underlying[["date", "log_return", "realized_volatility_21d"]], on="date", how="left")
    period = "full window (retrospective)"
    for focal in inputs.focal:
        for parameter_set, models in inputs.model_sets.items():
            if focal.model not in models:
                continue
            params = models[focal.model]
            K = params.n_states
            role = focal.parameter_roles.get(parameter_set)
            table = dated[(parameter_set, focal.model)]
            joined = table.merge(joined_base, on="date", how="left")
            observed = joined[joined["observed"]]
            for method in ("viterbi", "smoothed", "filtered"):
                grouped = observed.groupby(f"{method}_state")
                rows = []
                for k in range(K):
                    if k not in grouped.groups:
                        rows.append({"state": k, "state_name": state_name(focal, k), "n_dates": 0})
                        continue
                    g = grouped.get_group(k)
                    worst = g["log_return"].idxmin() if g["log_return"].notna().any() else None
                    row = {"state": k, "state_name": state_name(focal, k), "n_dates": len(g),
                           "share": len(g) / len(observed)}
                    row.update({f: g[f].mean() for f in FEATURE_COLUMNS})
                    row.update({"trailing_rv_21d_mean": g["realized_volatility_21d"].mean(),
                                "daily_log_return_mean": g["log_return"].mean(),
                                "daily_log_return_sd": g["log_return"].std(),
                                "worst_daily_log_return": g["log_return"].min(),
                                "worst_return_date": None if worst is None else str(g.at[worst, "date"].date())})
                    rows.append(row)
                profiles.append(label(pd.DataFrame(rows), focal.model, focal.status, parameter_set, role,
                                      INFERENCE[method], period, table["date"]))

            path = table["viterbi_state"].to_numpy()
            counts = pd.crosstab(pd.Categorical(path[:-1], range(K)), pd.Categorical(path[1:], range(K)),
                                 dropna=False).to_numpy()
            durations = expected_durations(np.diag(params.transition))
            rows = []
            for i in range(K):
                exits_model = 1 - params.transition[i, i]
                exits_path = counts[i].sum() - counts[i, i]
                for j in range(K):
                    rows.append({
                        "from_state": i, "from_name": state_name(focal, i),
                        "to_state": j, "to_name": state_name(focal, j),
                        "model_probability": params.transition[i, j],
                        "model_share_of_exits": np.nan if i == j or exits_model <= 0
                        else params.transition[i, j] / exits_model,
                        "viterbi_count": int(counts[i, j]),
                        "viterbi_share_of_exits": np.nan if i == j or exits_path == 0
                        else counts[i, j] / exits_path,
                        "expected_duration_days_from_state": durations[i],
                    })
            transitions.append(label(pd.DataFrame(rows), focal.model, focal.status, parameter_set, role,
                                     INFERENCE["parameters"] + " / Viterbi counts", period, table["date"]))

            if focal.stress_exit is not None:
                source, destination = focal.stress_exit
                exits_model = 1 - params.transition[source, source]
                model_share = params.transition[source, destination] / exits_model if exits_model > 0 else np.nan
                exits_path = counts[source].sum() - counts[source, source]
                path_share = counts[source, destination] / exits_path if exits_path else np.nan
                checks.append(label(pd.DataFrame([{
                    "check": f"exits from {state_name(focal, source)} go mostly to "
                             f"{state_name(focal, destination)} (A1.6)",
                    "model_share_of_exits": model_share, "holds_model": bool(model_share > 0.5),
                    "viterbi_exits": int(exits_path), "viterbi_share_of_exits": path_share,
                    "holds_viterbi": None if exits_path == 0 else bool(path_share > 0.5),
                }]), focal.model, focal.status, parameter_set, role,
                    INFERENCE["parameters"] + " / Viterbi counts", period, table["date"]))

            runs = episodes(path, table["date"])
            runs.insert(2, "state_name", [state_name(focal, k) for k in runs["state"]])
            ends = runs["length"].cumsum().to_numpy()
            missing = np.r_[0, np.cumsum(~table["observed"].to_numpy())]
            runs["n_missing_dates"] = missing[ends] - missing[ends - runs["length"].to_numpy()]
            episode_tables.append(label(runs, focal.model, focal.status, parameter_set, role,
                                        INFERENCE["viterbi"], period, table["date"]))
    out = {
        "retrospective_profile": pd.concat(profiles, ignore_index=True),
        "transition_matrix": pd.concat(transitions, ignore_index=True),
        "episodes_retrospective": pd.concat(episode_tables, ignore_index=True),
    }
    if checks:
        out["transition_checks"] = pd.concat(checks, ignore_index=True)
    return out


# ---------------------------------------------------------------- orchestration


def dated_regimes(inputs, dated) -> pd.DataFrame:
    """Long table of the focal models' dated regime quantities (for figures and later comparison)."""
    parts = []
    for focal in inputs.focal:
        for parameter_set in inputs.model_sets:
            if (parameter_set, focal.model) not in dated:
                continue
            table = dated[(parameter_set, focal.model)].copy()
            table.insert(0, "model", focal.model)
            table.insert(1, "model_status", focal.status)
            table.insert(2, "parameter_set", parameter_set)
            parts.append(table)
    return pd.concat(parts, ignore_index=True)


def evaluate(inputs: EvaluationInputs) -> dict:
    """Run §5 and S1-S4 on prepared inputs. Returns {table name: DataFrame} and extras."""
    end = window_end(inputs.frame, inputs.target_split)
    if inputs.frame["date"].max() != end or inputs.underlying["date"].max() > end:
        raise ValueError("Inputs extend past the target split; truncate them first.")
    if len(inputs.X) != len(inputs.frame):
        raise ValueError("Feature matrix and frame differ in length.")

    dated, var_models = compute_dated(inputs)
    daily = predictive_daily(inputs, dated)
    tables = {
        "predictive_loglik_daily": daily,
        "predictive_loglik_by_split": predictive_by_split(inputs, daily),
        "predictive_loglik_monthly": predictive_monthly(inputs, daily),
        "paired_differences": paired_differences(inputs, daily),
        "fit_criteria": fit_criteria(inputs, dated, var_models),
    }
    tables.update(regime_behaviour(inputs, dated))
    rv_tables, panel = forward_rv_analysis(inputs, dated)
    tables.update(rv_tables)
    tables.update(retrospective(inputs, dated))
    var_table = pd.DataFrame([{
        "parameter_set": p, "fit_sample": " + ".join(FIT_SPLITS[p]), "n_pairs": v.n_pairs,
        "n_parameters": v.n_parameters, "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(v.transition)))),
        "intercept": json.dumps(np.round(v.intercept, 8).tolist()),
        "transition": json.dumps(np.round(v.transition, 8).tolist()),
        "sigma": json.dumps(np.round(v.sigma, 8).tolist()),
    } for p, v in var_models.items()])
    tables["var1_parameters"] = var_table
    return {"tables": tables, "dated": dated, "dated_regimes": dated_regimes(inputs, dated),
            "rv_panel": panel, "var_models": var_models, "window_end": end}


# ---------------------------------------------------------------- loading the saved inputs (real data)


def spec_parameters(spec: dict) -> HMMParams:
    stored = spec["model"]["parameters_standardized"]
    return HMMParams(*(np.asarray(stored[name], dtype=float) for name in PARAMETER_NAMES))


def same_parameters(a: HMMParams, b: HMMParams, atol: float = 0.0) -> bool:
    return all(np.allclose(getattr(a, n), getattr(b, n), rtol=0, atol=atol) for n in PARAMETER_NAMES)


def spec_profile(spec: dict) -> dict:
    means = [[row[f] for f in FEATURE_COLUMNS] for row in spec["model"]["state_means_feature_units"]]
    return {"means": means, "expected_durations": spec["model"]["expected_duration_days"],
            "state_names": spec["model"]["state_names"]}


def focal_models(k3_spec: dict, k4_spec: dict) -> tuple:
    k3_names = tuple(k3_spec["model"]["state_names"])
    k4_names = tuple(k4_spec["model"]["state_names"])
    k3 = FocalModel(
        model=k3_spec["candidate_id"], status="pre-registered",
        parameter_roles={PRIMARY: "primary (D1 = b): refit on development + validation",
                         SENSITIVITY: "sensitivity (D1 = a): development parameters"},
        comparators=(*COMPARISON_MODELS, VAR_ID), state_names=k3_names,
        atm_order=tuple((k,) for k in range(len(k3_names))),
        rv_order=tuple((k,) for k in range(len(k3_names))),
    )
    k4 = FocalModel(
        model=k4_spec["candidate_id"], status="exploratory",
        parameter_roles={SENSITIVITY: "exploratory: development parameters (draft spec v2)",
                         PRIMARY: "exploratory, further view: refit preview (structure reorganized)"},
        comparators=("K1_full", "K2_full", k3_spec["candidate_id"], "K5_full", VAR_ID), state_names=k4_names,
        atm_order=tuple((k,) for k in range(len(k4_names))),
        rv_order=((k4_names.index("calm"), k4_names.index("uneasy")), (k4_names.index("recovery"),),
                  (k4_names.index("stress"),)),
        stress_exit=(k4_names.index("stress"), k4_names.index("recovery")),
    )
    return k3, k4


def relative(path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def load_inputs(target_split: str, sources: Sources = Sources()):
    """Read, verify and truncate every input. Returns (inputs, provenance, checks)."""
    checks, provenance = [], {"files": {}, "runs": {}}

    def record(path):
        provenance["files"][relative(path)] = sha256_file(path)

    def check(name, passed, detail=""):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        if not passed:
            raise ValueError(f"Input check failed: {name}. {detail}")

    k3_spec = json.loads(Path(sources.k3_spec).read_text())
    k4_spec = json.loads(Path(sources.k4_spec).read_text())
    for path in (sources.k3_spec, sources.k4_spec, sources.features, sources.underlying):
        record(path)
    check("K3 spec is frozen", k3_spec["status"] == "frozen")
    check("K4 spec is the draft v2", k4_spec["status"] == "draft_for_team_review", "evaluated as exploratory")
    features_hash = provenance["files"][relative(sources.features)]
    for name, spec in (("K3", k3_spec), ("K4", k4_spec)):
        check(f"features match the {name} spec", features_hash == spec["input"]["features_sha256"])
    transform = k3_spec["transform"]
    check("K3 and K4 specs share the transform", transform == k4_spec["transform"])

    full = load_features(Path(sources.features))
    end = window_end(full, target_split)
    frame, X, underlying = window_inputs(full, pd.read_parquet(Path(sources.underlying)), target_split, transform)
    check("window ends on the target split's last date", frame["date"].max() == end
          and underlying["date"].max() <= end, f"target {target_split}, window 2015-09-01..{end.date()}")
    check("window holds no later split", frame["split"].isin(allowed_splits(target_split)).all())

    # Parameter sets and their provenance.
    model_sets = {p: {} for p in PARAMETER_SETS}
    for run_dir, wanted in ((sources.k3_run, ("K1_full", "K2_full", k3_spec["candidate_id"], "K5_full")),
                            (sources.k4_run, (k4_spec["candidate_id"],))):
        run = json.loads((Path(run_dir) / "run.json").read_text())
        record(Path(run_dir) / "run.json")
        provenance["runs"][relative(run_dir)] = run["run_id"]
        check(f"{relative(run_dir)} uses the spec transform",
              run["transform"]["standardization"] == transform["standardization"]
              and run["transform"]["log_atm_level"] == transform["log_atm_level"])
        check(f"{relative(run_dir)} used the same feature table", run["input"]["features_sha256"] == features_hash)
        for parameter_set in PARAMETER_SETS:
            path = Path(run_dir) / f"models_{parameter_set}.npz"
            record(path)
            saved = load_models(path)
            for model in wanted:
                model_sets[parameter_set][model] = saved[model]
    k3, k4 = k3_spec["candidate_id"], k4_spec["candidate_id"]
    check("K3 no_refit equals the frozen spec parameters",
          same_parameters(model_sets[SENSITIVITY][k3], spec_parameters(k3_spec)))
    check("K4 no_refit equals the draft spec v2 parameters",
          same_parameters(model_sets[SENSITIVITY][k4], spec_parameters(k4_spec)))
    dev_run = Path(sources.development_run)
    record(dev_run / "models.npz")
    record(dev_run / "run.json")
    provenance["runs"][relative(dev_run)] = json.loads((dev_run / "run.json").read_text())["run_id"]
    dev_models = load_models(dev_run / "models.npz")
    provenance["runs"]["results/splines/full_study_v1 (feature handoff)"] = k3_spec["input"]["spline_study_run_id"]
    for folder, names in ((sources.stability, ("run.json", "states.csv")), (sources.k_checks, ("run.json",))):
        for name in names:
            record(Path(folder) / name)
        provenance["runs"][relative(folder)] = "run.json sha256 " + provenance["files"][relative(Path(folder) / "run.json")]
    for model in COMPARISON_MODELS:
        check(f"{model} no_refit equals the {relative(dev_run)} development fit",
              same_parameters(model_sets[SENSITIVITY][model], dev_models[model]))
    k4_saved = {p: load_models(Path(sources.k4_run) / f"models_{p}.npz") for p in PARAMETER_SETS}
    for parameter_set in PARAMETER_SETS:
        check(f"K1 in {relative(sources.k4_run)} ({parameter_set}) equals K1 in {relative(sources.k3_run)}",
              same_parameters(k4_saved[parameter_set]["K1_full"], model_sets[parameter_set]["K1_full"], 1e-8))

    references = {(k3, SENSITIVITY): k3_spec["training"]["train_loglik"],
                  (k4, SENSITIVITY): k4_spec["training"]["train_loglik"]}
    dev_candidates = pd.read_csv(dev_run / "candidates.csv").set_index("candidate_id")
    for model in COMPARISON_MODELS:
        references[(model, SENSITIVITY)] = float(dev_candidates.at[model, "train_loglik"])
    for run_dir, models in ((sources.k3_run, ("K1_full", "K2_full", k3, "K5_full")), (sources.k4_run, (k4,))):
        candidates = pd.read_csv(Path(run_dir) / "candidates.csv").set_index("candidate_id")
        for model in models:
            references[(model, PRIMARY)] = float(candidates.at[model, "refit_loglik"])

    focal = focal_models(k3_spec, k4_spec)
    statuses = {"K1_full": "comparison: required baseline", "K2_full": "comparison: sensitivity (D3)",
                "K5_full": "comparison: sensitivity (D3)", VAR_ID: "reference: persistence (D2)",
                k3: "pre-registered", k4: "exploratory"}
    roles = {m: focal[0].parameter_roles for m in (*COMPARISON_MODELS, k3, VAR_ID)}
    roles[k4] = focal[1].parameter_roles
    inputs = EvaluationInputs(
        frame=frame, X=X, underlying=underlying, model_sets=model_sets, focal=focal,
        target_split=target_split, scaler=transform["standardization"],
        log_atm=bool(transform["log_atm_level"]), statuses=statuses, parameter_roles=roles,
        spec_profiles={k3: spec_profile(k3_spec), k4: spec_profile(k4_spec)}, fit_references=references,
    )
    provenance["specs"] = {
        k3: {"path": relative(sources.k3_spec), "sha256": provenance["files"][relative(sources.k3_spec)],
             "status": k3_spec["status"]},
        k4: {"path": relative(sources.k4_spec), "sha256": provenance["files"][relative(sources.k4_spec)],
             "status": k4_spec["status"]},
    }
    provenance["window"] = {"target_split": target_split, "first_date": str(frame["date"].min().date()),
                            "last_date": str(end.date()), "n_rows": len(frame),
                            "n_observed": int((~np.isnan(X).any(axis=1)).sum()),
                            "splits_loaded": allowed_splits(target_split)}
    return inputs, provenance, checks


def read_saved(path: Path, target_split: str, columns=None) -> pd.DataFrame:
    """Saved dated outputs, with rows of later splits filtered out while reading."""
    frame = pd.read_parquet(path, columns=columns, filters=[("split", "in", allowed_splits(target_split))])
    if not frame["split"].isin(allowed_splits(target_split)).all():
        raise ValueError(f"Row filter failed for {path}.")
    return frame


def saved_runs(inputs: EvaluationInputs, sources: Sources = Sources()) -> list:
    """(run folder, model ids) whose saved dated outputs are checked: refit_v1 and refit_v2_preview."""
    k4 = inputs.focal[1].model
    return [(Path(sources.k3_run), [m for m in inputs.model_sets[PRIMARY] if m != k4]),
            (Path(sources.k4_run), [k4])]


def verify_saved_outputs(inputs: EvaluationInputs, dated: dict, runs: list) -> list:
    """Compare recomputed dated quantities with the saved ones on the window.

    Predictive log-likelihoods and filtered probabilities depend only on past
    data, so they must agree on every window date. Smoothed and Viterbi values
    depend on later observations; they are compared only when the window
    reaches the end of the saved sequence, and are not even loaded otherwise.
    """
    results = []
    full_window = inputs.target_split == SPLITS[-1]
    for run_dir, models in runs:
        predictive = read_saved(Path(run_dir) / "predictive_loglik.parquet", inputs.target_split,
                                ["parameter_set", "date", "split", "observed", *models])
        names = ["candidate_id", "parameter_set", "date", "split", "observed", "filtered_state",
                 *[f"filtered_p{k}" for k in range(5)]]
        if full_window:
            names += ["smoothed_state", "viterbi_state", *[f"smoothed_p{k}" for k in range(5)]]
        available = set(pq.read_schema(Path(run_dir) / "regimes.parquet").names)
        regimes = read_saved(Path(run_dir) / "regimes.parquet", inputs.target_split,
                             [n for n in names if n in available])
        for parameter_set in PARAMETER_SETS:
            saved_ll = predictive[predictive["parameter_set"].eq(parameter_set)].sort_values("date")
            for model in models:
                mine = dated[(parameter_set, model)]
                saved_dates = saved_ll["date"].reset_index(drop=True)
                aligned = saved_dates.equals(mine["date"].reset_index(drop=True))
                obs = mine["observed"].to_numpy()
                ll_diff = (float(np.max(np.abs(saved_ll[model].to_numpy()[obs] - mine["loglik"].to_numpy()[obs])))
                           if aligned else np.inf)
                reg = regimes[regimes["candidate_id"].eq(model) & regimes["parameter_set"].eq(parameter_set)]
                reg = reg.sort_values("date").reset_index(drop=True)
                K = inputs.model_sets[parameter_set][model].n_states
                cols = [f"filtered_p{k}" for k in range(K)]
                filt_diff = (float(np.max(np.abs(reg[cols].to_numpy() - mine[cols].to_numpy())))
                             if reg["date"].equals(mine["date"]) else np.inf)
                state_agree = (float((reg["filtered_state"].to_numpy() == mine["filtered_state"].to_numpy()).mean())
                               if reg["date"].equals(mine["date"]) else 0.0)
                row = {"run": relative(run_dir), "model": model, "parameter_set": parameter_set,
                       "dates_aligned": bool(aligned), "max_abs_loglik_difference": ll_diff,
                       "max_abs_filtered_probability_difference": filt_diff,
                       "filtered_state_agreement": state_agree}
                if full_window and len(reg):
                    scols = [f"smoothed_p{k}" for k in range(K)]
                    row["max_abs_smoothed_probability_difference"] = float(
                        np.max(np.abs(reg[scols].to_numpy() - mine[scols].to_numpy())))
                    row["viterbi_agreement"] = float((reg["viterbi_state"].to_numpy()
                                                      == mine["viterbi_state"].to_numpy()).mean())
                else:
                    row["retrospective_comparison"] = ("skipped: window ends before the saved sequence does, "
                                                       "so saved smoothed/Viterbi values use later data")
                row["passed"] = bool(ll_diff <= SAVED_OUTPUT_ATOL and filt_diff <= SAVED_OUTPUT_ATOL
                                     and state_agree == 1.0
                                     and row.get("max_abs_smoothed_probability_difference", 0) <= 1e-6)
                results.append(row)
    return results


def k4_stability_table(stability_dir: Path):
    """A1.7 recurrence per state and window, recomputed from stability_v1/states.csv."""
    states = pd.read_csv(Path(stability_dir) / "states.csv")
    best = states[states["fit"].eq("best")].copy()
    counted_years = (2020, 2021, 2022, 2024)
    best["recurs"] = best["recall_vs_spec"].ge(0.6) & best["precision_vs_spec"].ge(0.6)
    best["counted_window"] = best["end_year"].isin(counted_years)
    detail = best[["state_name", "end_year", "counted_window", "recall_vs_spec", "precision_vs_spec", "recurs",
                   "atm_level", "term_structure", "expected_duration_days"]].reset_index(drop=True)
    counted = best[best["counted_window"]]
    summary = counted.groupby("state_name", sort=False).agg(
        counted_windows=("recurs", "size"), recurring_windows=("recurs", "sum")).reset_index()
    summary["needs"] = 3
    summary["passes"] = summary["recurring_windows"].ge(3)
    stress = counted[counted["state_name"].eq("stress")]
    verdict = {
        "rule": "A1.7: each state recurs (recall and precision >= 0.6) in >= 3 of the windows ending "
                "2020, 2021, 2022, 2024, and stress has a negative mean term slope in all of them",
        "recurrence_passes": bool(summary["passes"].all()),
        "stress_slope_negative_all_counted": bool(stress["term_structure"].lt(0).all()),
    }
    verdict["k4_defensible"] = verdict["recurrence_passes"] and verdict["stress_slope_negative_all_counted"]
    detail.insert(0, "model", "K4_full")
    detail.insert(1, "model_status", "exploratory")
    summary.insert(0, "model", "K4_full")
    return detail, summary, verdict
