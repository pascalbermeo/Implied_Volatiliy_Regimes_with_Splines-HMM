"""Evaluate the frozen MS-VAR (docs/evaluation_protocol_msvar.md §6).

Models, all from results/msvar/refit_v1/ (frozen spec results/msvar/frozen_spec.json):
- K3_msih, the frozen MSIH-VAR(1) (regimes calm, turbulent, crisis);
- K1_msih, the plain VAR(1), which is the key comparison.

Each comes in three parameter sets:
- `no_refit` (primary): development parameters;
- `update` (sensitivity 1): EM warm-started on development + validation;
- `full_refit` (sensitivity 2): broad refit on development + validation.

Analyses on a window from 2015-09-01 to the last date of the target split:
- §6 primary: one-step predictive log-likelihood per split, per month and per
  date. Paired daily differences K3 - VAR(1) use Newey-West (lag 21) SEs, the
  moving-block bootstrap and the pre-specified reading.
- Regime behaviour in the target split (filtered, real time):
  - shares, switches and episodes against expected durations;
  - feature means by state against the development profiles;
  - mean absolute daily change of log ATM by state (descriptive).
- Forward 21-day realized volatility by filtered state, with HAC SEs (prospective).
- Retrospective profiles, transitions and Viterbi episodes (smoothed/Viterbi,
  labelled retrospective).

Comparisons with the Gaussian HMMs belong to evaluation/comparison/ after both
branches are merged; this module only evaluates the MS-VAR family.

Integrity: features and underlying history are read with a date filter at the
window end, so validation dry runs never load a 2025 row. Parameters are read,
never refitted.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.common.metrics import NW_LAG, paired_comparison
from evaluation.common.realized_vol import forward_realized_vol
from hmm.fit_hmm import FEATURE_COLUMNS, FEATURES_PATH, apply_scaler, expected_durations, raw_matrix, sha256_file
from msvar.model import (
    emission_rows,
    filtered_probabilities,
    load_models,
    long_run_means,
    posteriors,
    stepwise_log_likelihood,
    viterbi,
)

ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = ROOT / "results/msvar/frozen_spec.json"
REFIT_DIR = ROOT / "results/msvar/refit_v1"
PROTOCOL_PATH = ROOT / "docs/evaluation_protocol_msvar.md"
UNDERLYING_PATH = ROOT / "data/processed/underlying_daily.parquet"
TARGET_SPLITS = ("validation", "evaluation")
SPLIT_END = {"validation": pd.Timestamp("2024-12-31"), "evaluation": None}
PARAMETER_SETS = ("no_refit", "update", "full_refit")
PRIMARY = "no_refit"
FOCAL, REFERENCE = "K3_msih", "K1_msih"
MODEL_LABELS = {FOCAL: "MS-VAR K3", REFERENCE: "VAR(1)"}


@dataclass
class Inputs:
    target_split: str
    frame: pd.DataFrame  # features up to the window end, with split labels
    X: np.ndarray  # standardized features (frozen transform)
    underlying: pd.DataFrame
    spec: dict
    models: dict  # parameter_set -> {candidate_id: MSVARParams}
    spec_sha256: str
    refit_run: dict


# ------------------------------------------------------------- inputs


def window_end(target_split: str) -> pd.Timestamp | None:
    if target_split not in TARGET_SPLITS:
        raise ValueError(f"target split must be one of {TARGET_SPLITS}")
    return SPLIT_END[target_split]


def read_until(path: Path, end) -> pd.DataFrame:
    """Read a dated parquet table, filtering rows at `end` inside the reader."""
    filters = [("date", "<=", end)] if end is not None else None
    table = pd.read_parquet(path, filters=filters)
    return table.sort_values("date").reset_index(drop=True)


def protocol_spec_hash() -> str | None:
    """The frozen-spec SHA-256 recorded in the protocol's status line."""
    for token in PROTOCOL_PATH.read_text().split("`"):
        if len(token) == 64 and all(c in "0123456789abcdef" for c in token):
            return token
    return None


def load_inputs(target_split: str, spec_path: Path = SPEC_PATH, refit_dir: Path = REFIT_DIR) -> Inputs:
    end = window_end(target_split)
    spec = json.loads(Path(spec_path).read_text())
    if spec["status"] != "frozen":
        raise ValueError("The evaluation requires the frozen specification.")
    spec_sha = sha256_file(spec_path)
    if Path(spec_path) == SPEC_PATH and protocol_spec_hash() != spec_sha:
        raise ValueError("Frozen spec hash differs from the one recorded in the protocol.")
    refit_run = json.loads((Path(refit_dir) / "run.json").read_text())
    if refit_run["spec"]["sha256"] != spec_sha or refit_run["spec"]["status_at_run"] != "frozen":
        raise ValueError("refit_v1 was not produced from this frozen specification.")
    if sha256_file(FEATURES_PATH) != spec["input"]["features_sha256"]:
        raise ValueError("Feature table differs from the one recorded in the frozen spec.")

    frame = read_until(FEATURES_PATH, end)
    if target_split == "validation" and frame["split"].eq("evaluation").any():
        raise RuntimeError("Evaluation rows leaked into a validation dry run.")
    if frame["date"].duplicated().any():
        raise ValueError("Feature table must have one row per date.")
    transform = spec["transform"]
    X = apply_scaler(raw_matrix(frame, bool(transform["log_atm_level"])), transform["standardization"])
    underlying = read_until(UNDERLYING_PATH, end)[["date", "log_return", "realized_volatility_21d"]]
    models = {label: load_models(Path(refit_dir) / f"models_{label}.npz") for label in PARAMETER_SETS}
    frozen = np.asarray(spec["model"]["parameters_standardized"]["intercepts"])
    if not np.allclose(models[PRIMARY][FOCAL].intercepts, frozen):
        raise ValueError("refit_v1 no_refit parameters differ from the frozen spec.")
    return Inputs(target_split, frame, X, underlying, spec, models, spec_sha, refit_run)


# ---------------------------------------------------------- statistics


def hac_ols(y, X, lag: int = NW_LAG):
    """OLS with a Newey-West (Bartlett) covariance; missing rows keep their place in time."""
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
    scores = Xv * ((yv - Xv @ beta) * valid)[:, None]
    meat = scores.T @ scores
    for k in range(1, min(lag, len(y) - 1) + 1):
        gamma = scores[k:].T @ scores[:-k]
        meat += (1 - k / (lag + 1)) * (gamma + gamma.T)
    bread = np.linalg.pinv(xtx)
    return beta, bread @ meat @ bread, int(valid.sum())


def episodes(states: np.ndarray, dates: pd.Series) -> pd.DataFrame:
    """Consecutive runs of the same state."""
    s = pd.Series(states)
    run = s.ne(s.shift()).cumsum()
    table = pd.DataFrame({"state": s, "date": dates.to_numpy(), "run": run})
    return table.groupby("run").agg(state=("state", "first"), start=("date", "first"),
                                    end=("date", "last"), days=("state", "size")).reset_index(drop=True)


# ------------------------------------------------------------- dated


def dated_outputs(inputs: Inputs) -> pd.DataFrame:
    """Per date, model and parameter set: predictive log-likelihood and regime inference."""
    tables = []
    valid = emission_rows(inputs.X)
    for label, models in inputs.models.items():
        for cid, params in models.items():
            out = inputs.frame[["date", "split"]].copy()
            out.insert(0, "parameter_set", label)
            out.insert(0, "candidate_id", cid)
            out["emission"] = valid
            out["predictive_loglik"] = stepwise_log_likelihood(inputs.X, params)
            if params.n_states > 1:
                filtered = filtered_probabilities(inputs.X, params)
                smoothed, _, _ = posteriors(inputs.X, params)
                for k in range(params.n_states):
                    out[f"filtered_p{k}"] = filtered[:, k]
                    out[f"smoothed_p{k}"] = smoothed[:, k]
                out["filtered_state"] = filtered.argmax(axis=1)
                out["viterbi_state"] = viterbi(inputs.X, params)
            tables.append(out)
    return pd.concat(tables, ignore_index=True)


def target_rows(dated: pd.DataFrame, target_split: str) -> pd.DataFrame:
    return dated[dated["split"].eq(target_split) & dated["emission"]]


# ------------------------------------------------- §6 primary metric


def predictive_by_split(dated: pd.DataFrame) -> pd.DataFrame:
    scored = dated[dated["emission"]]
    g = scored.groupby(["candidate_id", "parameter_set", "split"])["predictive_loglik"]
    out = pd.concat([g.sum().rename("total"), g.mean().rename("per_date"), g.size().rename("n_dates")], axis=1)
    return out.reset_index()


def predictive_monthly(dated: pd.DataFrame, target_split: str) -> pd.DataFrame:
    rows = target_rows(dated, target_split).assign(month=lambda d: d["date"].dt.to_period("M").astype(str))
    return rows.groupby(["candidate_id", "parameter_set", "month"])["predictive_loglik"].agg(
        ["mean", "sum", "size"]).reset_index().rename(columns={"size": "n_dates"})


def paired_differences(dated: pd.DataFrame, target_split: str) -> pd.DataFrame:
    """K3 minus VAR(1) for each parameter set, and each sensitivity set minus the primary for K3."""
    rows = target_rows(dated, target_split)
    wide = rows.pivot_table(index="date", columns=["candidate_id", "parameter_set"], values="predictive_loglik")
    results = []
    for label in PARAMETER_SETS:
        r = paired_comparison(wide[(FOCAL, label)], wide[(REFERENCE, label)])
        results.append({"comparison": f"{FOCAL} - {REFERENCE}", "parameter_set": label,
                        "role": "primary" if label == PRIMARY else "sensitivity", **r})
    for label in PARAMETER_SETS[1:]:
        r = paired_comparison(wide[(FOCAL, label)], wide[(FOCAL, PRIMARY)])
        results.append({"comparison": f"{FOCAL} {label} - {FOCAL} {PRIMARY}", "parameter_set": label,
                        "role": "refit effect", **r})
    return pd.DataFrame(results)


# -------------------------------------------- regime behaviour (real time)


def regime_behaviour(inputs: Inputs, dated: pd.DataFrame):
    """Filtered-state shares, episodes, feature means and daily moves in the target split."""
    names = inputs.spec["model"]["state_names"]
    dev_profiles = {r["state"]: r for r in inputs.spec["model"]["regimes"]}
    features = inputs.frame[["date", *FEATURE_COLUMNS]].copy()
    features["abs_change_log_atm"] = np.log(features["atm_level"]).diff().abs()
    shares, durations, means = [], [], []
    rows = dated[dated["candidate_id"].eq(FOCAL) & dated["split"].eq(inputs.target_split)]
    for label, part in rows.groupby("parameter_set", sort=False):
        params = inputs.models[label][FOCAL]
        expected = expected_durations(np.diag(params.transition))
        states = part["filtered_state"].to_numpy()
        runs = episodes(states, part["date"])
        joined = part[["date", "filtered_state"]].merge(features, on="date", how="left")
        for k, name in enumerate(names):
            in_k = states == k
            shares.append({"parameter_set": label, "state": k, "state_name": name, "inference": "filtered",
                           "share": float(in_k.mean()), "n_dates": int(in_k.sum()),
                           "share_development": dev_profiles[k]["share_development"]})
            lengths = runs.loc[runs["state"].eq(k), "days"]
            durations.append({"parameter_set": label, "state": k, "state_name": name,
                              "episodes": int(len(lengths)),
                              "mean_episode_days": float(lengths.mean()) if len(lengths) else np.nan,
                              "max_episode_days": int(lengths.max()) if len(lengths) else 0,
                              "expected_duration_days": float(expected[k])})
            sub = joined[joined["filtered_state"].eq(k)]
            row = {"parameter_set": label, "state": k, "state_name": name, "n_dates": int(len(sub)),
                   "mean_abs_daily_change_log_atm": float(sub["abs_change_log_atm"].mean()) if len(sub) else np.nan}
            for c in FEATURE_COLUMNS:
                row[f"mean_{c}"] = float(sub[c].mean()) if len(sub) else np.nan
                row[f"development_mean_{c}"] = dev_profiles[k]["mean_features_development"][c]
            means.append(row)
        durations.append({"parameter_set": label, "state": -1, "state_name": "all",
                          "episodes": int(len(runs)), "switches": int(len(runs) - 1)})
    return pd.DataFrame(shares), pd.DataFrame(durations), pd.DataFrame(means)


# ---------------------------------------- forward realized volatility


def forward_rv_by_state(inputs: Inputs, dated: pd.DataFrame) -> pd.DataFrame:
    """Mean forward 21-day RV by filtered state (state known at t, RV after t), HAC SEs."""
    rv = forward_realized_vol(inputs.underlying).rename("forward_rv").reset_index()
    names = inputs.spec["model"]["state_names"]
    out = []
    rows = dated[dated["candidate_id"].eq(FOCAL)].merge(rv, on="date", how="left")
    for label, part in rows.groupby("parameter_set", sort=False):
        for period, sub in (("window", part), (inputs.target_split, part[part["split"].eq(inputs.target_split)])):
            sub = sub.sort_values("date")
            dummies = np.column_stack([(sub["filtered_state"] == k).to_numpy(float) for k in range(len(names))])
            present = dummies.sum(axis=0) > 0
            if not np.isfinite(sub["forward_rv"]).any():
                continue
            beta, cov, n = hac_ols(sub["forward_rv"].to_numpy(), dummies[:, present])
            se = np.sqrt(np.diag(cov))
            idx = 0
            for k, name in enumerate(names):
                complete = sub.loc[sub["filtered_state"].eq(k), "forward_rv"].notna().sum()
                if present[k]:
                    out.append({"parameter_set": label, "period": period, "state": k, "state_name": name,
                                "mean_forward_rv": float(beta[idx]), "hac_se": float(se[idx]),
                                "n_dates_with_full_window": int(complete)})
                    idx += 1
                else:
                    out.append({"parameter_set": label, "period": period, "state": k, "state_name": name,
                                "mean_forward_rv": np.nan, "hac_se": np.nan, "n_dates_with_full_window": 0})
    table = pd.DataFrame(out)
    table["observed_order_rank"] = table.groupby(["parameter_set", "period"])["mean_forward_rv"].rank()
    return table


# ------------------------------------------------- retrospective (S4)


def retrospective(inputs: Inputs, dated: pd.DataFrame):
    """Viterbi profiles, transition matrix and episodes for the primary K3 (retrospective)."""
    names = inputs.spec["model"]["state_names"]
    params = inputs.models[PRIMARY][FOCAL]
    part = dated[dated["candidate_id"].eq(FOCAL) & dated["parameter_set"].eq(PRIMARY)]
    joined = part[["date", "split", "viterbi_state"]].merge(inputs.frame[["date", *FEATURE_COLUMNS]], on="date") \
        .merge(inputs.underlying, on="date", how="left")
    profile = []
    mu = long_run_means(params)
    for k, name in enumerate(names):
        sub = joined[joined["viterbi_state"].eq(k)]
        row = {"state": k, "state_name": name, "inference": "viterbi (retrospective)",
               "share": float(len(sub) / len(joined)), "n_dates": int(len(sub)),
               "realized_vol_21d": float(sub["realized_volatility_21d"].mean()),
               "return_ann_pct": float(sub["log_return"].mean() * 252 * 100),
               "worst_day_pct": float(sub["log_return"].min() * 100),
               "longrun_log_atm_standardized": float(mu[k, 0]),
               "longrun_note": "not meaningful for short-lived regimes with spectral radius near 1"}
        row.update({f"mean_{c}": float(sub[c].mean()) for c in FEATURE_COLUMNS})
        profile.append(row)
    transition = pd.DataFrame(params.transition, index=names, columns=names)
    runs = episodes(joined["viterbi_state"].to_numpy(), joined["date"])
    runs["state_name"] = runs["state"].map(dict(enumerate(names)))
    return pd.DataFrame(profile), transition, runs


# --------------------------------------------------------------- run


def evaluate(inputs: Inputs) -> dict:
    """All tables for one run (no files written here)."""
    dated = dated_outputs(inputs)
    shares, durations, means = regime_behaviour(inputs, dated)
    profile, transition, runs = retrospective(inputs, dated)
    return {
        "dated": dated,
        "predictive_loglik_by_split": predictive_by_split(dated),
        "predictive_loglik_monthly": predictive_monthly(dated, inputs.target_split),
        "paired_differences": paired_differences(dated, inputs.target_split),
        "regime_shares_target": shares,
        "regime_durations_target": durations,
        "regime_feature_means_target": means,
        "forward_rv_by_state": forward_rv_by_state(inputs, dated),
        "retrospective_profile": profile,
        "transition_matrix": transition,
        "episodes_retrospective": runs,
    }
