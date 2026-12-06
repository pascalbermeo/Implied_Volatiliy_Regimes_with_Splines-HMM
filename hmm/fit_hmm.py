"""Fit candidate Gaussian HMMs on development dates and select on validation.

Input is the frozen spline handoff results/splines/daily_features.parquet.
Feature transformations (log ATM level, standardization) are learned from
development dates only. Each candidate (state count, covariance type) is fitted
by Baum-Welch from several k-means++ seeds; the seed with the highest
development log-likelihood is kept. Candidates are compared by validation
(2024) predictive log-likelihood, computed by running the forward recursion
through development and continuing into 2024 with parameters fixed. The 2025
evaluation dates are never used here.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmm.gaussian_hmm import (
    HMMParams,
    baum_welch,
    n_free_parameters,
    relabel_by,
    stepwise_log_likelihood,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "results/splines/daily_features.parquet"
FEATURE_COLUMNS = ("atm_level", "downside_skew", "curvature", "term_structure")
TRAIN_SPLIT = "development"
SELECTION_SPLIT = "validation"


def sha256_file(path: Path) -> str:
    """Hash an input file for provenance."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_features(path: Path = FEATURES_PATH) -> pd.DataFrame:
    """Load the daily handoff, keeping every date in chronological order."""
    frame = pd.read_parquet(path).sort_values("date").reset_index(drop=True)
    if frame["date"].duplicated().any():
        raise ValueError("Feature table must have one row per date.")
    bad = frame["fit_status"].ne("ok") & frame[list(FEATURE_COLUMNS)].notna().any(axis=1)
    if bad.any():
        raise ValueError("Non-ok rows must have all features missing.")
    return frame


def raw_matrix(frame: pd.DataFrame, log_atm: bool) -> np.ndarray:
    """Return the (T, 4) feature matrix, NaN rows kept for missing dates."""
    X = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=float).copy()
    if log_atm:
        X[:, 0] = np.log(X[:, 0])
    return X


def fit_scaler(X: np.ndarray, train_mask: np.ndarray) -> dict:
    """Standardization parameters learned on training rows only."""
    train = X[train_mask]
    return {
        "mean": np.nanmean(train, axis=0).tolist(),
        "std": np.nanstd(train, axis=0, ddof=0).tolist(),
    }


def apply_scaler(X: np.ndarray, scaler: dict) -> np.ndarray:
    """Standardize; NaN rows stay NaN."""
    return (X - np.array(scaler["mean"])) / np.array(scaler["std"])


def prepare(frame: pd.DataFrame, log_atm: bool = True):
    """Return standardized matrix, scaler, and split masks."""
    X = raw_matrix(frame, log_atm)
    train = frame["split"].eq(TRAIN_SPLIT).to_numpy()
    scaler = fit_scaler(X, train)
    return apply_scaler(X, scaler), scaler


def order_states(params: HMMParams) -> HMMParams:
    """Relabel states by ascending mean (transformed) ATM level.

    State 0 is then the lowest-volatility regime within a given model. Labels
    are still model-specific: state 2 of K=3 is not state 2 of K=4.
    """
    return relabel_by(params, np.argsort(params.means[:, 0]))


def predictive_split_ll(X, params, split_labels) -> dict:
    """Sum of one-step predictive log-likelihoods within each split.

    Because the forward recursion runs from the first date, later splits are
    conditioned on all earlier observations, with parameters held fixed.
    """
    steps = stepwise_log_likelihood(X, params)
    observed = ~np.isnan(X).any(axis=1)
    result = {}
    for split in pd.unique(split_labels):
        in_split = (split_labels == split) & observed
        result[split] = (float(steps[in_split].sum()), int(in_split.sum()))
    return result


def initializations(seeds, init_strategies, n_states):
    """(strategy, seed) pairs to try: every seed for random strategies, once for deterministic ones.

    A one-state model has a single optimum, so it is fitted once.
    """
    if n_states == 1:
        return [(init_strategies[0], seeds[0])]
    pairs = []
    for strategy in init_strategies:
        if strategy == "atm_quantile":
            pairs.append((strategy, -1))
        else:
            pairs.extend((strategy, seed) for seed in seeds)
    return pairs


def init_label(strategy, seed) -> str:
    """Readable identifier for one initialization, e.g. 'segments:12'."""
    return strategy if seed < 0 else f"{strategy}:{seed}"


def fit_candidates(X, splits, state_counts, covariance_types, seeds, max_iter, tol,
                   init_strategies=("kmeans++",)):
    """Fit every candidate on development rows and score it on validation."""
    train_rows = splits == TRAIN_SPLIT
    # Development ends before validation begins, so the training sequence is a prefix.
    if not train_rows[: train_rows.sum()].all():
        raise ValueError("Development dates must form the leading block.")
    X_train = X[train_rows]
    known = np.isin(splits, [TRAIN_SPLIT, SELECTION_SPLIT])
    X_known = X[known]
    n_train_obs = int((~np.isnan(X_train).any(axis=1)).sum())

    rows, models = [], {}
    for cov_type in covariance_types:
        for K in state_counts:
            fits = []
            for strategy, seed in initializations(seeds, list(init_strategies), K):
                params, history, converged = baum_welch(
                    X_train, K, cov_type, seed=seed, max_iter=max_iter, tol=tol, init_strategy=strategy
                )
                fits.append((history[-1], seed, params, history, converged, init_label(strategy, seed)))
            best_ll, best_seed, params, history, converged, best_init = max(fits, key=lambda f: f[0])
            params = order_states(params)
            candidate_id = f"K{K}_{cov_type}"
            models[candidate_id] = params

            scores = predictive_split_ll(X_known, params, splits[known])
            val_ll, n_val = scores[SELECTION_SPLIT]
            k_params = n_free_parameters(K, X.shape[1], cov_type)
            diag = np.diag(params.transition)
            rows.append({
                "candidate_id": candidate_id,
                "n_states": K,
                "covariance_type": cov_type,
                "n_parameters": k_params,
                "best_seed": best_seed,
                "best_init": best_init,
                "seeds_tried": len(fits),
                "inits_reaching_best": int(sum(best_ll - f[0] < 1.0 for f in fits)),
                "seed_ll_spread": float(max(f[0] for f in fits) - min(f[0] for f in fits)),
                "converged": bool(converged),
                "n_iterations": len(history),
                "train_loglik": float(best_ll),
                "n_train_obs": n_train_obs,
                "aic": float(-2 * best_ll + 2 * k_params),
                "bic": float(-2 * best_ll + k_params * np.log(n_train_obs)),
                "validation_loglik": val_ll,
                "n_validation_obs": n_val,
                "validation_loglik_per_date": val_ll / n_val,
                "min_self_transition": float(diag.min()),
                "max_expected_duration_days": float(np.max(expected_durations(diag))),
            })
            print(
                f"{candidate_id:10s} train ll {best_ll:10.2f}  BIC {rows[-1]['bic']:10.2f}  "
                f"val ll/date {rows[-1]['validation_loglik_per_date']:8.4f}  conv={converged}"
            )
    return pd.DataFrame(rows), models


def expected_durations(stay: np.ndarray) -> np.ndarray:
    """Expected run length 1/(1 - p_ii) in trading days; inf for an absorbing state."""
    with np.errstate(divide="ignore"):
        return np.where(stay >= 1, np.inf, 1 / (1 - stay))


def select_candidate(summary: pd.DataFrame) -> str:
    """Highest validation predictive log-likelihood among converged multi-run fits."""
    eligible = summary[summary["converged"]]
    if eligible.empty:
        raise RuntimeError("No candidate converged.")
    return str(eligible.loc[eligible["validation_loglik"].idxmax(), "candidate_id"])


def save_models(path: Path, models: dict) -> None:
    """Store all candidate parameters in one npz, keyed by candidate id."""
    arrays = {}
    for cid, p in models.items():
        arrays[f"{cid}__start"] = p.start
        arrays[f"{cid}__transition"] = p.transition
        arrays[f"{cid}__means"] = p.means
        arrays[f"{cid}__covariances"] = p.covariances
    np.savez(path, **arrays)


def load_models(path: Path) -> dict:
    """Inverse of save_models; loads without pickle."""
    data = np.load(path, allow_pickle=False)
    ids = sorted({key.split("__")[0] for key in data.files})
    return {
        cid: HMMParams(
            data[f"{cid}__start"],
            data[f"{cid}__transition"],
            data[f"{cid}__means"],
            data[f"{cid}__covariances"],
        )
        for cid in ids
    }
