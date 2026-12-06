"""Derive dated regime outputs from saved HMM parameters.

Three inference methods answer different questions and are stored separately:

- filtered:  P(s_t | y_1..y_t). Uses only information up to each date.
- smoothed:  P(s_t | y_1..y_T). Retrospective; uses future observations.
- viterbi:   single most likely state path given the whole sequence. Retrospective.

Parameters are always the development-fitted ones; running the recursions
through 2024 and 2025 does not refit anything.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmm.fit_hmm import FEATURE_COLUMNS
from hmm.gaussian_hmm import (
    HMMParams,
    filtered_probabilities,
    smoothed_posteriors,
    stepwise_log_likelihood,
    viterbi,
)


def regime_table(frame: pd.DataFrame, X: np.ndarray, params: HMMParams, candidate_id: str) -> pd.DataFrame:
    """One row per date with filtered/smoothed probabilities and Viterbi state."""
    filtered = filtered_probabilities(X, params)
    smoothed, _, _ = smoothed_posteriors(X, params)
    path = viterbi(X, params)
    out = frame[["date", "split", "fit_status"]].copy()
    out.insert(0, "candidate_id", candidate_id)
    out["observed"] = ~np.isnan(X).any(axis=1)
    for k in range(params.n_states):
        out[f"filtered_p{k}"] = filtered[:, k]
    for k in range(params.n_states):
        out[f"smoothed_p{k}"] = smoothed[:, k]
    out["filtered_state"] = filtered.argmax(axis=1)
    out["smoothed_state"] = smoothed.argmax(axis=1)
    out["viterbi_state"] = path
    return out


def predictive_loglik_table(frame, X, models: dict) -> pd.DataFrame:
    """Per-date one-step predictive log-likelihood for every candidate.

    Evaluation aggregates these by split (e.g. 2025 held-out log-likelihood).
    Missing dates carry zero and observed=False.
    """
    out = frame[["date", "split"]].copy()
    out["observed"] = ~np.isnan(X).any(axis=1)
    for cid, params in models.items():
        out[cid] = stepwise_log_likelihood(X, params)
    return out


def regime_profile(regimes, features, underlying, state_column="viterbi_state") -> pd.DataFrame:
    """Describe each state in original feature units plus realized volatility.

    Uses a retrospective state assignment by default; this is for
    interpretation, not a real-time signal.
    """
    joined = regimes.merge(features[["date", *FEATURE_COLUMNS]], on="date", how="left")
    joined = joined.merge(
        underlying[["date", "log_return", "realized_volatility_21d"]], on="date", how="left"
    )
    joined = joined[joined["observed"]]
    grouped = joined.groupby(state_column)
    profile = grouped[[*FEATURE_COLUMNS, "realized_volatility_21d"]].mean()
    profile["n_dates"] = grouped.size()
    profile["share_of_dates"] = profile["n_dates"] / profile["n_dates"].sum()
    profile["daily_return_std"] = grouped["log_return"].std()
    profile.index.name = "state"
    return profile.reset_index()


def episode_lengths(states: pd.Series) -> pd.DataFrame:
    """Lengths (in trading-day rows) of consecutive runs of each state."""
    change = states.ne(states.shift()).cumsum()
    runs = states.groupby(change).agg(["first", "size"])
    return runs.rename(columns={"first": "state", "size": "length"})
