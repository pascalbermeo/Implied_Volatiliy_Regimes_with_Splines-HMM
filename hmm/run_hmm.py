"""Fit candidate HMMs, select on 2024 validation, and save dated regime outputs.

From the repository root:

    python hmm/run_hmm.py --output-dir results/hmm/hmm_v1

The output folder must be new or empty; results are never overwritten.
"""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import scipy

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmm.fit_hmm import (
    FEATURE_COLUMNS,
    FEATURES_PATH,
    expected_durations,
    ROOT,
    fit_candidates,
    load_features,
    prepare,
    save_models,
    select_candidate,
    sha256_file,
)
from hmm.gaussian_hmm import INIT_STRATEGIES
from hmm.infer_regimes import (
    episode_lengths,
    predictive_loglik_table,
    regime_profile,
    regime_table,
)

UNDERLYING_PATH = ROOT / "data/processed/underlying_daily.parquet"


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def describe_model(params, scaler, log_atm) -> dict:
    """Human-readable parameters, with means mapped back to feature units."""
    mean = np.array(scaler["mean"])
    std = np.array(scaler["std"])
    raw_means = params.means * std + mean
    if log_atm:
        raw_means[:, 0] = np.exp(raw_means[:, 0])
    stay = np.diag(params.transition)
    return {
        "state_order": "ascending mean ATM level (state 0 = lowest)",
        "start": params.start.tolist(),
        "transition": params.transition.tolist(),
        "expected_duration_days": [None if np.isinf(v) else v for v in expected_durations(stay).tolist()],
        "means_standardized": params.means.tolist(),
        "means_feature_units": [dict(zip(FEATURE_COLUMNS, row)) for row in raw_means.tolist()],
        "note_atm": "ATM mean shown as exp(mean log ATM) when log_atm is true (geometric mean).",
    }


def run(output_dir, state_counts, covariance_types, n_seeds, log_atm, max_iter, tol,
        init_strategies=("kmeans++",)):
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty; choose a new --output-dir.")
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_features(FEATURES_PATH)
    X, scaler = prepare(frame, log_atm=log_atm)
    splits = frame["split"].to_numpy()
    seeds = list(range(n_seeds))

    summary, models = fit_candidates(
        X, splits, state_counts, covariance_types, seeds, max_iter, tol, init_strategies
    )
    selected = select_candidate(summary)
    summary["selected"] = summary["candidate_id"].eq(selected)
    summary.to_csv(output_dir / "candidates.csv", index=False)
    save_models(output_dir / "models.npz", models)

    # Dated outputs for every candidate, so evaluation can compare without refitting.
    regimes = pd.concat(
        [regime_table(frame, X, p, cid) for cid, p in models.items()], ignore_index=True
    )
    regimes.to_parquet(output_dir / "regimes.parquet", index=False)
    predictive_loglik_table(frame, X, models).to_parquet(
        output_dir / "predictive_loglik.parquet", index=False
    )

    params = models[selected]
    selected_regimes = regimes[regimes["candidate_id"].eq(selected)].reset_index(drop=True)
    underlying = pd.read_parquet(UNDERLYING_PATH)
    profile = regime_profile(selected_regimes, frame, underlying)
    profile.to_csv(output_dir / "selected_regime_profile.csv", index=False)
    episodes = episode_lengths(selected_regimes["viterbi_state"])
    episodes.groupby("state")["length"].describe().to_csv(output_dir / "selected_episode_lengths.csv")

    write_json(output_dir / "selected_model.json", {
        "candidate_id": selected,
        "selection_rule": "max validation (2024) one-step predictive log-likelihood among converged candidates",
        **describe_model(params, scaler, log_atm),
    })
    write_json(output_dir / "run.json", {
        "run_id": uuid4().hex,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": {
            "features_path": str(FEATURES_PATH.relative_to(ROOT)),
            "features_sha256": sha256_file(FEATURES_PATH),
            "spline_study_run_id": str(frame["study_run_id"].iloc[0]),
            "spline_candidate_id": str(frame["candidate_id"].iloc[0]),
            "feature_definition_version": str(frame["feature_definition_version"].iloc[0]),
        },
        "feature_order": list(FEATURE_COLUMNS),
        "transform": {"log_atm_level": log_atm, "standardization": scaler,
                      "fitted_on": "development"},
        "missing_dates": {
            "dates": frame.loc[frame["fit_status"].ne("ok"), "date"].dt.strftime("%Y-%m-%d").tolist(),
            "policy": "kept in the sequence; emission likelihood set to 1 so the state "
                      "transitions through the date without evidence (no imputation, no dropping)",
        },
        "time_index": "one step per trading date in the handoff; weekends/holidays are not modeled as gaps",
        "training": {"split": "development", "state_counts": state_counts,
                     "covariance_types": covariance_types, "seeds": seeds,
                     "max_iter": max_iter, "tol": tol,
                     "init_strategies": list(init_strategies),
                     "initialization": {
                         "kmeans++": "k-means++ means, cluster covariances (one fit per seed)",
                         "segments": "random contiguous blocks (geometric lengths, mean 40 days) "
                                     "with random states (one fit per seed)",
                         "atm_quantile": "equal-count bins of standardized log ATM level (one fit)",
                         "common": "uniform start, self-transition 0.95; highest training "
                                   "log-likelihood across all initializations is kept",
                     }},
        "selection": {"split": "validation", "selected": selected},
        "evaluation_split_untouched_for_selection": True,
        "inference_outputs": {
            "filtered_p*": "P(s_t | y_1..y_t), real-time",
            "smoothed_p*": "P(s_t | y_1..y_T), retrospective",
            "viterbi_state": "most likely path given all dates, retrospective",
        },
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
    })
    print(f"Selected {selected}. Outputs in {output_dir}")
    return summary, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT / "results/hmm/hmm_v1"))
    parser.add_argument("--states", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--covariance", nargs="+", default=["full", "diag"], choices=["full", "diag"])
    parser.add_argument("--seeds", type=int, default=10, help="EM restarts per random strategy")
    parser.add_argument("--init-strategies", nargs="+", default=["kmeans++"], choices=list(INIT_STRATEGIES),
                        help="initializations to try; the best training log-likelihood is kept")
    parser.add_argument("--no-log-atm", action="store_true", help="use ATM level without log")
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-6)
    args = parser.parse_args()
    run(args.output_dir, args.states, args.covariance, args.seeds,
        not args.no_log_atm, args.max_iter, args.tol, args.init_strategies)


if __name__ == "__main__":
    main()
