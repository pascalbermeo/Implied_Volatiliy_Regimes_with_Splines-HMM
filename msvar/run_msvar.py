"""Fit MSIH-VAR(1) candidates on development data and score them on 2024.

Phase 2 of docs/evaluation_protocol_msvar.md:
- data: rows up to 2024-12-31 only (2025 is never loaded);
- standardization: development mean/sd, identical to the Gaussian HMM;
- K = 1 (plain VAR(1)) to 4, each with the broad initialization;
- the best development fit is kept for each K;
- section 4 rule, test 1 (estimable) is recorded per K;
- validation (2024) one-step predictive log-likelihood is recorded for test 3.

    python msvar/run_msvar.py --output-dir results/msvar/msvar_v1
"""

import argparse
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import scipy

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmm.fit_hmm import FEATURE_COLUMNS, FEATURES_PATH, ROOT, expected_durations, load_features, prepare, sha256_file
from hmm.state_matching import adjusted_rand
from msvar.estimation import INIT_STRATEGIES, fit_em
from msvar.model import (
    emission_rows,
    filtered_probabilities,
    long_run_means,
    n_free_parameters,
    order_states,
    posteriors,
    save_models,
    spectral_radius,
    stepwise_log_likelihood,
    viterbi,
)

LAST_DATE = pd.Timestamp("2024-12-31")
TRAIN_SPLIT, SELECTION_SPLIT = "development", "validation"
SAME_OPTIMUM_TOL = 1.0
ESTIMABLE_MIN_HITS = 2
ESTIMABLE_GAP = 10.0
ESTIMABLE_ARI = 0.8


def load_inputs():
    """Features up to 2024 with the development scaler (2025 rows are dropped on load)."""
    frame = load_features(FEATURES_PATH)
    frame = frame[frame["date"] <= LAST_DATE].reset_index(drop=True)
    if frame["split"].eq("evaluation").any():
        raise RuntimeError("Evaluation rows must not be loaded on this branch before the freeze.")
    X, scaler = prepare(frame, log_atm=True)
    return frame, X, scaler


def initializations(n_states, seeds, strategies):
    """(strategy, seed) pairs; a one-regime model needs a single fit."""
    if n_states == 1:
        return [("kmeans++", 0)]
    pairs = []
    for strategy in strategies:
        if strategy == "atm_quantile":
            pairs.append((strategy, -1))
        else:
            pairs.extend((strategy, seed) for seed in seeds)
    return pairs


def label(strategy, seed):
    return strategy if seed < 0 else f"{strategy}:{seed}"


def _fit_job(args):
    X, n_states, strategy, seed, max_iter, tol = args
    params, history, converged = fit_em(X, n_states, strategy, seed, max_iter, tol)
    return float(history[-1]), label(strategy, seed), params, bool(converged), len(history)


def fit_candidate(X_train, n_states, seeds, strategies, max_iter, tol, pool):
    """All initializations for one K; returns sorted fits (best first)."""
    jobs = [(X_train, n_states, s, seed, max_iter, tol) for s, seed in initializations(n_states, seeds, strategies)]
    fits = list(pool.map(_fit_job, jobs, chunksize=4))
    fits.sort(key=lambda f: f[0], reverse=True)
    return fits


def identification(X_train, fits):
    """Test 1 of the selection rule: hits on the best optimum and the next distinct optimum."""
    best_ll, _, best, _, _ = fits[0]
    hits = sum(best_ll - f[0] < SAME_OPTIMUM_TOL for f in fits)
    runner = next((f for f in fits if best_ll - f[0] >= SAME_OPTIMUM_TOL), None)
    if runner is None:
        gap, ari = np.nan, np.nan
    else:
        gap = best_ll - runner[0]
        ari = adjusted_rand(viterbi(X_train, best), viterbi(X_train, runner[2]))
    estimable = hits >= ESTIMABLE_MIN_HITS and (runner is None or gap >= ESTIMABLE_GAP or ari >= ESTIMABLE_ARI)
    return hits, gap, ari, bool(estimable)


def feature_units(standardized, scaler):
    raw = standardized * np.array(scaler["std"]) + np.array(scaler["mean"])
    raw[..., 0] = np.exp(raw[..., 0])
    return raw


def profile_rows(cid, params, X_train, scaler):
    """Per regime: long-run level, shock volatility (feature units), duration, occupancy."""
    mu = long_run_means(params)
    mu_raw = feature_units(mu, scaler) if not np.isnan(mu).any() else np.full_like(mu, np.nan)
    shock_sd = np.sqrt(np.stack([np.diag(c) for c in params.covariances])) * np.array(scaler["std"])
    path = viterbi(X_train, params)
    durations = expected_durations(np.diag(params.transition))
    rows = []
    for k in range(params.n_states):
        row = {"candidate_id": cid, "state": k}
        row.update({f"longrun_{c}": v for c, v in zip(FEATURE_COLUMNS, mu_raw[k])})
        row.update({f"shock_sd_{c}": v for c, v in zip(FEATURE_COLUMNS, shock_sd[k])})
        row["shock_sd_note"] = "log ATM shock sd is in log units"
        row["expected_duration_days"] = float(durations[k])
        row["viterbi_share_dev"] = float((path == k).mean())
        rows.append(row)
    return rows


def regime_table(frame, X, params, cid):
    filtered = filtered_probabilities(X, params)
    smoothed, _, _ = posteriors(X, params)
    path = viterbi(X, params)
    out = frame[["date", "split", "fit_status"]].copy()
    out.insert(0, "candidate_id", cid)
    out["emission"] = emission_rows(X)
    for k in range(params.n_states):
        out[f"filtered_p{k}"] = filtered[:, k]
        out[f"smoothed_p{k}"] = smoothed[:, k]
    out["filtered_state"] = filtered.argmax(axis=1)
    out["viterbi_state"] = path
    return out


def run(output_dir, state_counts, n_seeds, strategies, max_iter, tol, workers):
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty; choose a new --output-dir.")
    frame, X, scaler = load_inputs()
    splits = frame["split"].to_numpy()
    train = splits == TRAIN_SPLIT
    if not train[: train.sum()].all():
        raise ValueError("Development dates must form the leading block.")
    X_train = X[train]
    n_train = int(emission_rows(X_train).sum())
    seeds = list(range(n_seeds))
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, fit_rows, profiles, models = [], [], [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for K in state_counts:
            fits = fit_candidate(X_train, K, seeds, strategies, max_iter, tol, pool)
            hits, gap, ari, estimable = identification(X_train, fits)
            best_ll, best_init, best, converged, n_iter = fits[0]
            params = order_states(best)
            cid = f"K{K}_msih"
            models[cid] = params
            fit_rows.extend({"candidate_id": cid, "init": f[1], "loglik": f[0], "converged": f[3],
                             "n_iterations": f[4]} for f in fits)
            steps = stepwise_log_likelihood(X, params)
            val_rows = (splits == SELECTION_SPLIT) & emission_rows(X)
            p = n_free_parameters(K, X.shape[1])
            stay = np.diag(params.transition)
            rows.append({
                "candidate_id": cid, "n_states": K, "n_parameters": p,
                "best_init": best_init, "inits_tried": len(fits), "inits_reaching_best": hits,
                "next_optimum_gap": gap, "next_optimum_ari": ari,
                "estimable": estimable if K > 1 else np.nan,
                "converged": converged, "n_iterations": n_iter,
                "train_loglik": best_ll, "n_train_emissions": n_train,
                "aic": -2 * best_ll + 2 * p, "bic": -2 * best_ll + p * np.log(n_train),
                "validation_loglik": float(steps[val_rows].sum()), "n_validation_emissions": int(val_rows.sum()),
                "validation_loglik_per_date": float(steps[val_rows].mean()),
                "spectral_radius_A": spectral_radius(params),
                "min_self_transition": float(stay.min()),
                "max_expected_duration_days": float(expected_durations(stay).max()),
            })
            profiles.extend(profile_rows(cid, params, X_train, scaler))
            r = rows[-1]
            print(f"{cid}: train ll {best_ll:.2f} ({hits}/{len(fits)} reach best, next gap {gap:.1f}, ARI {ari:.2f}) "
                  f"val ll/date {r['validation_loglik_per_date']:.4f}  rho(A) {r['spectral_radius_A']:.3f}")

    pd.DataFrame(rows).to_csv(output_dir / "candidates.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(output_dir / "fits.csv", index=False)
    pd.DataFrame(profiles).to_csv(output_dir / "state_profiles.csv", index=False)
    save_models(output_dir / "models.npz", models)
    pd.concat([regime_table(frame, X, p, cid) for cid, p in models.items()], ignore_index=True) \
        .to_parquet(output_dir / "regimes.parquet", index=False)
    predictive = frame[["date", "split"]].copy()
    predictive["emission"] = emission_rows(X)
    for cid, p in models.items():
        predictive[cid] = stepwise_log_likelihood(X, p)
    predictive.to_parquet(output_dir / "predictive_loglik.parquet", index=False)

    (output_dir / "run.json").write_text(json.dumps({
        "run_id": uuid4().hex,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "docs/evaluation_protocol_msvar.md (Phase 2)",
        "model": "MSIH-VAR(1): y_t = c_s + A y_{t-1} + e_t, e_t ~ N(0, Sigma_s), shared A",
        "input": {"features_path": str(FEATURES_PATH.relative_to(ROOT)), "features_sha256": sha256_file(FEATURES_PATH),
                  "last_date_loaded": str(frame["date"].max().date())},
        "feature_order": list(FEATURE_COLUMNS),
        "transform": {"log_atm_level": True, "standardization": scaler, "fitted_on": TRAIN_SPLIT},
        "missing_date_rule": "missing date and the following date contribute no emission; no imputation",
        "likelihood": "conditional on the first observation",
        "training": {"split": TRAIN_SPLIT, "state_counts": list(state_counts), "init_strategies": list(strategies),
                     "seeds": seeds, "max_iter": max_iter, "tol": tol, "algorithm": "ECM (msvar/estimation.py)"},
        "selection_rule_test_1": {"min_hits": ESTIMABLE_MIN_HITS, "same_optimum_tolerance": SAME_OPTIMUM_TOL,
                                  "next_optimum_gap": ESTIMABLE_GAP, "next_optimum_ari": ESTIMABLE_ARI},
        "validation": "2024 one-step predictive log-likelihood, forward recursion from 2015-09 with parameters fixed",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
    }, indent=2) + "\n")
    print(f"Outputs in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=str(ROOT / "results/msvar/msvar_v1"))
    parser.add_argument("--states", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--init-strategies", nargs="+", default=list(INIT_STRATEGIES), choices=list(INIT_STRATEGIES))
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    run(args.output_dir, args.states, args.seeds, args.init_strategies, args.max_iter, args.tol, args.workers)


if __name__ == "__main__":
    main()
