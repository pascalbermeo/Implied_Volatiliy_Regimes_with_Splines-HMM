"""Expanding-window stability of the HMM regime structure (data up to 2024 only).

Refits the specification's model on expanding windows that all start on
2015-09-01 and end on 31 December of successive years. Each window uses the
broad initialization (k-means++, random segments, ATM-quantile) and keeps its
best fit. It then asks which of the specification's regimes recur:

- adjusted Rand index between the window fit and the specification's
  parameters, both decoded (Viterbi) on the window's own dates;
- per-state recall and precision after Hungarian matching on state means;
- matched state means in feature units, expected durations, and whether a state
  with an inverted term structure exists;
- how much better the window's best fit is than EM warm-started from the
  specification (does the specified structure stay a near-optimum?);
- identification inside each window: how many fits reach the best optimum,
  and the agreement of the next distinct optimum with it.

All windows use the specification's development standardization. With full
covariances the Gaussian likelihood is equivariant to this affine transform, so
the scaler does not change which partition is optimal. No 2025 row is read.

    python hmm/stability_windows.py --spec results/hmm/frozen_spec_v2_draft.json \
        --output-dir results/hmm/stability_v1
"""

import argparse
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmm.fit_hmm import (
    FEATURES_PATH,
    ROOT,
    apply_scaler,
    expected_durations,
    init_label,
    initializations,
    load_features,
    raw_matrix,
    save_models,
    sha256_file,
)
from hmm.gaussian_hmm import HMMParams, baum_welch, viterbi
from hmm.state_matching import adjusted_rand, align_to

END_YEARS = (2018, 2019, 2020, 2021, 2022, 2023, 2024)
LAST_ALLOWED = pd.Timestamp("2024-12-31")
SAME_OPTIMUM_TOL = 1.0
PARAMETER_NAMES = ("start", "transition", "means", "covariances")


def spec_parameters(spec) -> HMMParams:
    stored = spec["model"]["parameters_standardized"]
    return HMMParams(*(np.asarray(stored[name], dtype=float) for name in PARAMETER_NAMES))


def window_matrix(frame, spec, end_year):
    """Standardized features from the study start to 31 December of end_year."""
    end = pd.Timestamp(f"{end_year}-12-31")
    if end > LAST_ALLOWED:
        raise ValueError("Windows must end by 2024-12-31; 2025 is the evaluation holdout.")
    rows = (frame["date"] <= end).to_numpy()
    transform = spec["transform"]
    X = apply_scaler(raw_matrix(frame, bool(transform["log_atm_level"])), transform["standardization"])
    return X[rows], frame.loc[rows, "date"].reset_index(drop=True)


def fit_window(args):
    """Broad search on one window; returns the best fit and identification summary."""
    end_year, X, K, covariance_type, seeds, strategies, max_iter, tol, spec_params = args
    fits = []
    for strategy, seed in initializations(seeds, strategies, K):
        params, history, converged = baum_welch(
            X, K, covariance_type, seed=seed, max_iter=max_iter, tol=tol, init_strategy=strategy
        )
        fits.append((float(history[-1]), init_label(strategy, seed), params, bool(converged)))
    fits.sort(key=lambda f: f[0], reverse=True)
    best_ll, best_init, best, converged = fits[0]
    best_path = viterbi(X, best)
    distinct = [f for f in fits if best_ll - f[0] >= SAME_OPTIMUM_TOL]
    runner_up = distinct[0] if distinct else None
    warm, warm_history, _ = baum_welch(X, K, covariance_type, max_iter=max_iter, tol=tol, init=spec_params)
    return {
        "end_year": end_year,
        "best_loglik": best_ll,
        "best_init": best_init,
        "best_converged": converged,
        "fits": len(fits),
        "fits_reaching_best": int(sum(best_ll - f[0] < SAME_OPTIMUM_TOL for f in fits)),
        "next_optimum_gap": (best_ll - runner_up[0]) if runner_up else np.nan,
        "next_optimum_ari": adjusted_rand(best_path, viterbi(X, runner_up[2])) if runner_up else np.nan,
        "warm_from_spec_loglik": float(warm_history[-1]),
        "best_params": best,
        "warm_params": warm,
    }


def state_table(end_year, label, params, spec_params, X, dates, spec, underlying):
    """Per specified state: matched window state, means, durations, recall and precision."""
    aligned = align_to(spec_params, params)
    path = viterbi(X, aligned)
    ref = viterbi(X, spec_params)
    scaler = spec["transform"]["standardization"]
    raw = aligned.means * np.array(scaler["std"]) + np.array(scaler["mean"])
    if spec["transform"]["log_atm_level"]:
        raw[:, 0] = np.exp(raw[:, 0])
    durations = expected_durations(np.diag(aligned.transition))
    joined = pd.DataFrame({"date": dates, "state": path}).merge(underlying, on="date", how="left")
    rows = []
    for k, name in enumerate(spec["model"]["state_names"]):
        in_ref, in_win = ref == k, path == k
        row = {"end_year": end_year, "fit": label, "state": k, "state_name": name}
        row.update(dict(zip(spec["feature_order"], raw[k])))
        row.update({
            "expected_duration_days": float(durations[k]),
            "share": float(in_win.mean()),
            "recall_vs_spec": float((in_win & in_ref).sum() / max(in_ref.sum(), 1)),
            "precision_vs_spec": float((in_win & in_ref).sum() / max(in_win.sum(), 1)),
            "realized_vol_21d": float(joined.loc[joined["state"].eq(k), "realized_volatility_21d"].mean()),
        })
        rows.append(row)
    return rows, adjusted_rand(ref, path), bool(np.all(np.diff(aligned.means[:, 0]) > 0))


def run(spec_path, output_dir, n_seeds, max_iter, tol, workers):
    spec_path, output_dir = Path(spec_path), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty; choose a new --output-dir.")
    spec = json.loads(spec_path.read_text())
    if sha256_file(FEATURES_PATH) != spec["input"]["features_sha256"]:
        raise ValueError("Feature table differs from the one recorded in the specification.")
    frame = load_features(FEATURES_PATH)
    frame = frame[frame["date"] <= LAST_ALLOWED].reset_index(drop=True)  # never load 2025 rows
    underlying = pd.read_parquet(ROOT / "data/processed/underlying_daily.parquet")
    underlying = underlying.loc[underlying["date"] <= LAST_ALLOWED, ["date", "realized_volatility_21d"]]

    spec_params = spec_parameters(spec)
    K = spec["model"]["n_states"]
    covariance_type = spec["model"]["covariance_type"]
    strategies = spec["training"]["settings"].get("init_strategies", ["kmeans++"])
    seeds = list(range(n_seeds))
    windows = {year: window_matrix(frame, spec, year) for year in END_YEARS}
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(year, windows[year][0], K, covariance_type, seeds, strategies, max_iter, tol, spec_params)
            for year in END_YEARS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(fit_window, jobs))

    window_rows, state_rows, best_models = [], [], {}
    for res in results:
        year = res["end_year"]
        X, dates = windows[year]
        rows, ari, order_kept = state_table(year, "best", res["best_params"], spec_params, X, dates, spec, underlying)
        warm_rows, warm_ari, _ = state_table(year, "warm_from_spec", res["warm_params"], spec_params, X, dates,
                                             spec, underlying)
        state_rows.extend(rows + warm_rows)
        slopes = [r["term_structure"] for r in rows]
        best_models[f"end{year}"] = align_to(spec_params, res["best_params"])
        window_rows.append({
            "end_year": year,
            "n_observed": int((~np.isnan(X).any(axis=1)).sum()),
            "best_loglik": res["best_loglik"],
            "best_init": res["best_init"],
            "fits": res["fits"],
            "fits_reaching_best": res["fits_reaching_best"],
            "next_optimum_gap": res["next_optimum_gap"],
            "next_optimum_ari": res["next_optimum_ari"],
            "warm_from_spec_loglik": res["warm_from_spec_loglik"],
            "spec_structure_gap": res["best_loglik"] - res["warm_from_spec_loglik"],
            "ari_best_vs_spec": ari,
            "ari_warm_vs_spec": warm_ari,
            "atm_order_preserved": order_kept,
            "has_inverted_state": bool(min(slopes) < 0),
        })
        print(f"end {year}: best {res['best_loglik']:.1f} ({res['fits_reaching_best']}/{res['fits']}), "
              f"ARI vs spec {ari:.2f}, spec-structure gap {window_rows[-1]['spec_structure_gap']:.1f}")

    pd.DataFrame(window_rows).to_csv(output_dir / "windows.csv", index=False)
    pd.DataFrame(state_rows).to_csv(output_dir / "states.csv", index=False)
    save_models(output_dir / "window_models.npz", best_models)
    (output_dir / "run.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Expanding-window stability of the regime structure before the 2025 evaluation.",
        "spec": {"path": str(spec_path.resolve().relative_to(ROOT)), "sha256": sha256_file(spec_path),
                 "candidate_id": spec["candidate_id"], "status": spec["status"]},
        "windows": {"start": str(frame["date"].min().date()), "end_years": list(END_YEARS),
                    "last_date_loaded": str(frame["date"].max().date())},
        "search": {"init_strategies": strategies, "seeds_per_random_strategy": n_seeds,
                   "max_iter": max_iter, "tol": tol, "same_optimum_tolerance": SAME_OPTIMUM_TOL},
        "standardization": "specification's development scaler for every window",
        "decoding": "Viterbi on each window's own dates for both the window fit and the specification",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
    }, indent=2) + "\n")
    print(f"Outputs in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", default=str(ROOT / "results/hmm/frozen_spec_v2_draft.json"))
    parser.add_argument("--output-dir", default=str(ROOT / "results/hmm/stability_v1"))
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--workers", type=int, default=min(len(END_YEARS), os.cpu_count() or 1))
    args = parser.parse_args()
    run(args.spec, args.output_dir, args.seeds, args.max_iter, args.tol, args.workers)


if __name__ == "__main__":
    main()
