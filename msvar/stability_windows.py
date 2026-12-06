"""Expanding-window stability for MSIH-VAR candidates (Phase 4, rule test 2).

For each K, refits the model on windows from 2015-09-01 to 31 December of
2018-2024, using the broad initialization, and keeps each window's best fit.
The 2023 window is the development sample, so the development fit is reused
for it. Each window fit is matched to the development fit (Hungarian on
long-run levels mu_k, or intercepts if non-stationary). Both are decoded
(Viterbi) on the window's dates, and the script reports per regime:
- recall and precision against the development fit;
- matched long-run level and shock volatility;
- the window ARI.

Rule test 2 (docs/evaluation_protocol_msvar.md, section 4): every regime
recurs (recall >= 0.6 and precision >= 0.6) in at least 3 of the 4 counted
windows (ending 2020, 2021, 2022, 2024). No 2025 row is loaded.

    python msvar/stability_windows.py --run-dir results/msvar/msvar_v1 --output-dir results/msvar/stability_v1
"""

import argparse
import json
import os
import platform
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmm.fit_hmm import ROOT
from hmm.state_matching import adjusted_rand, match_states
from msvar.estimation import INIT_STRATEGIES, fit_em
from msvar.model import long_run_means, load_models, relabel, save_models, viterbi
from msvar.run_msvar import initializations, label, load_inputs

END_YEARS = (2018, 2019, 2020, 2021, 2022, 2023, 2024)
COUNTED = (2020, 2021, 2022, 2024)
DEV_WINDOW = 2023
RECALL_MIN = PRECISION_MIN = 0.6
MIN_COUNTED = 3
SAME_OPTIMUM_TOL = 1.0


def matching_key(params):
    mu = long_run_means(params)
    return params.intercepts if np.isnan(mu).any() else mu


def align(reference, other):
    """Relabel `other` so regime i is the one matched to reference regime i."""
    return relabel(other, match_states(matching_key(reference), matching_key(other)))


def _job(args):
    K, year, X, strategy, seed, max_iter, tol = args
    params, history, converged = fit_em(X, K, strategy, seed, max_iter, tol)
    return K, year, float(history[-1]), label(strategy, seed), params, bool(converged)


def run(run_dir, output_dir, state_counts, n_seeds, strategies, max_iter, tol, workers):
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty; choose a new --output-dir.")
    frame, X, scaler = load_inputs()  # rows up to 2024-12-31 only
    dev_models = load_models(run_dir / "models.npz")
    windows = {y: X[(frame["date"] <= pd.Timestamp(f"{y}-12-31")).to_numpy()] for y in END_YEARS}
    seeds = list(range(n_seeds))
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(K, y, windows[y], s, seed, max_iter, tol)
            for K in state_counts for y in END_YEARS if y != DEV_WINDOW
            for s, seed in initializations(K, seeds, strategies)]
    results = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for K, y, ll, init, params, converged in pool.map(_job, jobs, chunksize=4):
            results[(K, y)].append((ll, init, params, converged))

    window_rows, state_rows, outcome_rows, best_models = [], [], [], {}
    for K in state_counts:
        dev = dev_models[f"K{K}_msih"]
        recur = defaultdict(dict)
        for y in END_YEARS:
            Xw = windows[y]
            if y == DEV_WINDOW:
                best, best_ll, best_init, hits, n_fits = dev, np.nan, "development fit", np.nan, 0
            else:
                fits = sorted(results[(K, y)], key=lambda f: f[0], reverse=True)
                best_ll, best_init = fits[0][0], fits[0][1]
                best = align(dev, fits[0][2])
                hits = sum(best_ll - f[0] < SAME_OPTIMUM_TOL for f in fits)
                n_fits = len(fits)
            best_models[f"K{K}_end{y}"] = best
            ref, win = viterbi(Xw, dev), viterbi(Xw, best)
            mu = long_run_means(best)
            mu_atm = np.exp(mu[:, 0] * scaler["std"][0] + scaler["mean"][0]) if not np.isnan(mu).any() else [np.nan] * K
            for k in range(K):
                in_ref, in_win = ref == k, win == k
                recall = float((in_ref & in_win).sum() / max(in_ref.sum(), 1))
                precision = float((in_ref & in_win).sum() / max(in_win.sum(), 1))
                recur[k][y] = recall >= RECALL_MIN and precision >= PRECISION_MIN
                state_rows.append({
                    "n_states": K, "end_year": y, "state": k, "recall": recall, "precision": precision,
                    "recurs": recur[k][y], "share": float(in_win.mean()),
                    "longrun_atm_level": float(mu_atm[k]),
                    "shock_sd_log_atm": float(np.sqrt(best.covariances[k][0, 0]) * scaler["std"][0]),
                })
            window_rows.append({
                "n_states": K, "end_year": y, "counted": y in COUNTED, "best_loglik": best_ll, "best_init": best_init,
                "fits": n_fits, "fits_reaching_best": hits, "ari_vs_development": adjusted_rand(ref, win),
            })
        counts = {k: sum(recur[k][y] for y in COUNTED) for k in range(K)}
        outcome_rows.append({
            "n_states": K, **{f"state{k}_counted_recurrences": counts[k] for k in range(K)},
            "stable": all(c >= MIN_COUNTED for c in counts.values()),
        })
        print(f"K{K}: counted recurrences {counts} -> stable {outcome_rows[-1]['stable']}")

    pd.DataFrame(window_rows).to_csv(output_dir / "windows.csv", index=False)
    pd.DataFrame(state_rows).to_csv(output_dir / "states.csv", index=False)
    pd.DataFrame(outcome_rows).to_csv(output_dir / "outcome.csv", index=False)
    save_models(output_dir / "window_models.npz", best_models)
    (output_dir / "run.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "docs/evaluation_protocol_msvar.md section 4, test 2",
        "source_run": str(run_dir), "state_counts": list(state_counts),
        "windows": {"start": str(frame["date"].min().date()), "end_years": list(END_YEARS), "counted": list(COUNTED),
                    "development_window_reused": DEV_WINDOW, "last_date_loaded": str(frame["date"].max().date())},
        "search": {"init_strategies": list(strategies), "seeds_per_random_strategy": n_seeds,
                   "max_iter": max_iter, "tol": tol},
        "rule": {"recall_min": RECALL_MIN, "precision_min": PRECISION_MIN, "min_counted_windows": MIN_COUNTED},
        "matching": "Hungarian on long-run levels mu_k (standardized), intercepts if non-stationary",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
    }, indent=2) + "\n")
    print(f"Outputs in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", default=str(ROOT / "results/msvar/msvar_v1"))
    parser.add_argument("--output-dir", default=str(ROOT / "results/msvar/stability_v1"))
    parser.add_argument("--states", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--init-strategies", nargs="+", default=list(INIT_STRATEGIES), choices=list(INIT_STRATEGIES))
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    run(args.run_dir, args.output_dir, args.states, args.seeds, args.init_strategies, args.max_iter, args.tol,
        args.workers)


if __name__ == "__main__":
    main()
