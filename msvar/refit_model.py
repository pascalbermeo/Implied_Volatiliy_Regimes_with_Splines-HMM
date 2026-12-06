"""Refit sensitivity analyses for the MS-VAR specification (protocol section 5).

Builds three parameter sets for the selected model and the plain VAR(1)
comparison model, all on development + validation (2015-09 to 2024-12):
- `no_refit` (primary): the frozen development parameters;
- `update` (sensitivity 1): EM warm-started from them;
- `full_refit` (sensitivity 2): the broad initialization (k-means++, random
  segments, ATM-quantile), with the best fit aligned to the frozen regimes.

It reports each set's development + validation log-likelihood, its ARI with
the frozen regimes (Viterbi on those dates), and per-regime profiles. It
writes parameters only; the 2025 evaluation computes everything forward from
them. No row after 2024-12-31 is loaded.

    python msvar/refit_model.py --spec results/msvar/frozen_spec_draft.json --allow-draft \
        --output-dir results/msvar/refit_v1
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
from hmm.fit_hmm import ROOT, expected_durations, sha256_file
from hmm.state_matching import adjusted_rand
from msvar.estimation import INIT_STRATEGIES, fit_em
from msvar.model import (
    PARAMETER_NAMES,
    MSVARParams,
    load_models,
    log_likelihood,
    save_models,
    spectral_radius,
    viterbi,
)
from msvar.run_msvar import _fit_job, initializations, load_inputs
from msvar.stability_windows import align

FIT_SPLITS = ("development", "validation")
SAME_OPTIMUM_TOL = 1.0


def spec_params(spec) -> MSVARParams:
    stored = spec["model"]["parameters_standardized"]
    return MSVARParams(*(np.asarray(stored[name], dtype=float) for name in PARAMETER_NAMES))


def profile(cid, label, params, X, scaler, names):
    path = viterbi(X, params)
    shock = np.sqrt(np.stack([np.diag(c) for c in params.covariances])) * np.array(scaler["std"])
    durations = expected_durations(np.diag(params.transition))
    return [{"candidate_id": cid, "parameter_set": label, "state": k, "state_name": names[k] if names else None,
             "share_fit_dates": float((path == k).mean()), "expected_duration_days": float(durations[k]),
             "shock_sd_log_atm": float(shock[k, 0]), "shock_sd_skew": float(shock[k, 1]),
             "shock_sd_curvature": float(shock[k, 2]), "shock_sd_term": float(shock[k, 3])}
            for k in range(params.n_states)]


def run(spec_path, run_dir, output_dir, n_seeds, strategies, max_iter, tol, workers, allow_draft):
    spec_path, run_dir, output_dir = Path(spec_path), Path(run_dir), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty; choose a new --output-dir.")
    spec = json.loads(spec_path.read_text())
    allowed = {"frozen", "draft_for_team_review"} if allow_draft else {"frozen"}
    if spec["status"] not in allowed:
        raise ValueError("Use a frozen specification (or --allow-draft for a preview).")
    frame, X, scaler = load_inputs()
    fit = frame["split"].isin(FIT_SPLITS).to_numpy()
    if not fit[: fit.sum()].all():
        raise ValueError("Development and validation dates must form the leading block.")
    X_fit = X[fit]
    dev_models = {spec["candidate_id"]: spec_params(spec), "K1_msih": load_models(run_dir / "models.npz")["K1_msih"]}
    names = {spec["candidate_id"]: spec["model"]["state_names"]}
    seeds = list(range(n_seeds))
    output_dir.mkdir(parents=True, exist_ok=True)

    sets = {"no_refit": {}, "update": {}, "full_refit": {}}
    rows, profiles = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cid, frozen in dev_models.items():
            K = frozen.n_states
            update, history, converged = fit_em(X_fit, K, max_iter=max_iter, tol=tol, init=frozen)
            jobs = [(X_fit, K, s, seed, max_iter, tol) for s, seed in initializations(K, seeds, strategies)]
            fits = sorted(pool.map(_fit_job, jobs, chunksize=4), key=lambda f: f[0], reverse=True)
            full = align(frozen, fits[0][2]) if K > 1 else fits[0][2]
            hits = sum(fits[0][0] - f[0] < SAME_OPTIMUM_TOL for f in fits)
            ref_path = viterbi(X_fit, frozen)
            for label, params in (("no_refit", frozen), ("update", update), ("full_refit", full)):
                sets[label][cid] = params
                profiles.extend(profile(cid, label, params, X_fit, scaler, names.get(cid)))
                rows.append({
                    "candidate_id": cid, "parameter_set": label, "n_states": K,
                    "loglik_dev_val": log_likelihood(X_fit, params),
                    "ari_vs_frozen": adjusted_rand(ref_path, viterbi(X_fit, params)) if K > 1 else 1.0,
                    "spectral_radius_A": spectral_radius(params),
                    "full_refit_best_init": fits[0][1] if label == "full_refit" else None,
                    "full_refit_starts_reaching_best": f"{hits}/{len(fits)}" if label == "full_refit" else None,
                    "update_converged": bool(converged) if label == "update" else None,
                })
            print(f"{cid}: " + ", ".join(f"{r['parameter_set']} ll {r['loglik_dev_val']:.1f} ARI {r['ari_vs_frozen']:.3f}"
                                         for r in rows[-3:]) + f" (full refit {hits}/{len(fits)} reach best)")

    for label, models in sets.items():
        save_models(output_dir / f"models_{label}.npz", models)
    pd.DataFrame(rows).to_csv(output_dir / "candidates.csv", index=False)
    pd.DataFrame(profiles).to_csv(output_dir / "state_comparison.csv", index=False)
    (output_dir / "run.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "docs/evaluation_protocol_msvar.md section 5",
        "spec": {"path": str(spec_path.resolve().relative_to(ROOT)), "sha256": sha256_file(spec_path),
                 "status_at_run": spec["status"], "candidate_id": spec["candidate_id"]},
        "comparison_model_source": str(run_dir.resolve().relative_to(ROOT)),
        "fit_data": {"splits": list(FIT_SPLITS), "first_date": str(frame.loc[fit, "date"].min().date()),
                     "last_date": str(frame.loc[fit, "date"].max().date())},
        "full_refit_search": {"init_strategies": list(strategies), "seeds_per_random_strategy": n_seeds,
                              "max_iter": max_iter, "tol": tol},
        "parameter_sets": {"no_refit": "primary", "update": "sensitivity 1", "full_refit": "sensitivity 2"},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
    }, indent=2) + "\n")
    print(f"Outputs in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", default=str(ROOT / "results/msvar/frozen_spec.json"))
    parser.add_argument("--run-dir", default=str(ROOT / "results/msvar/msvar_v1"))
    parser.add_argument("--output-dir", default=str(ROOT / "results/msvar/refit_v1"))
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--init-strategies", nargs="+", default=list(INIT_STRATEGIES), choices=list(INIT_STRATEGIES))
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--allow-draft", action="store_true")
    args = parser.parse_args()
    run(args.spec, args.run_dir, args.output_dir, args.seeds, args.init_strategies, args.max_iter, args.tol,
        args.workers, args.allow_draft)


if __name__ == "__main__":
    main()
