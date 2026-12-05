"""Write the MS-VAR specification (draft or frozen) with provenance (Phase 5).

Copies the selected candidate's development parameters from a msvar_v1-style
run into a self-contained JSON. It records:
- input and artifact hashes, transform, likelihood conventions;
- regime names and profiles;
- the selection-rule evidence (estimability, stability, 2024 test);
- the refit policy;
- limitations taken from the development checks.

Before writing, it recomputes the development log-likelihood from the stored
parameters and checks it against the run. No model is fitted, and no row after
2024-12-31 is loaded.

    python msvar/freeze_model.py --output results/msvar/frozen_spec_draft.json
    python msvar/freeze_model.py --status frozen --approved-by "Project team" \
        --output results/msvar/frozen_spec.json
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmm.fit_hmm import FEATURE_COLUMNS, FEATURES_PATH, ROOT, expected_durations, sha256_file
from msvar.model import PARAMETER_NAMES, load_models, log_likelihood, long_run_means, n_free_parameters, spectral_radius
from msvar.run_msvar import TRAIN_SPLIT, load_inputs

LOGLIK_TOLERANCE = 1e-6


def rel(path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


def build_spec(run_dir, candidate_id, state_names, checks_dir, stability_dir, status, approved_by):
    run_dir, checks_dir, stability_dir = Path(run_dir), Path(checks_dir), Path(stability_dir)
    run = json.loads((run_dir / "run.json").read_text())
    if sha256_file(FEATURES_PATH) != run["input"]["features_sha256"]:
        raise ValueError("Feature table differs from the one used by the run.")
    candidates = pd.read_csv(run_dir / "candidates.csv").set_index("candidate_id")
    row = candidates.loc[candidate_id]
    params = load_models(run_dir / "models.npz")[candidate_id]
    K = params.n_states
    if len(state_names) != K:
        raise ValueError(f"{candidate_id} has {K} regimes but {len(state_names)} names were given.")

    frame, X, scaler = load_inputs()
    if not np.allclose(scaler["mean"], run["transform"]["standardization"]["mean"]):
        raise ValueError("Recomputed development scaler differs from the run.")
    X_dev = X[frame["split"].eq(TRAIN_SPLIT).to_numpy()]
    dev_ll = log_likelihood(X_dev, params)
    if abs(dev_ll - row["train_loglik"]) > LOGLIK_TOLERANCE:
        raise ValueError(f"Development log-likelihood {dev_ll} does not match {row['train_loglik']}.")

    profiles = pd.read_csv(checks_dir / "profiles.csv")
    profiles = profiles[profiles["candidate_id"].eq(candidate_id)].sort_values("state")
    residuals = pd.read_csv(checks_dir / "pseudo_residuals.csv")
    residuals = residuals[residuals["candidate_id"].eq(candidate_id)]
    outcome = pd.read_csv(stability_dir / "outcome.csv").set_index("n_states").loc[K]
    test3 = pd.read_csv(stability_dir / "selection_test3.csv").set_index("comparison")
    windows = pd.read_csv(stability_dir / "windows.csv")
    windows = windows[windows["n_states"].eq(K)]
    durations = expected_durations(np.diag(params.transition))
    shock_sd = np.sqrt(np.stack([np.diag(c) for c in params.covariances])) * np.array(scaler["std"])

    regimes = []
    for k, name in enumerate(state_names):
        p = profiles.iloc[k]
        regimes.append({
            "state": k, "name": name, "share_development": float(p["share_dev"]),
            "mean_features_development": {c: float(p[f"mean_{c}"]) for c in FEATURE_COLUMNS},
            "daily_shock_sd": dict(zip(FEATURE_COLUMNS, shock_sd[k].tolist())),
            "expected_duration_days": float(durations[k]),
            "realized_vol_21d": float(p["realized_vol_21d"]),
            "sp500_return_annualized_pct": float(p["return_ann_pct"]),
        })

    return {
        "status": status,
        "schema_version": 1,
        "model_family": "MSIH-VAR(1): y_t = c_s + A y_{t-1} + e_t, e_t ~ N(0, Sigma_s), shared A",
        "candidate_id": candidate_id,
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "docs/evaluation_protocol_msvar.md",
        "source_run": {
            "run_dir": rel(run_dir), "run_id": run["run_id"],
            "run_json_sha256": sha256_file(run_dir / "run.json"),
            "models_npz_sha256": sha256_file(run_dir / "models.npz"),
            "candidates_csv_sha256": sha256_file(run_dir / "candidates.csv"),
        },
        "input": run["input"],
        "feature_order": run["feature_order"],
        "transform": run["transform"],
        "likelihood": run["likelihood"],
        "missing_date_rule": run["missing_date_rule"],
        "model": {
            "n_states": K,
            "n_free_parameters": n_free_parameters(K, params.n_features),
            "state_order": "ascending long-run log-ATM level",
            "state_names": list(state_names),
            "parameters_standardized": {name: getattr(params, name).tolist() for name in PARAMETER_NAMES},
            "spectral_radius_A": spectral_radius(params),
            "long_run_means_standardized": long_run_means(params).tolist(),
            "regimes": regimes,
        },
        "training": {
            "split": TRAIN_SPLIT, "train_loglik": float(row["train_loglik"]), "train_loglik_recomputed": dev_ll,
            "n_emissions": int(row["n_train_emissions"]), "best_init": row["best_init"],
            "inits_tried": int(row["inits_tried"]), "inits_reaching_best": int(row["inits_reaching_best"]),
            "converged": bool(row["converged"]), "settings": run["training"],
        },
        "selection": {
            "rule": "docs/evaluation_protocol_msvar.md section 4 (approved 2026-12-05 before fitting)",
            "test1_estimable": bool(row["estimable"]),
            "test2_stable": bool(outcome["stable"]),
            "test2_window_ari": dict(zip(windows["end_year"].astype(str), windows["ari_vs_development"].round(4))),
            "test3_vs_var1": test3.loc[f"{candidate_id} - K1_msih"][["mean_difference", "newey_west_se", "ratio"]].to_dict(),
            "validation_loglik_per_date": float(row["validation_loglik_per_date"]),
            "tie_break_vs_smaller_K": test3.loc[f"{candidate_id} - K2_msih"][["mean_difference", "newey_west_se", "ratio"]].to_dict()
            if f"{candidate_id} - K2_msih" in test3.index else None,
            "outcome_confirmed": "project team, 2026-12-05 (K = 3; calm, turbulent, crisis)",
            "evidence": [f"{rel(run_dir)}/README.md", f"{rel(checks_dir)}/README.md", f"{rel(stability_dir)}/README.md"],
            "uses_2025": False,
        },
        "refit_policy": {
            "primary": "no refit: these development parameters score 2025; the forward recursion runs from 2015-09",
            "sensitivity_1": "parameter update: EM warm-started from these parameters on development + validation",
            "sensitivity_2": "full refit on development + validation with the broad initialization; report ARI with these regimes",
            "results": "results/msvar/refit_v1/",
        },
        "comparison_model": "K1_msih (plain VAR(1)) from the same run, under the same refit policy",
        "approval": {"approved_by": approved_by,
                     "date_utc": datetime.now(timezone.utc).date().isoformat() if status == "frozen" else None},
        "limitations": [
            f"Spectral radius of A is {spectral_radius(params):.3f}: near unit root. Long-run levels "
            "(I - A)^-1 c_k are not meaningful for short-lived regimes; interpret regimes by shock covariance and episodes.",
            "Regimes are shock regimes (day-to-day turbulence of the surface), not multi-month level phases; "
            f"expected durations {', '.join(f'{d:.0f}' for d in durations)} days.",
            "Pseudo-residual lag-1 autocorrelation "
            f"{residuals['acf_lag1'].min():.2f} to {residuals['acf_lag1'].max():.2f}; small negative values in skew and "
            "term slope suggest day-to-day noise in the spline features.",
            "The crisis regime has few development episodes (1.6% of days), so its parameters are estimated from little data.",
            "Associations of regimes with returns or realized volatility are descriptive, not causal.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", default=str(ROOT / "results/msvar/msvar_v1"))
    parser.add_argument("--candidate", default="K3_msih")
    parser.add_argument("--state-names", nargs="+", default=["calm", "turbulent", "crisis"])
    parser.add_argument("--checks-dir", default=str(ROOT / "results/msvar/checks_v1"))
    parser.add_argument("--stability-dir", default=str(ROOT / "results/msvar/stability_v1"))
    parser.add_argument("--status", default="draft_for_team_review", choices=["draft_for_team_review", "frozen"])
    parser.add_argument("--approved-by", default=None)
    parser.add_argument("--output", default=str(ROOT / "results/msvar/frozen_spec_draft.json"))
    args = parser.parse_args()
    if args.status == "frozen" and not args.approved_by:
        raise ValueError("A frozen specification needs --approved-by.")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"{output} exists; specifications are never overwritten.")
    spec = build_spec(args.run_dir, args.candidate, args.state_names, args.checks_dir, args.stability_dir,
                      args.status, args.approved_by)
    output.write_text(json.dumps(spec, indent=2, default=float) + "\n")
    print(f"Wrote {output} ({spec['status']}, {spec['candidate_id']})")


if __name__ == "__main__":
    main()
