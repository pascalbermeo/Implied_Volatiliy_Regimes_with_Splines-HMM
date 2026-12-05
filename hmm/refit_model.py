"""Refit the frozen HMM and its comparison models on development + validation.

Implements decision D1 of docs/evaluation_protocol.md (section 4), following
the refit procedure recorded in results/hmm/frozen_spec.json:

- Data: development + validation dates (2015-09 to 2024-12). The missing date
  2017-08-17 is kept with emission likelihood 1.
- Fixed: state count, covariance type, feature order, log ATM transform, and
  the development standardization (not re-estimated).
- Fitting: EM warm-started from the development-fitted parameters, plus the
  restart initializations recorded in the specification's training settings
  (k-means++ only for the original spec; k-means++, random segments and
  ATM-quantile for spec v2). The highest log-likelihood on development +
  validation is kept.
- Labels: refit states are matched to the development-fitted states with the
  Hungarian algorithm on state means. Agreement is reported as the adjusted
  Rand index between the two parameter sets' Viterbi paths on the fit dates.

Development-fitted parameters come from the frozen spec (K3_full) and from the
hmm_v3 run (K1, K2 and K5 comparison models). The run writes dated outputs for
both parameter sets, `refit_dev_val` (primary) and `no_refit` (sensitivity),
for every date including 2025. It never reads or summarizes 2025 values. Those
belong to the single evaluation run. The VAR(1) reference is fitted in the
evaluation stage.

    python hmm/refit_model.py --output-dir results/hmm/refit_v1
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
    FEATURES_PATH,
    ROOT,
    apply_scaler,
    expected_durations,
    init_label,
    initializations,
    load_features,
    load_models,
    prepare,
    raw_matrix,
    save_models,
    sha256_file,
)
from hmm.gaussian_hmm import HMMParams, baum_welch, log_likelihood, n_free_parameters, viterbi
from hmm.infer_regimes import predictive_loglik_table, regime_table
from hmm.state_matching import adjusted_rand, align_to

FIT_SPLITS = ("development", "validation")
COMPARISON_MODELS = ("K1_full", "K2_full", "K5_full")
SAME_OPTIMUM_TOL = 1.0  # log-likelihood units
PARAMETER_NAMES = ("start", "transition", "means", "covariances")


def relative(path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


def frozen_parameters(spec) -> HMMParams:
    """Development-fitted parameters stored in the frozen specification."""
    stored = spec["model"]["parameters_standardized"]
    return HMMParams(*(np.asarray(stored[name], dtype=float) for name in PARAMETER_NAMES))


def load_inputs(spec_path: Path, sensitivity_run: Path, allow_draft=False, comparison_models=COMPARISON_MODELS):
    """Features standardized with the frozen scaler, and development-fitted models."""
    spec = json.loads(spec_path.read_text())
    allowed = {"frozen", "draft_for_team_review"} if allow_draft else {"frozen"}
    if spec["status"] not in allowed or spec["evaluation_policy"]["decision_D1"] != "refit_dev_val":
        raise ValueError("The specification must be frozen (or a draft with --allow-draft) with D1 = refit_dev_val.")
    if sha256_file(FEATURES_PATH) != spec["input"]["features_sha256"]:
        raise ValueError("Feature table differs from the one recorded in the frozen spec.")

    frame = load_features(FEATURES_PATH)
    transform = spec["transform"]
    X = apply_scaler(raw_matrix(frame, bool(transform["log_atm_level"])), transform["standardization"])
    _, recomputed = prepare(frame, log_atm=bool(transform["log_atm_level"]))
    if not np.allclose(recomputed["mean"], transform["standardization"]["mean"]):
        raise ValueError("Development scaler no longer matches the frozen spec.")

    run = json.loads((sensitivity_run / "run.json").read_text())
    check = json.loads((sensitivity_run / f"{spec_path.stem}_check.json").read_text())
    if run["transform"] != transform or not check["passed"]:
        raise ValueError(f"{sensitivity_run} does not match the frozen spec or its check failed.")
    saved = load_models(sensitivity_run / "models.npz")
    dev_models = {cid: saved[cid] for cid in comparison_models if cid != spec["candidate_id"]}
    dev_models[spec["candidate_id"]] = frozen_parameters(spec)
    order = sorted(dev_models, key=lambda cid: dev_models[cid].n_states)
    return spec, frame, X, run, {cid: dev_models[cid] for cid in order}


def refit_one(X_fit, dev_params, covariance_type, seeds, max_iter, tol, init_strategies=("kmeans++",)):
    """Warm start plus the spec's restart initializations; keep the best and align its labels."""
    K = dev_params.n_states
    fits = []
    params, history, converged = baum_welch(
        X_fit, K, covariance_type, max_iter=max_iter, tol=tol, init=dev_params
    )
    fits.append(("warm_start", float(history[-1]), params, bool(converged), len(history)))
    restarts = initializations(seeds, list(init_strategies), K) if K > 1 else []
    for strategy, seed in restarts:
        params, history, converged = baum_welch(
            X_fit, K, covariance_type, seed=seed, max_iter=max_iter, tol=tol, init_strategy=strategy
        )
        fits.append((init_label(strategy, seed), float(history[-1]), params, bool(converged), len(history)))

    best = max(fits, key=lambda f: f[1])
    restarts = pd.DataFrame(
        [{"source": f[0], "final_loglik": f[1], "converged": f[3], "n_iterations": f[4],
          "gap_to_best": best[1] - f[1]} for f in fits]
    )
    return align_to(dev_params, best[2]), best, restarts


def state_rows(cid, dev_params, refit_params, X_fit, spec, scaler, log_atm):
    """Per-state means in feature units, durations and occupancy, both parameter sets."""
    names = spec["model"]["state_names"] if cid == spec["candidate_id"] else None
    rows = []
    for label, params in (("no_refit", dev_params), ("refit_dev_val", refit_params)):
        raw = params.means * np.array(scaler["std"]) + np.array(scaler["mean"])
        if log_atm:
            raw[:, 0] = np.exp(raw[:, 0])
        path = viterbi(X_fit, params)
        durations = expected_durations(np.diag(params.transition))
        for k in range(params.n_states):
            row = {"candidate_id": cid, "parameter_set": label, "state": k,
                   "state_name": names[k] if names else None}
            row.update(dict(zip(spec["feature_order"], raw[k])))
            row["expected_duration_days"] = float(durations[k])
            row["viterbi_share_fit_dates"] = float((path == k).mean())
            rows.append(row)
    return rows


def summary_row(cid, dev_params, refit_params, best, restarts, X_fit, n_obs, covariance_type):
    """Selection, fit criteria and agreement between the two parameter sets."""
    K = dev_params.n_states
    p = n_free_parameters(K, dev_params.n_features, covariance_type)
    ll = best[1]
    dev_path = viterbi(X_fit, dev_params)
    refit_path = viterbi(X_fit, refit_params)
    warm = restarts.loc[restarts["source"].eq("warm_start")].iloc[0]
    return {
        "candidate_id": cid,
        "n_states": K,
        "n_parameters": p,
        "n_fit_obs": n_obs,
        "dev_params_loglik_on_fit_dates": log_likelihood(X_fit, dev_params),
        "warm_start_loglik": float(warm["final_loglik"]),
        "selected_source": best[0],
        "refit_loglik": ll,
        "restarts_tried": len(restarts),
        "fits_reaching_best": int((restarts["gap_to_best"] < SAME_OPTIMUM_TOL).sum()),
        "warm_start_reaches_best": bool(warm["gap_to_best"] < SAME_OPTIMUM_TOL),
        "converged": best[3],
        "n_iterations": best[4],
        "aic": -2 * ll + 2 * p,
        "bic": -2 * ll + p * np.log(n_obs),
        "adjusted_rand_vs_no_refit": adjusted_rand(dev_path, refit_path),
        "viterbi_agreement_vs_no_refit": float((dev_path == refit_path).mean()),
        "max_abs_mean_shift_std_units": float(np.abs(refit_params.means - dev_params.means).max()),
        "atm_order_preserved": bool(np.all(np.diff(refit_params.means[:, 0]) > 0)),
    }


def dated_outputs(frame, X, model_sets):
    """Regime tables and predictive log-likelihoods for every date and parameter set."""
    regimes, predictive = [], []
    for label, models in model_sets.items():
        for cid, params in models.items():
            table = regime_table(frame, X, params, cid)
            table.insert(1, "parameter_set", label)
            regimes.append(table)
        table = predictive_loglik_table(frame, X, models)
        table.insert(0, "parameter_set", label)
        predictive.append(table)
    return pd.concat(regimes, ignore_index=True), pd.concat(predictive, ignore_index=True)


def run(spec_path, sensitivity_run, output_dir, n_seeds, max_iter, tol, allow_draft=False,
        comparison_models=COMPARISON_MODELS):
    spec_path, sensitivity_run, output_dir = Path(spec_path), Path(sensitivity_run), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty; choose a new --output-dir.")

    spec, frame, X, sens_run, dev_models = load_inputs(spec_path, sensitivity_run, allow_draft, comparison_models)
    init_strategies = spec["training"]["settings"].get("init_strategies", ["kmeans++"])
    splits = frame["split"].to_numpy()
    fit_rows = np.isin(splits, FIT_SPLITS)
    if not fit_rows[: fit_rows.sum()].all():
        raise ValueError("Development and validation dates must form the leading block.")
    X_fit = X[fit_rows]
    n_obs = int((~np.isnan(X_fit).any(axis=1)).sum())
    covariance_type = spec["model"]["covariance_type"]
    scaler = spec["transform"]["standardization"]
    log_atm = bool(spec["transform"]["log_atm_level"])
    seeds = list(range(n_seeds))
    output_dir.mkdir(parents=True, exist_ok=True)

    refit_models, summaries, restart_tables, states = {}, [], [], []
    for cid, dev_params in dev_models.items():
        refit_params, best, restarts = refit_one(
            X_fit, dev_params, covariance_type, seeds, max_iter, tol, init_strategies
        )
        refit_models[cid] = refit_params
        restart_tables.append(restarts.assign(candidate_id=cid))
        summaries.append(summary_row(cid, dev_params, refit_params, best, restarts, X_fit, n_obs, covariance_type))
        states.extend(state_rows(cid, dev_params, refit_params, X_fit, spec, scaler, log_atm))
        s = summaries[-1]
        print(f"{cid:8s} refit ll {s['refit_loglik']:10.2f} from {s['selected_source']:10s} "
              f"best-optimum fits {s['fits_reaching_best']}/{s['restarts_tried']}  "
              f"ARI vs no-refit {s['adjusted_rand_vs_no_refit']:.3f}")

    pd.DataFrame(summaries).to_csv(output_dir / "candidates.csv", index=False)
    pd.concat(restart_tables, ignore_index=True).to_csv(output_dir / "restarts.csv", index=False)
    pd.DataFrame(states).to_csv(output_dir / "state_comparison.csv", index=False)
    save_models(output_dir / "models_refit_dev_val.npz", refit_models)
    save_models(output_dir / "models_no_refit.npz", dev_models)

    regimes, predictive = dated_outputs(
        frame, X, {"refit_dev_val": refit_models, "no_refit": dev_models}
    )
    regimes.to_parquet(output_dir / "regimes.parquet", index=False)
    predictive.to_parquet(output_dir / "predictive_loglik.parquet", index=False)

    (output_dir / "run.json").write_text(json.dumps({
        "run_id": uuid4().hex,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Decision D1 (docs/evaluation_protocol.md section 4): refit on development + validation.",
        "frozen_spec": {"path": relative(spec_path), "sha256": sha256_file(spec_path),
                        "candidate_id": spec["candidate_id"], "status_at_run": spec["status"]},
        "sensitivity_run": {"path": relative(sensitivity_run), "run_id": sens_run["run_id"],
                            "models_npz_sha256": sha256_file(sensitivity_run / "models.npz"),
                            "models": [cid for cid in comparison_models if cid != spec["candidate_id"]]},
        "input": spec["input"],
        "feature_order": spec["feature_order"],
        "transform": {**spec["transform"], "note": "development standardization reused, not re-estimated"},
        "fit_data": {"splits": list(FIT_SPLITS), "n_rows": int(fit_rows.sum()), "n_observed": n_obs,
                     "first_date": str(frame.loc[fit_rows, "date"].min().date()),
                     "last_date": str(frame.loc[fit_rows, "date"].max().date())},
        "missing_dates": spec["missing_dates"],
        "procedure": {
            "initializations": "warm start from development-fitted parameters + restarts",
            "init_strategies": list(init_strategies),
            "seeds": seeds, "max_iter": max_iter, "tol": tol,
            "selection": "highest development + validation log-likelihood across all initializations",
            "state_matching": "Hungarian on state means, aligned to the development-fitted states",
            "same_optimum_tolerance_loglik": SAME_OPTIMUM_TOL,
        },
        "parameter_sets": {
            "refit_dev_val": "primary for 2025 (D1 = b); models_refit_dev_val.npz",
            "no_refit": "sensitivity; development-fitted parameters (K3_full from the frozen spec, "
                        "others from the sensitivity run); models_no_refit.npz",
        },
        "outputs_2025": "regimes.parquet and predictive_loglik.parquet include 2025 rows; "
                        "this run does not read or summarize them",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
    }, indent=2) + "\n")
    print(f"Outputs in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", default=str(ROOT / "results/hmm/frozen_spec.json"))
    parser.add_argument("--sensitivity-run", default=str(ROOT / "results/hmm/hmm_v3"))
    parser.add_argument("--output-dir", default=str(ROOT / "results/hmm/refit_v1"))
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--comparison-models", nargs="+", default=list(COMPARISON_MODELS),
                        help="candidate ids taken from --sensitivity-run")
    parser.add_argument("--allow-draft", action="store_true",
                        help="permit a draft specification (preview runs before team approval)")
    args = parser.parse_args()
    run(args.spec, args.sensitivity_run, args.output_dir, args.seeds, args.max_iter, args.tol,
        args.allow_draft, args.comparison_models)


if __name__ == "__main__":
    main()
