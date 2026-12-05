"""Write the HMM specification for the chosen candidate, with provenance.

Copies one candidate's development-fitted parameters out of an existing HMM run
into a self-contained JSON specification. Records the input and artifact hashes,
the transformation, state names, training and restart evidence, and the
selection rationale. Before writing, it recomputes the development
log-likelihood from the stored parameters and checks it against the run's
record. No model is refitted and no 2025 observation is read.

    python hmm/freeze_model.py --candidate K3_full \
        --state-names calm elevated_flat_smile stressed_steep_skew \
        --output results/hmm/frozen_spec_draft.json

The default status is `draft_for_team_review`. After the team approves, rerun
with `--status frozen`, `--output results/hmm/frozen_spec.json`, the D1
decision (`--parameters-for-2025`) and `--approved-by`. Existing files are
never overwritten.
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
from hmm.fit_hmm import (
    FEATURES_PATH,
    ROOT,
    TRAIN_SPLIT,
    expected_durations,
    load_features,
    load_models,
    prepare,
    sha256_file,
)
from hmm.gaussian_hmm import log_likelihood, n_free_parameters

LOGLIK_TOLERANCE = 1e-6

# Decision D1 in docs/evaluation_protocol.md: which parameters score 2025.
PARAMETER_POLICIES = {
    "pending": {
        "primary": "PENDING team decision D1 (no refit vs refit on development + validation)",
    },
    "refit_dev_val": {
        "primary": "refit on development + validation (2015-09 to 2024-12)",
        "sensitivity": "no refit: development-fitted parameters in this specification",
        "refit_procedure": {
            "fixed": ["n_states", "covariance_type", "feature_order", "log_atm_level",
                      "standardization (development mean/sd, unchanged)"],
            "data": "development + validation dates; 2017-08-17 kept with emission likelihood 1",
            "initialization": "filled from the source run's initializations (see policy_record)",
            "state_matching": "Hungarian matching of refit state means to frozen state means; "
                              "report the adjusted Rand index between frozen and refit Viterbi paths "
                              "over development + validation",
            "comparison_models": "K1, K2 and K5 (from the sensitivity run) are refit on the same dates with the same "
                                 "procedure, warm-starting from their own development fits; VAR(1) is "
                                 "re-estimated on the same dates",
        },
    },
    "no_refit": {
        "primary": "no refit: development-fitted parameters in this specification",
        "sensitivity": "refit on development + validation as described in docs/evaluation_protocol.md section 4",
    },
}


def relative(path: Path) -> str:
    """Repository-relative path for provenance fields."""
    return str(Path(path).resolve().relative_to(ROOT))


def feature_unit_means(params, scaler, log_atm):
    """Map standardized state means back to feature units (geometric mean ATM)."""
    raw = params.means * np.array(scaler["std"]) + np.array(scaler["mean"])
    if log_atm:
        raw[:, 0] = np.exp(raw[:, 0])
    return raw


def restart_evidence(checks_dir: Path, candidate_id: str) -> dict:
    """Summarize the development-only restart study for this candidate."""
    stability = pd.read_csv(checks_dir / "seed_stability.csv").set_index("candidate_id")
    if candidate_id not in stability.index:
        return {"available": False}
    row = stability.loc[candidate_id]
    return {
        "available": True,
        "checks_dir": relative(checks_dir),
        "checks_run_json_sha256": sha256_file(checks_dir / "run.json"),
        "restarts": int(row["seeds"]),
        "share_reaching_best_optimum": float(row["share_reaching_best"]),
        "distinct_optima": int(row["distinct_optima"]),
        "saved_parameters_are_best_of_restarts": bool(
            abs(row["saved_model_loglik"] - row["best_seed_loglik"]) < 1e-3
        ),
        "best_of_restarts_loglik": float(row["best_seed_loglik"]),
        "share_reaching_best_by_strategy": {
            column.removeprefix("share_reaching_best_"): float(row[column])
            for column in stability.columns
            if column.startswith("share_reaching_best_") and pd.notna(row[column])
        },
    }


def describe_initializations(training: dict) -> str:
    """Human-readable list of the source run's initializations."""
    seeds = training["seeds"]
    parts = []
    for strategy in training.get("init_strategies", ["kmeans++"]):
        if strategy == "atm_quantile":
            parts.append("atm_quantile (deterministic)")
        else:
            parts.append(f"{strategy} seeds {seeds[0]}-{seeds[-1]}")
    return ", ".join(parts)


def policy_record(policy: str, training: dict) -> dict:
    """D1 record; the refit initialization mirrors the source run's initializations."""
    record = json.loads(json.dumps(PARAMETER_POLICIES[policy]))
    if "refit_procedure" in record:
        record["refit_procedure"]["initialization"] = (
            "warm start from these frozen parameters plus " + describe_initializations(training)
            + "; keep the highest development + validation log-likelihood"
        )
    return record


def model_check_limitations(checks_dir: Path, candidate_id: str, restart: dict) -> list:
    """Limitations stated from the development checks for this candidate."""
    residuals = pd.read_csv(checks_dir / "pseudo_residuals.csv")
    mine = residuals[residuals["candidate_id"].eq(candidate_id)]
    notes = []
    if len(mine):
        notes.append(
            "Within-regime serial correlation is not modelled (pseudo-residual lag-1 ACF "
            f"{mine['acf_lag1'].min():.2f}-{mine['acf_lag1'].max():.2f})."
        )
        term = mine.loc[mine["feature"].eq("term_structure")].iloc[0]
        notes.append(
            f"Term-slope pseudo-residuals: skew {term['skew']:.2f}, excess kurtosis {term['excess_kurtosis']:.2f}."
        )
    if restart.get("available"):
        notes.append(
            f"EM reaches this optimum from {restart['share_reaching_best_optimum']:.0%} of the "
            f"{restart['restarts']} development restarts; any refit needs the same broad initialization."
        )
    notes.append("State labels are descriptive; associations with returns or realized volatility are not causal.")
    return notes


DEFAULT_CANDIDATE_RANGE = "K = 2-4 primary (full covariance); K = 5 sensitivity"
DEFAULT_RATIONALE = None


def build_spec(run_dir, candidate_id, state_names, checks_dir, status, policy="pending", approved_by=None,
               selection_dir=None, candidate_range=DEFAULT_CANDIDATE_RANGE, rationale=DEFAULT_RATIONALE):
    run_dir = Path(run_dir)
    checks_dir = Path(checks_dir)
    run = json.loads((run_dir / "run.json").read_text())
    candidates = pd.read_csv(run_dir / "candidates.csv").set_index("candidate_id")
    if candidate_id not in candidates.index:
        raise KeyError(f"{candidate_id} is not in {run_dir}/candidates.csv")
    row = candidates.loc[candidate_id]
    params = load_models(run_dir / "models.npz")[candidate_id]
    K = params.n_states
    if len(state_names) != K:
        raise ValueError(f"{candidate_id} has {K} states but {len(state_names)} names were given.")

    if sha256_file(FEATURES_PATH) != run["input"]["features_sha256"]:
        raise ValueError("Feature table differs from the one used by the source HMM run.")
    log_atm = bool(run["transform"]["log_atm_level"])
    frame = load_features(FEATURES_PATH)
    X, scaler = prepare(frame, log_atm=log_atm)
    if not np.allclose(scaler["mean"], run["transform"]["standardization"]["mean"]) or not np.allclose(
        scaler["std"], run["transform"]["standardization"]["std"]
    ):
        raise ValueError("Recomputed development scaler differs from the source run.")
    dev = frame["split"].eq(TRAIN_SPLIT).to_numpy()
    dev_ll = log_likelihood(X[dev], params)
    if abs(dev_ll - row["train_loglik"]) > LOGLIK_TOLERANCE:
        raise ValueError(f"Development log-likelihood {dev_ll} does not match {row['train_loglik']}.")

    covariance_type = str(row["covariance_type"])
    raw_means = feature_unit_means(params, scaler, log_atm)
    durations = expected_durations(np.diag(params.transition))
    selection_dir = Path(selection_dir) if selection_dir else run_dir
    selection_run = json.loads((selection_dir / "run.json").read_text())
    if selection_run["transform"] != run["transform"]:
        raise ValueError("Selection run and source run use different transforms.")
    auto_selected = selection_run["selection"]["selected"]
    restart = restart_evidence(checks_dir, candidate_id)
    best_val = pd.read_csv(selection_dir / "candidates.csv")["validation_loglik_per_date"].max()

    return {
        "status": status,
        "schema_version": 2,
        "candidate_id": candidate_id,
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": {
            "run_dir": relative(run_dir),
            "run_id": run["run_id"],
            "run_json_sha256": sha256_file(run_dir / "run.json"),
            "models_npz_sha256": sha256_file(run_dir / "models.npz"),
            "candidates_csv_sha256": sha256_file(run_dir / "candidates.csv"),
        },
        "input": run["input"],
        "feature_order": run["feature_order"],
        "transform": run["transform"],
        "missing_dates": run["missing_dates"],
        "time_index": run["time_index"],
        "model": {
            "family": "Gaussian-emission HMM, first-order Markov chain",
            "n_states": K,
            "covariance_type": covariance_type,
            "n_free_parameters": n_free_parameters(K, params.n_features, covariance_type),
            "state_order": "ascending mean log ATM level (state 0 = lowest)",
            "state_names": list(state_names),
            "parameters_standardized": {
                "start": params.start.tolist(),
                "transition": params.transition.tolist(),
                "means": params.means.tolist(),
                "covariances": params.covariances.tolist(),
            },
            "state_means_feature_units": [
                {"state": k, "name": state_names[k], **dict(zip(run["feature_order"], raw_means[k].tolist()))}
                for k in range(K)
            ],
            "expected_duration_days": durations.tolist(),
        },
        "training": {
            "split": TRAIN_SPLIT,
            "n_observations": int(row["n_train_obs"]),
            "train_loglik": float(row["train_loglik"]),
            "train_loglik_recomputed": dev_ll,
            "restarts_in_source_run": int(row["seeds_tried"]),
            "best_seed_in_source_run": int(row["best_seed"]),
            "converged": bool(row["converged"]),
            "n_iterations": int(row["n_iterations"]),
            "settings": run["training"],
            "restart_study": restart,
        },
        "selection": {
            "rule": "Pragmatic order selection (Pohle et al. 2017, JABES 22:270-293); see hmm/README.md#references.",
            "candidate_range_considered": candidate_range,
            "rationale": rationale,
            "evidence": [
                f"{relative(checks_dir)}/README.md: development-only criteria, pseudo-residuals, restart stability, state profiles, nesting",
                f"{relative(selection_dir)}/candidates.csv: 2024 validation predictive log-likelihood per candidate",
            ],
            "automatic_rule_result": {
                "run": relative(selection_dir),
                "rule": selection_run["selection"].get("split", "validation") + " predictive log-likelihood maximum",
                "selected": auto_selected,
                "status": ("agrees with the chosen candidate" if auto_selected == candidate_id else
                           "not adopted; information criteria and validation likelihood favour more states "
                           "under within-regime serial correlation (see evidence)"),
            },
            "validation_loglik_per_date": float(row["validation_loglik_per_date"]),
            "best_validation_loglik_per_date_in_selection_run": float(best_val),
            "uses_2025": False,
        },
        "evaluation_policy": {
            "protocol": "docs/evaluation_protocol.md",
            "decision_D1": policy,
            "parameters_for_2025": policy_record(policy, run["training"]),
        },
        "approval": {
            "approved_by": approved_by,
            "date_utc": datetime.now(timezone.utc).date().isoformat() if status == "frozen" else None,
        },
        "limitations": model_check_limitations(checks_dir, candidate_id, restart),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", default=str(ROOT / "results/hmm/hmm_v2"))
    parser.add_argument("--candidate", default="K3_full")
    parser.add_argument("--state-names", nargs="+",
                        default=["calm", "elevated_flat_smile", "stressed_steep_skew"])
    parser.add_argument("--checks-dir", default=str(ROOT / "results/hmm/k_checks_v1"))
    parser.add_argument("--status", default="draft_for_team_review",
                        choices=["draft_for_team_review", "frozen"])
    parser.add_argument("--output", default=str(ROOT / "results/hmm/frozen_spec_draft.json"))
    parser.add_argument("--parameters-for-2025", default="pending", choices=sorted(PARAMETER_POLICIES),
                        help="decision D1 in docs/evaluation_protocol.md")
    parser.add_argument("--approved-by", default=None)
    parser.add_argument("--selection-run", default=None,
                        help="multi-candidate run whose 2024 scores and automatic rule are recorded (default: --run-dir)")
    parser.add_argument("--candidate-range", default=DEFAULT_CANDIDATE_RANGE)
    parser.add_argument("--rationale", default=DEFAULT_RATIONALE, help="one-paragraph reason for the choice")
    args = parser.parse_args()

    if args.status == "frozen" and (args.parameters_for_2025 == "pending" or not args.approved_by):
        raise ValueError("A frozen specification needs --parameters-for-2025 (D1) and --approved-by.")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"{output} exists; specifications are never overwritten.")
    spec = build_spec(args.run_dir, args.candidate, args.state_names, args.checks_dir, args.status,
                      args.parameters_for_2025, args.approved_by, args.selection_run,
                      args.candidate_range, args.rationale)
    output.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"Wrote {output} ({spec['status']}, {spec['candidate_id']})")


if __name__ == "__main__":
    main()
