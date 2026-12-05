"""Check that an HMM run reaches the frozen specification's optimum.

Compares the run's parameters for the frozen candidate with those stored in
results/hmm/frozen_spec.json. Also compares the input features, transform,
feature order, development log-likelihood and development Viterbi path.
Different restarts can reach the same EM optimum. EM stops once the
log-likelihood changes by less than 1e-6, so such fits agree only to about
1e-5 in the parameters. "Same optimum" therefore means:
- parameters within 1e-4 (standardized units)
- log-likelihood within 1e-3 (the next K = 3 optimum is about 10 units lower)
- an identical development Viterbi path

Writes <run-dir>/<spec name>_check.json (e.g. frozen_spec_check.json) and
exits with an error on mismatch.
Only development rows are decoded, so no 2025 row is opened.

    python hmm/verify_frozen.py --run-dir results/hmm/hmm_v3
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
from hmm.fit_hmm import FEATURES_PATH, ROOT, TRAIN_SPLIT, load_features, load_models, prepare, sha256_file
from hmm.gaussian_hmm import HMMParams, viterbi

PARAMETER_NAMES = ("start", "transition", "means", "covariances")
PARAMETER_ATOL = 1e-4
LOGLIK_ATOL = 1e-3


def development_viterbi_agreement(spec, frozen, params) -> float:
    """Share of development dates where both parameter sets decode the same state."""
    frame = load_features(FEATURES_PATH)
    X, _ = prepare(frame, log_atm=bool(spec["transform"]["log_atm_level"]))
    X_dev = X[frame["split"].eq(TRAIN_SPLIT).to_numpy()]
    frozen_params = HMMParams(*(np.asarray(frozen[name]) for name in PARAMETER_NAMES))
    return float((viterbi(X_dev, frozen_params) == viterbi(X_dev, params)).mean())


def compare(run_dir: Path, spec_path: Path) -> dict:
    """Return a dictionary of named checks and the largest parameter differences."""
    spec = json.loads(spec_path.read_text())
    run = json.loads((run_dir / "run.json").read_text())
    candidate = spec["candidate_id"]
    params = load_models(run_dir / "models.npz")[candidate]
    frozen = spec["model"]["parameters_standardized"]
    candidates = pd.read_csv(run_dir / "candidates.csv").set_index("candidate_id")

    max_diff = {
        name: float(np.max(np.abs(np.asarray(frozen[name]) - getattr(params, name))))
        for name in PARAMETER_NAMES
    }
    loglik_diff = abs(float(candidates.loc[candidate, "train_loglik"]) - spec["training"]["train_loglik"])
    agreement = development_viterbi_agreement(spec, frozen, params)
    checks = {
        "features_sha256_equal": run["input"]["features_sha256"] == spec["input"]["features_sha256"],
        "feature_order_equal": run["feature_order"] == spec["feature_order"],
        "transform_equal": run["transform"] == spec["transform"],
        "parameters_within_tolerance": all(v <= PARAMETER_ATOL for v in max_diff.values()),
        "train_loglik_within_tolerance": loglik_diff <= LOGLIK_ATOL,
        "development_viterbi_identical": agreement == 1.0,
    }
    return {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir.resolve().relative_to(ROOT)),
        "run_id": run["run_id"],
        "frozen_spec": str(spec_path.resolve().relative_to(ROOT)),
        "frozen_spec_sha256": sha256_file(spec_path),
        "candidate_id": candidate,
        "tolerances": {"parameters": PARAMETER_ATOL, "train_loglik": LOGLIK_ATOL},
        "max_abs_parameter_difference": max_diff,
        "run_train_loglik": float(candidates.loc[candidate, "train_loglik"]),
        "frozen_train_loglik": spec["training"]["train_loglik"],
        "abs_train_loglik_difference": loglik_diff,
        "development_viterbi_agreement": agreement,
        "run_best_seed": int(candidates.loc[candidate, "best_seed"]),
        "frozen_best_seed": spec["training"]["best_seed_in_source_run"],
        "note": "Evaluation uses the frozen specification's parameters for K3_full; "
                "the run's own K3_full only confirms that the optimum is reproduced.",
        "checks": checks,
        "passed": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--spec", default=str(ROOT / "results/hmm/frozen_spec.json"))
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output = run_dir / f"{Path(args.spec).stem}_check.json"  # e.g. frozen_spec_check.json
    if output.exists():
        raise FileExistsError(f"{output} exists; checks are never overwritten.")
    result = compare(run_dir, Path(args.spec))
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["checks"], indent=2))
    print(f"passed={result['passed']} -> {output}")
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
