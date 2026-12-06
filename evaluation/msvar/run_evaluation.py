"""Run the MS-VAR evaluation once into a new folder (docs/evaluation_protocol_msvar.md §6, Phase 7).

The run is built in `<output>.partial/` and renamed only when every step
succeeds. Existing folders are never overwritten.

Target split:
- `evaluation` (default): the single protocol run on 2025, written to
  results/evaluation/msvar/eval_v1/. It is refused unless `--open-holdout` is
  passed (Phase 7 needs the team's go-ahead, together with the Gaussian HMM
  run) and the git tree is clean, so run.json identifies the exact code and
  protocol.
- `validation`: a dry run on 2024. No row after 2024-12-31 is read. It is
  written to results/evaluation/msvar/dry_run/validation_<UTC>/ (git-ignored);
  `eval_v*` names are refused. Under `update` and `full_refit`, 2024 was part of
  the fit sample, so those dry-run numbers are not out-of-sample.

    python evaluation/msvar/run_evaluation.py --target-split validation
    python evaluation/msvar/run_evaluation.py --open-holdout     # Phase 7 only
"""

import argparse
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.msvar.evaluate_msvar import (
    PARAMETER_SETS,
    PRIMARY,
    REFIT_DIR,
    ROOT,
    SPEC_PATH,
    TARGET_SPLITS,
    evaluate,
    load_inputs,
)
from evaluation.msvar.plot_results import plot_run
from hmm.fit_hmm import sha256_file

RESULTS = ROOT / "results/evaluation/msvar"
OFFICIAL_OUTPUT = RESULTS / "eval_v1"
CODE_FILES = ("evaluation/msvar/evaluate_msvar.py", "evaluation/msvar/plot_results.py",
              "evaluation/msvar/run_evaluation.py", "evaluation/common/metrics.py",
              "evaluation/common/realized_vol.py", "msvar/model.py", "hmm/gaussian_hmm.py")
CSV_TABLES = ("predictive_loglik_by_split", "predictive_loglik_monthly", "paired_differences",
              "regime_shares_target", "regime_durations_target", "regime_feature_means_target",
              "forward_rv_by_state", "retrospective_profile", "episodes_retrospective")
DESCRIPTIONS = {
    "predictive_loglik_by_split.csv": "§6 total and per-date one-step predictive log-likelihood per model, parameter set, split",
    "predictive_loglik_monthly.csv": "§6 per-month predictive log-likelihood in the target split",
    "paired_differences.csv": "§6 K3 - VAR(1) per parameter set (primary: no_refit), refit effects; Newey-West lag 21, block bootstrap, reading",
    "regime_shares_target.csv": "Filtered (real-time) regime shares in the target split vs development",
    "regime_durations_target.csv": "Filtered episodes and switches vs expected durations",
    "regime_feature_means_target.csv": "Feature means and mean |daily change of log ATM| by filtered state vs development profiles",
    "forward_rv_by_state.csv": "Forward 21-day realized volatility by filtered state (prospective), HAC SEs",
    "retrospective_profile.csv": "Viterbi profiles over the window (retrospective)",
    "transition_matrix.csv": "Primary K3 transition probabilities",
    "episodes_retrospective.csv": "Viterbi episodes over the window (retrospective)",
    "dated_regimes.parquet": "Per date, model and parameter set: predictive log-likelihood, filtered/smoothed/Viterbi states",
    "figures/": "Timeline, target-split probabilities, forward RV by state, cumulative K3 - VAR(1) log-likelihood",
}


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        status = git("status", "--porcelain")
        return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(status), "uncommitted_paths": [line[3:] for line in status.splitlines()]}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "branch": None, "dirty": None, "uncommitted_paths": []}


def default_output(target_split: str) -> Path:
    if target_split == "evaluation":
        return OFFICIAL_OUTPUT
    return RESULTS / "dry_run" / f"{target_split}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def guard(target_split: str, output_dir: Path, open_holdout: bool, git: dict) -> None:
    """Refuse runs that would open 2025 early, overwrite, or look official when they are not."""
    if target_split not in TARGET_SPLITS:
        raise SystemExit(f"--target-split must be one of {TARGET_SPLITS}.")
    if target_split == "evaluation":
        if not open_holdout:
            raise SystemExit("The 2025 evaluation is Phase 7 of docs/evaluation_protocol_msvar.md and needs the team's "
                             "go-ahead (run together with the Gaussian HMM). Use --target-split validation for a dry "
                             "run, or pass --open-holdout once approved.")
        if git["dirty"]:
            raise SystemExit("Commit or remove uncommitted changes before the evaluation run: "
                             + ", ".join(git["uncommitted_paths"][:10]))
    elif output_dir.name.startswith("eval_v"):
        raise SystemExit(f"A dry run on {target_split} must not be written to an eval_v* folder.")
    for path in (output_dir, output_dir.with_name(output_dir.name + ".partial")):
        if path.exists():
            raise SystemExit(f"{path} exists; runs are never overwritten.")


def versions() -> dict:
    import matplotlib
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}


def write_outputs(staging: Path, tables: dict) -> list:
    for name in CSV_TABLES:
        tables[name].to_csv(staging / f"{name}.csv", index=False)
    tables["transition_matrix"].to_csv(staging / "transition_matrix.csv")
    tables["dated"].to_parquet(staging / "dated_regimes.parquet", index=False)
    return sorted(p.name for p in staging.iterdir())


def write_readme(staging: Path, settings: dict, paired: pd.DataFrame) -> None:
    primary = paired[paired["role"].eq("primary")].iloc[0]
    lines = [f"# MS-VAR evaluation: {settings['target_split']}", "",
             f"- Target split: **{settings['target_split']}** ({settings['period'][0]} to {settings['period'][1]})",
             f"- Frozen spec: `{settings['spec']}` (SHA-256 `{settings['spec_sha256']}`)",
             f"- Commit: `{settings['git']['commit']}` (dirty: {settings['git']['dirty']})", "",
             "## Primary comparison (no_refit): MS-VAR K3 minus VAR(1)", "",
             f"Mean daily difference {primary['mean_difference']:.3f}, Newey-West SE {primary['newey_west_se']:.3f}, "
             f"ratio {primary['ratio']:.2f}, bootstrap SE {primary['bootstrap_se']:.3f}: **{primary['reading']}**.", "",
             "## Files", ""]
    lines += [f"- `{name}`: {desc}" for name, desc in DESCRIPTIONS.items()]
    if settings["target_split"] == "validation":
        lines += ["", "This is a dry run. 2024 was part of the fit sample for `update` and `full_refit`."]
    (staging / "README.md").write_text("\n".join(lines) + "\n")


def run(target_split: str, output_dir: Path | None, open_holdout: bool) -> Path:
    git = git_state()
    output_dir = Path(output_dir) if output_dir else default_output(target_split)
    guard(target_split, output_dir, open_holdout, git)
    inputs = load_inputs(target_split)
    staging = output_dir.with_name(output_dir.name + ".partial")
    staging.mkdir(parents=True)
    try:
        tables = evaluate(inputs)
        files = write_outputs(staging, tables)
        plot_run(inputs, tables, staging / "figures")
        target_dates = inputs.frame.loc[inputs.frame["split"].eq(target_split), "date"]
        settings = {
            "run_id": uuid4().hex, "created_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": "docs/evaluation_protocol_msvar.md", "target_split": target_split,
            "period": [str(target_dates.min().date()), str(target_dates.max().date())],
            "window_last_date": str(inputs.frame["date"].max().date()),
            "spec": str(SPEC_PATH.relative_to(ROOT)), "spec_sha256": inputs.spec_sha256,
            "refit_dir": str(REFIT_DIR.relative_to(ROOT)), "refit_run_created": inputs.refit_run["created_utc"],
            "parameter_sets": {label: ("primary" if label == PRIMARY else "sensitivity") for label in PARAMETER_SETS},
            "git": git, "code_sha256": {f: sha256_file(ROOT / f) for f in CODE_FILES},
            "files": files + ["figures/"], "versions": versions(),
        }
        write_readme(staging, settings, tables["paired_differences"])
        (staging / "run.json").write_text(json.dumps(settings, indent=2) + "\n")
    except BaseException:
        print(f"Run failed; partial output left in {staging} for inspection.")
        raise
    shutil.move(str(staging), str(output_dir))
    print(f"Outputs in {output_dir}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-split", default="evaluation", choices=TARGET_SPLITS)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--open-holdout", action="store_true", help="required for the 2025 run (Phase 7)")
    args = parser.parse_args()
    run(args.target_split, args.output_dir, args.open_holdout)


if __name__ == "__main__":
    main()
