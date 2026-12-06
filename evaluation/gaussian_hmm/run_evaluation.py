"""Run the Gaussian HMM evaluation once into a new folder (protocol §8, Amendment 1 A1.8).

Coordinates evaluate_hmm.py and plot_results.py. The run is built in
`<output>.partial/` and renamed to `<output>/` only when every step has
succeeded, so a folder without `.partial` is always complete. Existing folders
are never overwritten.

Target split:
- `evaluation` (default): the single protocol run on 2025-01-02..2025-08-29,
  written to results/evaluation/gaussian_hmm/eval_v1/. **Held (A1.8)** until
  the regime-switching VAR(1) specification is frozen and committed. The
  runner therefore refuses it unless `--open-holdout` is passed, and also
  refuses it when the git working tree has uncommitted changes, so that the
  recorded commit identifies the exact code and protocol.
- `validation`: a dry run on 2024 with the same code path. Nothing after
  2024-12-31 is read. Output goes to
  results/evaluation/gaussian_hmm/dry_run/validation_<UTC time>/ (git-ignored)
  unless --output-dir says otherwise; an `eval_v*` name is refused. Note that
  under `refit_dev_val` the 2024 dates were part of the refit sample, so dry-run
  numbers are not out-of-sample.

    python evaluation/gaussian_hmm/run_evaluation.py --target-split validation
    python evaluation/gaussian_hmm/run_evaluation.py --open-holdout     # only after A1.8 releases 2025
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
from evaluation.gaussian_hmm.evaluate_hmm import (
    PRIMARY,
    ROOT,
    SENSITIVITY,
    TARGET_SPLITS,
    Sources,
    evaluate,
    k4_stability_table,
    load_inputs,
    relative,
    saved_runs,
    sha256_file,
    verify_saved_outputs,
)
from evaluation.gaussian_hmm.plot_results import plot_run

RESULTS = ROOT / "results/evaluation/gaussian_hmm"
OFFICIAL_OUTPUT = RESULTS / "eval_v1"
APPROVED_PROTOCOL_COMMIT = "5f4f22c8665ca458402fab3ac29b16854865a7dd"
CODE_FILES = ("evaluation/gaussian_hmm/evaluate_hmm.py", "evaluation/gaussian_hmm/plot_results.py",
              "evaluation/gaussian_hmm/run_evaluation.py", "evaluation/common/metrics.py",
              "evaluation/common/realized_vol.py", "hmm/gaussian_hmm.py", "hmm/fit_hmm.py")

FILE_DESCRIPTIONS = {
    "predictive_loglik_by_split.csv": "§5 total and per-date predictive log-likelihood per model, parameter set and split",
    "predictive_loglik_monthly.csv": "§5 per-month predictive log-likelihood in the target split",
    "predictive_loglik_daily.csv": "§5 daily one-step predictive log-likelihood, every model and window date",
    "paired_differences.csv": "§5 paired daily differences (focal minus comparator), Newey-West lag 21, block bootstrap, reading",
    "fit_criteria.csv": "S1 descriptive log-likelihood, AIC, BIC on each parameter set's fit sample",
    "regime_shares_target.csv": "S2 share of target-split dates by state (filtered real-time; smoothed/Viterbi retrospective)",
    "regime_switches_target.csv": "S2 switches and episodes in the target split",
    "regime_durations_target.csv": "S2 filtered episode lengths vs expected durations",
    "regime_feature_means_target.csv": "S2 target-split feature means by filtered state vs model and spec profiles",
    "atm_order_check_target.csv": "S2 pre-specified ATM ordering check (A1.5 order for K4)",
    "forward_rv_by_state.csv": "S3 forward 21-day RV by filtered state, full window and target split, HAC SEs",
    "forward_rv_ordering.csv": "S3 pre-specified ordering check and highest-minus-lowest contrast",
    "forward_rv_regression.csv": "S3 D4 regression coefficients with HAC SEs",
    "forward_rv_regression_tests.csv": "S3 D4 joint Wald test of the filtered state probabilities",
    "retrospective_profile.csv": "S4 state profiles (Viterbi, smoothed; filtered alongside) over the window",
    "transition_matrix.csv": "S4 transition probabilities, exit shares and Viterbi transition counts",
    "transition_checks.csv": "S4 A1.6 check for K4: exits from stress go mostly to recovery",
    "episodes_retrospective.csv": "S4 Viterbi episode list (retrospective)",
    "var1_parameters.csv": "D2 VAR(1) reference estimates per parameter set",
    "k4_stability.csv": "K4 instability (stability_v1): recurrence per state and window under A1.7",
    "k4_stability_summary.csv": "K4 instability: counted windows recurring per state",
    "spline_error_summary.csv": "S5 spline error summary, copied from the spline evaluation run",
    "dated_regimes.parquet": "Focal models' dated predictive log-likelihood and filtered/smoothed/Viterbi states",
    "forward_rv_panel.csv": "Dates with ATM level, forward and trailing realized volatility",
    "figures/": "Figures (PNG and PDF): timelines, target-split probabilities, forward RV, example surfaces, K selection",
    "run.json": "Provenance: commits, hashes, input run IDs, checks, versions",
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
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return RESULTS / "dry_run" / f"{target_split}_{stamp}"


def guard(target_split: str, output_dir: Path, open_holdout: bool, git: dict) -> None:
    """Refuse runs that would open the holdout early, overwrite, or look official when they are not."""
    if target_split not in TARGET_SPLITS:
        raise SystemExit(f"--target-split must be one of {TARGET_SPLITS}.")
    if target_split == "evaluation":
        if not open_holdout:
            raise SystemExit(
                "The 2025 evaluation run is held (protocol Amendment 1, A1.8) until the regime-switching "
                "VAR(1) specification is frozen and committed. Use --target-split validation for a dry run, "
                "or pass --open-holdout once the hold is lifted.")
        if git["dirty"]:
            raise SystemExit("Commit or remove uncommitted changes before the evaluation run, so that run.json "
                             "identifies the code: " + ", ".join(git["uncommitted_paths"][:10]))
    elif output_dir.name.startswith("eval_v"):
        raise SystemExit(f"A dry run on {target_split} must not be written to an eval_v* folder.")
    for path in (output_dir, output_dir.with_name(output_dir.name + ".partial")):
        if path.exists():
            raise SystemExit(f"{path} exists; runs are never overwritten. Choose a new --output-dir.")


def versions() -> dict:
    import matplotlib
    import pyarrow
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "pyarrow": pyarrow.__version__}


def write_readme(staging: Path, settings: dict, files: list) -> None:
    dry = settings["dry_run"]
    lines = [
        f"# Gaussian HMM evaluation: {settings['output_name']}",
        "",
        f"Produced by `evaluation/gaussian_hmm/run_evaluation.py` on {settings['created_utc'][:10]} "
        f"following [the protocol](../../../../docs/evaluation_protocol.md) §5-§8 and Amendment 1 (A1.8).",
        "",
        f"- **Target split:** {settings['target_split']} ({settings['window']['target_start']} to "
        f"{settings['window']['last_date']}); window {settings['window']['first_date']} to "
        f"{settings['window']['last_date']}. Nothing dated later was read.",
        "- **K3_full: pre-registered.** `refit_dev_val` is primary (D1 = b), `no_refit` is the sensitivity analysis.",
        "- **K4_full: exploratory** (draft spec v2 development parameters as `no_refit`; refit preview as "
        "`refit_dev_val`). It failed the A1.7 stability rule; see `k4_stability*.csv`.",
        "- Filtered results are real-time; smoothed and Viterbi results are retrospective.",
    ]
    if dry:
        lines += ["", "**DRY RUN.** Not a protocol result. Under `refit_dev_val` the 2024 dates were part of "
                      "the refit sample, so 2024 scores are in-sample for that parameter set."]
    lines += ["", "| File | Contents |", "|---|---|"]
    lines += [f"| `{name}` | {FILE_DESCRIPTIONS.get(name, '')} |" for name in files]
    (staging / "README.md").write_text("\n".join(lines) + "\n")


def run(target_split: str, output_dir: Path, open_holdout: bool = False, sources: Sources = Sources()):
    git = git_state()
    guard(target_split, output_dir, open_holdout, git)
    staging = output_dir.with_name(output_dir.name + ".partial")
    created = datetime.now(timezone.utc).isoformat()

    inputs, provenance, input_checks = load_inputs(target_split, sources)
    result = evaluate(inputs)
    saved_checks = verify_saved_outputs(inputs, result["dated"], saved_runs(inputs, sources))
    if not all(c["passed"] for c in saved_checks):
        raise RuntimeError("Recomputed dated outputs differ from the saved HMM outputs: "
                           + json.dumps([c for c in saved_checks if not c["passed"]], default=str))
    stability, stability_summary, stability_verdict = k4_stability_table(sources.stability)

    staging.mkdir(parents=True)
    tables = dict(result["tables"])
    tables["k4_stability"] = stability
    tables["k4_stability_summary"] = stability_summary
    for name, table in tables.items():
        table.to_csv(staging / f"{name}.csv", index=False)
    result["dated_regimes"].to_parquet(staging / "dated_regimes.parquet", index=False)
    result["rv_panel"].to_csv(staging / "forward_rv_panel.csv", index=False)
    spline_summary = Path(sources.spline_evaluation) / "split_summary.csv"
    spline_reference = None
    if spline_summary.exists():
        shutil.copy2(spline_summary, staging / "spline_error_summary.csv")
        spline_run = json.loads((Path(sources.spline_evaluation) / "run.json").read_text())
        spline_reference = {"path": relative(spline_summary), "sha256": sha256_file(spline_summary),
                            "run_id": spline_run["run_id"]}

    target_dates = inputs.frame.loc[inputs.frame["split"].eq(target_split), "date"]
    settings = {
        "output_name": output_dir.name, "created_utc": created, "target_split": target_split,
        "dry_run": target_split != "evaluation", "primary_model": inputs.focal[0].model,
        "window": {**provenance["window"], "target_start": str(target_dates.min().date())},
    }
    figures = plot_run(staging, sources, settings)
    files = sorted(p.name for p in staging.iterdir() if p.is_file()) + ["figures/"]
    write_readme(staging, settings, [*files, "README.md"])

    run_json = {
        "run_id": uuid4().hex,
        **{k: settings[k] for k in ("created_utc", "target_split", "dry_run", "primary_model")},
        "purpose": "Gaussian HMM evaluation, docs/evaluation_protocol.md §5-§8 with Amendment 1 A1.8.",
        "dry_run_note": ("Rehearsal on 2024 with the evaluation code path; not a protocol result. Under "
                         "refit_dev_val the 2024 dates were in the refit sample.") if settings["dry_run"] else None,
        "holdout": {"open_holdout_flag": open_holdout,
                    "rule": "A1.8: the 2025 run is held until the regime-switching VAR(1) spec is frozen"},
        "protocol": {"path": relative(sources.protocol), "sha256": sha256_file(sources.protocol),
                     "commit": git["commit"], "branch": git["branch"], "dirty": git["dirty"],
                     "uncommitted_paths": git["uncommitted_paths"],
                     "approved_protocol_spec_commit": APPROVED_PROTOCOL_COMMIT},
        "code_sha256": {f: sha256_file(ROOT / f) for f in CODE_FILES},
        "models": {
            "K3_full": {"status": "pre-registered", "spec": provenance["specs"]["K3_full"],
                        "parameter_sets": {PRIMARY: "primary (D1 = b), results/hmm/refit_v1/models_refit_dev_val.npz",
                                           SENSITIVITY: "sensitivity (D1 = a), results/hmm/refit_v1/models_no_refit.npz"}},
            "K4_full": {"status": "exploratory (A1.8)", "spec": provenance["specs"]["K4_full"],
                        "parameter_sets": {SENSITIVITY: "development parameters of the draft spec v2",
                                           PRIMARY: "further exploratory view: results/hmm/refit_v2_preview full refit"},
                        "stability": {"source": relative(sources.stability), **stability_verdict}},
            "comparisons": {"K1_full": "required baseline", "K2_full": "sensitivity (D3)",
                            "K5_full": "sensitivity (D3)",
                            "source": "results/hmm/refit_v1 (development fits from results/hmm/hmm_v3)"},
            "VAR1": {"status": "reference (D2)", "estimation": "least squares on consecutive pairs of standardized "
                     "features within the fit splits; pairs touching a missing date excluded; Sigma = conditional MLE",
                     "fit_samples": {PRIMARY: "development + validation", SENSITIVITY: "development"},
                     "predictive": "one-step; two-step after a missing date; stationary density on the first date"},
        },
        "decision_D1": {"primary": PRIMARY, "sensitivity": SENSITIVITY},
        "input_runs": provenance["runs"],
        "input_files_sha256": provenance["files"],
        "window": settings["window"],
        "checks": {"inputs": input_checks, "saved_outputs": saved_checks},
        "methods": {"newey_west_lag": 21, "bootstrap": "moving blocks of 21 days, 4000 replications, seed 6416",
                    "reading": "|mean d| < 1 SE none; 1-2 SE weak; > 2 SE clear (Newey-West SE)",
                    "forward_rv": "sqrt(252) * sd(log returns t+1..t+21), ddof 1; complete windows only",
                    "hac_regressions": "Bartlett lag 21 on the trading-date grid"},
        "spline_evaluation": spline_reference,
        "figures": figures,
        "versions": versions(),
    }
    (staging / "run.json").write_text(json.dumps(run_json, indent=2, default=str) + "\n")
    staging.rename(output_dir)
    return output_dir, tables


def print_headline(tables: dict, target_split: str) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    by_split = tables["predictive_loglik_by_split"]
    print(f"\nPredictive log-likelihood per date, {target_split}:")
    print(by_split[by_split["target_split"]].pivot(index="model", columns="parameter_set",
                                                   values="mean_per_date").round(3).to_string())
    paired = tables["paired_differences"]
    print(f"\nPaired differences ({target_split}):")
    print(paired[["model", "comparator", "parameter_set", "n_dates", "mean_difference", "newey_west_se",
                  "bootstrap_se", "reading"]].round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-split", default="evaluation", choices=TARGET_SPLITS)
    parser.add_argument("--output-dir", default=None,
                        help="new folder (default: eval_v1 for evaluation, dry_run/<split>_<time>/ otherwise)")
    parser.add_argument("--open-holdout", action="store_true",
                        help="required for the evaluation split; use only once A1.8 lifts the hold")
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else default_output(args.target_split)
    output_dir, tables = run(args.target_split, output_dir, args.open_holdout)
    print_headline(tables, args.target_split)
    print(f"\nOutputs in {relative(output_dir)}")


if __name__ == "__main__":
    main()
