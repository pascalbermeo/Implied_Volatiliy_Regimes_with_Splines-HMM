"""Evaluate the frozen spline surfaces on held-out option observations (protocol S5).

Reads the saved scoring predictions (`model_role = score`) of the full spline
study, one month at a time, from the files listed in
results/splines/full_study_v1/prediction_manifest.json. Each monthly file is
checked against the SHA-256 recorded in its monthly run.json, which is itself
checked against the manifest. Nothing is refitted.

Metrics are surface-reconstruction errors (predicted minus observed IV), never
mixed with HMM likelihoods:
- pooled RMSE and MAE (options weighted equally);
- mean daily RMSE and MAE (dates weighted equally);
- RMSE for maturities of 7-30 days ("short");
- RMSE on locally supported coordinates;
- the constant daily-IV baseline (the scoring fit's training mean IV per date).

Breakdowns: by split, and by split x maturity bucket x moneyness bucket, with
the bucket edges of the spline stage (splines/review_pilots.py).

The recomputed split metrics must equal the published
results/splines/full_study_v1/split_metrics.csv; the run fails otherwise.
The 2025 errors were published by the spline stage after its settings were
frozen, so this evaluation may run before the regime models' holdout runs.

    python evaluation/splines/evaluate_splines.py
    python evaluation/splines/evaluate_splines.py --output-dir results/evaluation/splines/eval_v2

Outputs (results/evaluation/splines/<run>/), errors in volatility points
(decimal IV x 100) unless a column name ends in `_decimal`:
- split_summary.csv: S5 headline table by split;
- split_metrics_recomputed.csv: the published columns, recomputed (decimal IV);
- published_comparison.csv: recomputed vs published, metric by metric;
- errors_by_maturity.csv, errors_by_moneyness.csv, errors_by_bucket.csv;
- monthly_errors.csv;
- run.json: commit, input hashes, versions.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from splines.review_pilots import MATURITY_LABELS, MONEYNESS_LABELS, prepare_errors

ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = ROOT / "results/splines/full_study_v1"
DEFAULT_OUTPUT = ROOT / "results/evaluation/splines/eval_v1"
SPLITS = ("development", "validation", "evaluation")
SHORT_MATURITY_YEARS = 30 / 365 + 1e-12  # same threshold as splines/run_full_study.py
VOL_POINTS = 100.0
COLUMNS = ["date", "split", "log_moneyness", "maturity_years", "implied_volatility",
           "predicted_iv", "training_mean_iv", "locally_supported", "model_role"]
# Published columns compared exactly (relative tolerance for summation order).
COMPARED = ("n_dates", "n_score_ok", "n_heldout", "pooled_rmse", "pooled_mae", "mean_daily_rmse",
            "mean_daily_mae", "constant_baseline_rmse", "supported_rmse", "n_supported",
            "short_rmse", "n_short", "n_nonpositive_predictions")
RTOL = 1e-10


def sha256_file(path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def shown(path) -> str:
    """Path relative to the repository when possible (for messages and run.json)."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def git_commit() -> dict:
    """HEAD commit and whether tracked files differ from it."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def monthly_files(study_dir: Path):
    """(month entry, prediction path, prediction sha256) for every manifest month, verified."""
    manifest = json.loads((study_dir / "prediction_manifest.json").read_text())
    for entry in sorted(manifest["months"], key=lambda e: e["month"]):
        predictions = study_dir / entry["predictions"]
        run_path = predictions.parent / "run.json"
        if sha256_file(run_path) != entry["monthly_run_sha256"]:
            raise ValueError(f"{run_path} does not match the prediction manifest.")
        expected = json.loads(run_path.read_text())["artifacts"]["heldout_predictions.parquet"]
        actual = sha256_file(predictions)
        if actual != expected:
            raise ValueError(f"{predictions} does not match its monthly run.json.")
        yield entry, predictions, actual


def load_month(path: Path, split: str) -> pd.DataFrame:
    """Scoring predictions for one month with errors and diagnostic buckets."""
    frame = pd.read_parquet(path, columns=COLUMNS)
    if not frame["model_role"].eq("score").all():
        raise ValueError(f"{path} contains predictions that are not model_role = score.")
    if not frame["split"].eq(split).all():
        raise ValueError(f"{path} rows do not all belong to split {split!r}.")
    errors = prepare_errors(frame)
    errors["short"] = errors["maturity_years"].le(SHORT_MATURITY_YEARS)
    return errors


def sufficient_statistics(errors: pd.DataFrame, keys) -> pd.DataFrame:
    """Sums that aggregate exactly across months: counts, squared and absolute errors."""
    frame = errors.assign(
        n=1,
        supported_sq=errors["squared_error"].where(errors["locally_supported"], 0.0),
        supported_n=errors["locally_supported"].astype(int),
        short_sq=errors["squared_error"].where(errors["short"], 0.0),
        short_n=errors["short"].astype(int),
        nonpositive=errors["predicted_iv"].le(0).astype(int),
    )
    sums = ["n", "squared_error", "absolute_error", "error", "baseline_squared_error",
            "supported_sq", "supported_n", "short_sq", "short_n", "nonpositive"]
    return frame.groupby(list(keys), observed=True)[sums].sum().reset_index()


def daily_errors(errors: pd.DataFrame) -> pd.DataFrame:
    """Per-date held-out RMSE and MAE (the quantities averaged for mean daily errors)."""
    daily = errors.groupby(["split", "date"], observed=True).agg(
        n=("error", "size"), mse=("squared_error", "mean"), mae=("absolute_error", "mean"))
    daily["rmse"] = np.sqrt(daily.pop("mse"))
    return daily.reset_index()


def finish(stats: pd.DataFrame, keys) -> pd.DataFrame:
    """Turn summed statistics into errors in decimal IV."""
    g = stats.groupby(list(keys), observed=True).sum(numeric_only=True)
    out = pd.DataFrame(index=g.index)
    out["n_heldout"] = g["n"].astype(int)
    out["rmse"] = np.sqrt(g["squared_error"] / g["n"])
    out["mae"] = g["absolute_error"] / g["n"]
    out["bias"] = g["error"] / g["n"]
    out["constant_baseline_rmse"] = np.sqrt(g["baseline_squared_error"] / g["n"])
    out["n_supported"] = g["supported_n"].astype(int)
    out["supported_rmse"] = np.sqrt(g["supported_sq"] / g["supported_n"].where(g["supported_n"] > 0))
    out["n_short"] = g["short_n"].astype(int)
    out["short_rmse"] = np.sqrt(g["short_sq"] / g["short_n"].where(g["short_n"] > 0))
    out["n_nonpositive_predictions"] = g["nonpositive"].astype(int)
    return out.reset_index()


def split_metrics(stats: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Split-level metrics with the published column names (decimal IV)."""
    pooled = finish(stats, ["split"]).set_index("split")
    by_date = daily.groupby("split").agg(n_score_ok=("date", "nunique"),
                                         mean_daily_rmse=("rmse", "mean"),
                                         mean_daily_mae=("mae", "mean"))
    out = pd.DataFrame({
        "n_score_ok": by_date["n_score_ok"],
        "n_heldout": pooled["n_heldout"],
        "pooled_rmse": pooled["rmse"],
        "pooled_mae": pooled["mae"],
        "pooled_bias": pooled["bias"],
        "mean_daily_rmse": by_date["mean_daily_rmse"],
        "mean_daily_mae": by_date["mean_daily_mae"],
        "constant_baseline_rmse": pooled["constant_baseline_rmse"],
        "supported_rmse": pooled["supported_rmse"],
        "n_supported": pooled["n_supported"],
        "short_rmse": pooled["short_rmse"],
        "n_short": pooled["n_short"],
        "n_nonpositive_predictions": pooled["n_nonpositive_predictions"],
    })
    out.index.name = "split"
    return out.reindex([s for s in SPLITS if s in out.index]).reset_index()


def compare_with_published(recomputed: pd.DataFrame, published: pd.DataFrame) -> pd.DataFrame:
    """Metric-by-metric comparison; `match` uses exact equality for counts, rtol for errors."""
    rows = []
    pub = published.set_index("split")
    rec = recomputed.set_index("split")
    for split in pub.index:
        for metric in COMPARED:
            p = pub.at[split, metric]
            r = rec.at[split, metric] if split in rec.index else np.nan
            if metric.startswith("n_"):
                match = bool(int(p) == int(r))
            else:
                match = bool(np.isclose(r, p, rtol=RTOL, atol=0.0))
            rows.append({"split": split, "metric": metric, "published": p, "recomputed": r,
                         "abs_difference": abs(float(r) - float(p)), "match": match})
    return pd.DataFrame(rows)


def to_vol_points(frame: pd.DataFrame) -> pd.DataFrame:
    """Express every error column in volatility points (decimal IV x 100)."""
    out = frame.copy()
    for column in out.columns:
        if column.endswith(("rmse", "mae", "bias")):
            out[column] = out[column] * VOL_POINTS
    return out


def headline(metrics: pd.DataFrame) -> pd.DataFrame:
    """S5 headline table in volatility points."""
    table = to_vol_points(metrics)[["split", "n_score_ok", "n_heldout", "pooled_rmse", "pooled_mae",
                                    "mean_daily_rmse", "short_rmse", "supported_rmse",
                                    "constant_baseline_rmse", "pooled_bias"]]
    table = table.rename(columns={"n_score_ok": "n_dates", "short_rmse": "rmse_7_30d"})
    table.insert(1, "assessment", table["split"].map({
        "development": "development (used to select spline settings)",
        "validation": "validation (2024)",
        "evaluation": "final assessment (2025, frozen settings)",
    }))
    table["units"] = "volatility points"
    table["model"] = "frozen spline surface (score fits)"
    table["inference"] = "same-date held-out reconstruction"
    return table


def bucket_table(stats: pd.DataFrame, keys) -> pd.DataFrame:
    """Bucket errors in volatility points, buckets in the spline stage's order."""
    table = to_vol_points(finish(stats, keys)).drop(columns=["n_short", "short_rmse"])
    if "maturity_bucket" in keys:
        table["maturity_bucket"] = pd.Categorical(table["maturity_bucket"], MATURITY_LABELS, ordered=True)
    if "moneyness_bucket" in keys:
        table["moneyness_bucket"] = pd.Categorical(table["moneyness_bucket"], MONEYNESS_LABELS, ordered=True)
    table["split"] = pd.Categorical(table["split"], SPLITS, ordered=True)
    table = table.sort_values(list(keys)).reset_index(drop=True)
    table["units"] = "volatility points"
    return table


def evaluate(study_dir: Path = STUDY_DIR, progress=print):
    """Stream all months; return tables and the input hashes used."""
    stats_split, stats_bucket, stats_month, daily, hashes = [], [], [], [], {}
    for entry, path, digest in monthly_files(study_dir):
        errors = load_month(path, entry["split"])
        errors["month"] = entry["month"]
        stats_split.append(sufficient_statistics(errors, ["split"]))
        stats_bucket.append(sufficient_statistics(errors, ["split", "maturity_bucket", "moneyness_bucket"]))
        stats_month.append(sufficient_statistics(errors, ["split", "month"]))
        daily.append(daily_errors(errors))
        hashes[shown(path)] = digest
        progress(f"  {entry['month']} {entry['split']:11s} {len(errors):7d} held-out predictions")
    stats_split = pd.concat(stats_split, ignore_index=True)
    stats_bucket = pd.concat(stats_bucket, ignore_index=True)
    stats_month = pd.concat(stats_month, ignore_index=True)
    daily = pd.concat(daily, ignore_index=True)

    metrics = split_metrics(stats_split, daily)
    tables = {
        "split_metrics_recomputed": metrics,
        "split_summary": headline(metrics),
        "errors_by_maturity": bucket_table(stats_bucket, ["split", "maturity_bucket"]),
        "errors_by_moneyness": bucket_table(stats_bucket, ["split", "moneyness_bucket"]),
        "errors_by_bucket": bucket_table(stats_bucket, ["split", "maturity_bucket", "moneyness_bucket"]),
        "monthly_errors": to_vol_points(finish(stats_month, ["split", "month"])),
    }
    return tables, hashes


def run(study_dir=STUDY_DIR, output_dir=DEFAULT_OUTPUT):
    study_dir, output_dir = Path(study_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; runs are never overwritten. Choose a new --output-dir.")
    published_path = study_dir / "split_metrics.csv"
    published = pd.read_csv(published_path)

    print(f"Streaming scoring predictions from {shown(study_dir)}")
    tables, prediction_hashes = evaluate(study_dir)
    # n_dates in the published table counts calendar dates; every date has a scoring fit.
    tables["split_metrics_recomputed"].insert(1, "n_dates", tables["split_metrics_recomputed"]["n_score_ok"])
    comparison = compare_with_published(tables["split_metrics_recomputed"], published)
    tables["published_comparison"] = comparison
    if not comparison["match"].all():
        print(comparison.loc[~comparison["match"]].to_string(index=False))
        raise ValueError("Recomputed spline metrics differ from the published split_metrics.csv; nothing written.")

    staging = output_dir.with_name(output_dir.name + ".partial")
    if staging.exists():
        raise FileExistsError(f"{staging} exists from an interrupted run; inspect and remove it first.")
    staging.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(staging / f"{name}.csv", index=False)

    spec_path = study_dir / "frozen_spec.json"
    study_run = json.loads((study_dir / "run.json").read_text())
    import pyarrow
    (staging / "run.json").write_text(json.dumps({
        "run_id": uuid4().hex,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Spline surface evaluation, docs/evaluation_protocol.md S5 (shared by all regime models).",
        "protocol": {"path": "docs/evaluation_protocol.md",
                     "sha256": sha256_file(ROOT / "docs/evaluation_protocol.md"), **git_commit()},
        "code_sha256": {f: sha256_file(ROOT / f) for f in ("evaluation/splines/evaluate_splines.py",
                                                          "splines/review_pilots.py")},
        "spline_study": {"path": shown(study_dir), "run_id": study_run["run_id"],
                         "frozen_spec_sha256": sha256_file(spec_path),
                         "prediction_manifest_sha256": sha256_file(study_dir / "prediction_manifest.json"),
                         "split_metrics_sha256": sha256_file(published_path)},
        "predictions": {"model_role": "score", "n_files": len(prediction_hashes),
                        "n_heldout": int(tables["split_metrics_recomputed"]["n_heldout"].sum()),
                        "sha256": prediction_hashes},
        "published_check": {"rtol": RTOL, "metrics_compared": len(comparison),
                            "all_match": bool(comparison["match"].all()),
                            "max_abs_difference": float(comparison["abs_difference"].max())},
        "definitions": {
            "error": "predicted_iv - implied_volatility (decimal IV); tables report x 100 (volatility points)",
            "pooled": "options weighted equally within a split",
            "mean_daily": "mean over dates of each date's held-out RMSE/MAE",
            "rmse_7_30d": "maturity_years <= 30/365 (the eligible maturities start at 7 days)",
            "constant_baseline": "training_mean_iv of the scoring fit (one constant per date)",
            "buckets": "maturity and moneyness edges from splines/review_pilots.py",
        },
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "pyarrow": pyarrow.__version__},
    }, indent=2) + "\n")
    staging.rename(output_dir)

    print(tables["split_summary"].round(4).to_string(index=False))
    print(f"All {len(comparison)} published values reproduced. Outputs in {shown(output_dir)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study-dir", default=str(STUDY_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    run(Path(args.study_dir).resolve(), Path(args.output_dir).resolve())


if __name__ == "__main__":
    main()
