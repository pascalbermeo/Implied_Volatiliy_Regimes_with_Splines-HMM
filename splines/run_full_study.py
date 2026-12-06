"""Apply the frozen spline specification to all study dates without model selection."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from uuid import uuid4

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from splines.extract_features import FEATURE_NAMES
from splines.fit_surfaces import SplineConfig, make_knots
from splines.run_splines import ROOT, _run_month, sha256_file, write_json


def validate_spec(spec):
    """Reject changes to the accepted basis, feature, or holdout contract."""
    if spec.get("status") != "frozen_after_validation":
        raise ValueError("A specification frozen after validation is required.")
    config = SplineConfig(**spec["config"])
    for key, knots in zip(("knots_x", "knots_t"), make_knots(config)):
        np.testing.assert_allclose(knots, spec[key], rtol=0, atol=1e-14)
    if spec["feature_definition_version"] != "finite_differences_30d_90d_h0.05_v1":
        raise ValueError("Unsupported feature definition version.")
    if spec["holdout_fraction"] != .2:
        raise ValueError("Unsupported holdout fraction.")
    return config


def check_handoff(features, expected):
    """Retain every date and split, with all features missing on unsuccessful dates."""
    if features.date.duplicated().any() or not features.date.is_monotonic_increasing:
        raise ValueError("Handoff dates must be unique and ordered.")
    pd.testing.assert_frame_equal(features[["date", "split"]].reset_index(drop=True),
                                  expected[["date", "split"]].reset_index(drop=True), check_dtype=False)
    ok = features.fit_status.eq("ok")
    if not np.isfinite(features.loc[ok, list(FEATURE_NAMES)].to_numpy()).all():
        raise ValueError("Successful dates must have four finite features.")
    if not features.loc[~ok, list(FEATURE_NAMES)].isna().all().all():
        raise ValueError("Unsuccessful dates must retain all four missing features.")


def error_totals(frame):
    """Sufficient statistics permit exact pooled aggregation without loading all months."""
    error = frame.predicted_iv - frame.implied_volatility
    baseline = frame.training_mean_iv - frame.implied_volatility
    support = frame.locally_supported.astype(bool)
    short = frame.maturity_years.le(30/365 + 1e-12)
    return dict(n=len(frame), sse=float((error**2).sum()), sae=float(error.abs().sum()),
                baseline_sse=float((baseline**2).sum()), supported_n=int(support.sum()),
                supported_sse=float((error[support]**2).sum()), short_n=int(short.sum()),
                short_sse=float((error[short]**2).sum()), nonpositive=int(frame.predicted_iv.le(0).sum()))


def aggregate_metrics(totals, diagnostics, features):
    rows = []
    for split in ("development", "validation", "evaluation"):
        selected = totals.loc[totals.split.eq(split)]
        sums = selected.drop(columns=["month", "split"]).sum()
        diag = diagnostics.loc[diagnostics.split.eq(split)]
        feat = features.loc[features.split.eq(split)]
        def ratio(numerator, denominator, root=False):
            if not sums[denominator]:
                return None
            value = float(sums[numerator] / sums[denominator])
            return float(np.sqrt(value)) if root else value
        rows.append(dict(split=split, n_dates=len(feat), n_eligible=int(diag.n_eligible.sum()),
                         n_feature_ok=int(feat.fit_status.eq("ok").sum()),
                         n_score_ok=int(diag.score_fit_status.eq("ok").sum()), n_heldout=int(sums.n),
                         pooled_rmse=ratio("sse", "n", True), pooled_mae=ratio("sae", "n"),
                         mean_daily_rmse=float(diag.heldout_rmse.mean()) if diag.heldout_rmse.notna().any() else None,
                         mean_daily_mae=float(diag.heldout_mae.mean()) if diag.heldout_mae.notna().any() else None,
                         constant_baseline_rmse=ratio("baseline_sse", "n", True),
                         supported_rmse=ratio("supported_sse", "supported_n", True),
                         n_supported=int(sums.supported_n), short_rmse=ratio("short_sse", "short_n", True),
                         n_short=int(sums.short_n), n_nonpositive_predictions=int(sums.nonpositive)))
    return rows


def run_study(output_dir=ROOT / "results/splines/full_study_v1", input_dir=ROOT / "data/processed",
              spec_path=ROOT / "results/splines/frozen_spec.json"):
    output_dir, input_dir, spec_path = map(Path, (output_dir, input_dir, spec_path))
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {output_dir}")
    spec_bytes = spec_path.read_bytes()
    spec = json.loads(spec_bytes)
    config = validate_spec(spec)
    daily_path = input_dir / "quality/daily_summary.csv"
    expected = pd.read_csv(daily_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    months = pd.period_range("2015-09", "2025-08", freq="M").astype(str).tolist()
    if expected.date.duplicated().any() or sorted(expected.month.unique()) != months:
        raise ValueError("Expected manifest must contain unique dates over all 120 study months.")
    if not expected.month.eq(expected.date.dt.strftime("%Y-%m")).all():
        raise ValueError("Manifest dates do not agree with month labels.")
    splits = np.where(expected.date.lt("2024-01-01"), "development",
                      np.where(expected.date.lt("2025-01-01"), "validation", "evaluation"))
    if not np.array_equal(splits, expected.split):
        raise ValueError("Manifest chronological split labels are inconsistent.")
    output_dir.mkdir(parents=True)
    (output_dir / "frozen_spec.json").write_bytes(spec_bytes)
    snapshot = output_dir / "source_snapshot"
    snapshot.mkdir()
    source_hashes = {}
    for name in ("__init__.py", "fit_surfaces.py", "extract_features.py", "run_splines.py", "run_full_study.py"):
        shutil.copyfile(Path(__file__).parent / name, snapshot / name)
        source_hashes[name] = sha256_file(snapshot / name)
    run_id = "full_study_" + uuid4().hex[:12]
    meta = dict(run_id=run_id, status="running", started_at_utc=datetime.now(timezone.utc).isoformat(),
                candidate_id=spec["candidate_id"], frozen_spec_sha256=sha256_file(spec_path),
                source_hashes=source_hashes, input_hashes={"quality/daily_summary.csv":sha256_file(daily_path)},
                policy="Apply frozen model without retuning. Separate heldout scoring fits and all-eligible feature refits.",
                assessment="Development is selection evidence; 2024 is validation; 2025 is final same-date reconstruction evaluation, not forecasting.")
    write_json(output_dir / "run.json", meta)
    tables, diagnostics, totals, coefficient_sets, run_rows = [], [], [], [], []
    for month in months:
        folder = output_dir / "months" / month
        summary = _run_month(month, folder, input_dir, config, seed=spec["holdout_seed"], study_spec=spec, verbose=False)
        month_meta = json.loads((folder / "run.json").read_text())
        meta["input_hashes"][f"options/{month}.parquet"] = month_meta["input_files"][month+".parquet"]
        feat = pd.read_parquet(folder / "daily_features.parquet")
        diag = pd.read_csv(folder / "fit_diagnostics.csv", parse_dates=["date"])
        # Ensure failure-only months still have all diagnostic columns needed for aggregation.
        for column in ("heldout_rmse", "heldout_mae", "score_condition_number", "feature_condition_number"):
            if column not in diag:
                diag[column] = np.nan
        tables.append(feat); diagnostics.append(diag)
        predictions = pd.read_parquet(folder / "heldout_predictions.parquet")
        split = str(feat.split.iloc[0])
        totals.append(dict(month=month, split=split, **error_totals(predictions)))
        with np.load(folder / "surface_fits.npz", allow_pickle=False) as saved:
            coefficient_sets.append({key:saved[key].copy() for key in ("dates", "score_coefficients", "feature_coefficients")})
        run_rows.append(dict(month=month, split=split, run_id=summary["run_id"],
                             predictions=f"months/{month}/heldout_predictions.parquet",
                             monthly_run_sha256=sha256_file(folder/"run.json")))
        print(f"{month}: {summary['n_dates']} dates; features {summary['feature_status_counts']}; score {summary['score_status_counts']}",flush=True)
    features = pd.concat(tables, ignore_index=True).sort_values("date").reset_index(drop=True)
    diagnostic = pd.concat(diagnostics, ignore_index=True).sort_values("date").reset_index(drop=True)
    check_handoff(features, expected)
    if int(diagnostic.n_eligible.sum()) != int(expected.fit_eligible_rows.sum()):
        raise ValueError("Study eligible counts do not reconcile.")
    features["study_run_id"] = run_id
    features["candidate_id"] = spec["candidate_id"]
    features["feature_definition_version"] = spec["feature_definition_version"]
    diagnostic["study_run_id"] = run_id
    features.to_parquet(output_dir / "daily_features.parquet", index=False)
    diagnostic.to_csv(output_dir / "fit_diagnostics.csv", index=False)
    np.savez_compressed(output_dir / "surface_fits.npz",
                        **{key:np.concatenate([item[key] for item in coefficient_sets]) for key in coefficient_sets[0]},
                        knots_x=np.array(spec["knots_x"]), knots_t=np.array(spec["knots_t"]), degree=np.array(config.degree))
    totals = pd.DataFrame(totals)
    totals.to_csv(output_dir / "monthly_error_totals.csv", index=False)
    metrics = aggregate_metrics(totals, diagnostic, features)
    pd.DataFrame(metrics).to_csv(output_dir / "split_metrics.csv", index=False)
    write_json(output_dir / "prediction_manifest.json", {"study_run_id":run_id,"months":run_rows})
    issues = diagnostic.loc[~diagnostic.feature_fit_status.eq("ok") | ~diagnostic.score_fit_status.eq("ok")]
    issues.to_csv(output_dir / "coverage_issues.csv", index=False)
    condition_max = {column:float(diagnostic[column].max()) if diagnostic[column].notna().any() else None
                     for column in ("score_condition_number", "feature_condition_number")}
    summary = dict(study_run_id=run_id, n_dates=len(features), n_months=len(months),
                   n_eligible=int(diagnostic.n_eligible.sum()),
                   feature_status_counts={str(k):int(v) for k,v in features.fit_status.value_counts().items()},
                   score_status_counts={str(k):int(v) for k,v in diagnostic.score_fit_status.value_counts().items()},
                   condition_number_max=condition_max, n_dates_with_issues=len(issues), metrics=metrics,
                   error_units="decimal annualized IV; multiply by 100 for volatility percentage points",
                   hmm_policy="Preserve missing dates; do not treat observations separated by missing features as consecutive.")
    write_json(output_dir / "summary.json", summary)
    if spec_path.read_bytes() != spec_bytes or sha256_file(daily_path) != meta["input_hashes"]["quality/daily_summary.csv"]:
        raise ValueError("Specification or calendar changed during execution.")
    meta["status"] = "complete" if issues.empty else "complete_with_failures"
    meta["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    meta["artifacts"] = {str(p.relative_to(output_dir)):sha256_file(p) for p in sorted(output_dir.rglob("*"))
                         if p.is_file() and p != output_dir / "run.json"}
    write_json(output_dir / "run.json", meta)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def publish_handoff(output_dir, destination):
    """Publish verified canonical files, refusing to replace an existing handoff."""
    output_dir, destination = Path(output_dir), Path(destination)
    meta = json.loads((output_dir / "run.json").read_text())
    if meta["status"] not in ("complete", "complete_with_failures"):
        raise ValueError("Cannot publish an unfinished study.")
    names = ("daily_features.parquet", "fit_diagnostics.csv")
    for name in names:
        if (destination / name).exists():
            raise FileExistsError(f"Canonical handoff already exists: {destination / name}")
        if sha256_file(output_dir/name) != meta["artifacts"][name]:
            raise ValueError(f"Handoff checksum mismatch: {name}")
    pointer = destination / "daily_features_manifest.json"
    if pointer.exists():
        raise FileExistsError(f"Handoff manifest already exists: {pointer}")
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(output_dir/name, destination/name)
    write_json(pointer, {"study_run_id":meta["run_id"], "study_directory":str(output_dir.resolve()),
                         "study_run_sha256":sha256_file(output_dir/"run.json"),
                         "frozen_spec_sha256":meta["frozen_spec_sha256"],
                         "artifacts":{name:sha256_file(destination/name) for name in names}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/splines/full_study_v1")
    parser.add_argument("--publish-handoff", action="store_true", help="Publish verified feature and diagnostic files at results/splines/.")
    args = parser.parse_args()
    if args.publish_handoff:
        for name in ("daily_features.parquet", "fit_diagnostics.csv", "daily_features_manifest.json"):
            if (ROOT/"results/splines"/name).exists():
                parser.error(f"Canonical handoff already exists: {name}")
    run_study(args.output_dir)
    if args.publish_handoff:
        publish_handoff(args.output_dir, ROOT / "results/splines")


if __name__ == "__main__":
    main()
