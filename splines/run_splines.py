"""Run a reproducible, development-only monthly spline pilot from prepared data."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow
import scipy

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from splines.extract_features import ANCHORS, FEATURE_NAMES, extract_features, supported_points
from splines.fit_surfaces import SplineConfig, fit_surface, holdout_mask, make_knots, predict_surface


ROOT = Path(__file__).resolve().parents[1]
INPUT_COLUMNS = [
    "secid", "date", "optionid", "split", "log_moneyness", "maturity_years",
    "implied_volatility",
]
PREDICTION_COLUMNS = [
    *INPUT_COLUMNS, "predicted_iv", "training_mean_iv", "locally_supported",
    "run_id", "model_role",
]


def sha256_file(path: Path) -> str:
    """Hash a source file without loading it all into memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    """Keep run metadata inspectable and disallow nonstandard JSON numbers."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit_frame(frame: pd.DataFrame, config: SplineConfig):
    return fit_surface(
        frame["log_moneyness"].to_numpy(),
        frame["maturity_years"].to_numpy(),
        frame["implied_volatility"].to_numpy(),
        config,
    )


def prediction_summary(predictions: pd.DataFrame) -> dict:
    """Separate pooled option errors from equal-date aggregation."""
    if predictions.empty:
        return {"n_heldout": 0}
    errors = predictions["predicted_iv"] - predictions["implied_volatility"]
    baseline = predictions["training_mean_iv"] - predictions["implied_volatility"]
    daily_mse = errors.pow(2).groupby(predictions["date"]).mean()
    daily_mae = errors.abs().groupby(predictions["date"]).mean()
    support = predictions["locally_supported"].astype(bool)
    return {
        "n_heldout": len(predictions),
        "pooled_rmse": float(np.sqrt(np.mean(errors**2))),
        "pooled_mae": float(np.mean(np.abs(errors))),
        "mean_daily_rmse": float(np.sqrt(daily_mse).mean()),
        "mean_daily_mae": float(daily_mae.mean()),
        "constant_baseline_pooled_rmse": float(np.sqrt(np.mean(baseline**2))),
        "constant_baseline_pooled_mae": float(np.mean(np.abs(baseline))),
        "n_locally_supported": int(support.sum()),
        "supported_pooled_rmse": float(np.sqrt(np.mean(errors[support]**2))) if support.any() else None,
        "n_nonpositive_predictions": int(predictions["predicted_iv"].le(0).sum()),
    }


def _run_month(
    month: str = "2015-09",
    output_dir: Path | None = None,
    input_dir: Path = ROOT / "data" / "processed",
    config: SplineConfig | None = None,
    seed: int = 6416,
    study_spec: dict | None = None,
    verbose: bool = True,
) -> dict:
    """Fit scoring and feature models separately, retaining every requested date."""
    config = config or SplineConfig()
    parsed_month = datetime.strptime(month, "%Y-%m")
    last_month = "2025-08" if study_spec is not None else "2023-12"
    expected_split = "development" if month < "2024-01" else ("validation" if month < "2025-01" else "evaluation")
    if study_spec is not None:
        if study_spec.get("status") != "frozen_after_validation" or config != SplineConfig(**study_spec["config"]):
            raise ValueError("Full-study runs require the frozen configuration.")
        if seed != study_spec["holdout_seed"] or study_spec["holdout_fraction"] != 0.2:
            raise ValueError("Holdout settings must match the frozen specification.")
    if parsed_month.strftime("%Y-%m") != month or not "2015-09" <= month <= last_month:
        raise ValueError("Month is outside the permitted scope or is not YYYY-MM.")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) if output_dir is not None else ROOT / "results" / "splines" / f"pilot_{month}"
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {output_dir}")

    source = input_dir / "options" / f"{month}.parquet"
    daily_source = input_dir / "quality" / "daily_summary.csv"
    expected = pd.read_csv(daily_source, parse_dates=["date"])
    expected = expected.loc[expected["month"].eq(month)].sort_values("date")
    if expected.empty or expected["date"].duplicated().any() or not expected["split"].eq(expected_split).all():
        raise ValueError("Expected-date manifest must contain unique dates with the correct split for the month.")
    frame = pd.read_parquet(source, columns=INPUT_COLUMNS, filters=[("fit_eligible", "=", True)])
    frame = frame.sort_values(["date", "secid", "optionid"]).reset_index(drop=True)
    if frame[["secid", "date", "optionid", "split"]].isna().any().any():
        raise ValueError("Missing required option identifiers or split labels.")
    if frame.duplicated(["secid", "date", "optionid"]).any():
        raise ValueError("Option contract/date keys must be unique.")
    if not frame["split"].eq(expected_split).all() or not frame["date"].isin(expected["date"]).all():
        raise ValueError("Input options do not match the requested dates and split.")
    counts = frame.groupby("date").size().reindex(expected["date"], fill_value=0).to_numpy()
    if not np.array_equal(counts, expected["fit_eligible_rows"].to_numpy()):
        raise ValueError("Fitting-eligible counts do not match the prepared-data daily summary.")

    run_id = f"{'study' if study_spec is not None else 'pilot'}_{month}_{uuid4().hex[:8]}"
    knots_x, knots_t = make_knots(config)
    metadata = {
        "run_id": run_id,
        "status": "running",
        "scope": "frozen_full_study_month" if study_spec is not None else "development_month_pilot; not the complete HMM handoff",
        "month": month,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "basis": {"knots_x": knots_x.tolist(), "knots_t": knots_t.tolist(), "coefficient_order": "C order: x-major, maturity-minor"},
        "feature_anchors": {name: list(point) for name, point in ANCHORS.items()},
        "feature_definition_version": "finite_differences_30d_90d_h0.05_v1",
        "model_roles": {"score": "excludes heldout observations", "features": "refit on all fitting-eligible observations of the same date"},
        "penalty_selection": "frozen after development selection and 2024 validation; no retuning" if study_spec is not None else "fixed provisional settings; no tuning on pilot holdout",
        "frozen_candidate_id": study_spec["candidate_id"] if study_spec is not None else None,
        "holdout_fraction_target": 0.2,
        "seed": seed,
        "holdout_method": "coordinate groups, stratified by exact maturity and fixed moneyness bins; at least one training group per stratum",
        "input_files": {source.name: sha256_file(source), daily_source.name: sha256_file(daily_source)},
        "source_files": {name: sha256_file(Path(__file__).parent / name) for name in ("fit_surfaces.py", "extract_features.py", "run_splines.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__, "scipy": scipy.__version__},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "run.json", metadata)
    shape = (len(expected), config.n_basis_x, config.n_basis_t)
    score_coefficients = np.full(shape, np.nan)
    feature_coefficients = np.full(shape, np.nan)
    features = []
    diagnostics = []
    heldout_predictions = []
    grouped = {date: group for date, group in frame.groupby("date")}

    for position, row in enumerate(expected.itertuples(index=False)):
        day = grouped.get(row.date, frame.iloc[:0])
        feature_row = {"date": row.date, "split": row.split, "run_id": run_id,
                       "fit_status": "no_eligible_data", **dict.fromkeys(FEATURE_NAMES, np.nan)}
        diagnostic = {"date": row.date, "split": row.split, "run_id": run_id, "n_eligible": len(day),
                      "score_fit_status": "no_eligible_data", "score_error": "", "feature_error": ""}
        if not day.empty:
            try:
                heldout = holdout_mask(day, fraction=0.2, seed=seed)
                train = day.loc[~heldout]
                test = day.loc[heldout]
                diagnostic.update(n_train=len(train), n_heldout=len(test))
                if test.empty:
                    raise ValueError("No coordinates available for a disjoint holdout.")
                score_fit = fit_frame(train, config)
                prediction = predict_surface(score_fit, test["log_moneyness"], test["maturity_years"], config)
                score_coefficients[position] = score_fit.coefficients
                saved = test.copy()
                saved["predicted_iv"] = prediction
                saved["training_mean_iv"] = float(train["implied_volatility"].mean())
                saved["locally_supported"] = supported_points(train, test["log_moneyness"], test["maturity_years"])
                saved["run_id"] = run_id
                saved["model_role"] = "score"
                heldout_predictions.append(saved)
                residual = prediction - test["implied_volatility"].to_numpy()
                diagnostic.update(
                    score_fit_status="ok", score_condition_number=score_fit.condition_number,
                    score_train_rmse=score_fit.train_rmse, score_train_mae=score_fit.train_mae,
                    heldout_rmse=float(np.sqrt(np.mean(residual**2))),
                    heldout_mae=float(np.mean(np.abs(residual))),
                    n_nonpositive_heldout_predictions=int(np.count_nonzero(prediction <= 0)),
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                diagnostic.update(score_fit_status="fit_failed", score_error=str(error))

            try:
                feature_fit = fit_frame(day, config)
                feature_coefficients[position] = feature_fit.coefficients
                values, support = extract_features(feature_fit, day, config)
                feature_row.update(values)
                diagnostic.update(
                    feature_condition_number=feature_fit.condition_number,
                    feature_train_rmse=feature_fit.train_rmse, feature_train_mae=feature_fit.train_mae,
                    **{f"supported_{name}": value for name, value in support.items()},
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                feature_row["fit_status"] = "fit_failed"
                diagnostic["feature_error"] = str(error)
        diagnostic["feature_fit_status"] = feature_row["fit_status"]
        features.append(feature_row)
        diagnostics.append(diagnostic)
        if verbose:
            print(f"{row.date:%Y-%m-%d}: score={diagnostic['score_fit_status']}, features={feature_row['fit_status']}", flush=True)

    feature_table = pd.DataFrame(features)
    diagnostic_table = pd.DataFrame(diagnostics)
    predictions = pd.concat(heldout_predictions, ignore_index=True) if heldout_predictions else pd.DataFrame(columns=PREDICTION_COLUMNS)
    feature_table.to_parquet(output_dir / "daily_features.parquet", index=False)
    diagnostic_table.to_csv(output_dir / "fit_diagnostics.csv", index=False)
    predictions[PREDICTION_COLUMNS].to_parquet(output_dir / "heldout_predictions.parquet", index=False)
    np.savez_compressed(
        output_dir / "surface_fits.npz",
        dates=expected["date"].dt.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
        score_coefficients=score_coefficients, feature_coefficients=feature_coefficients,
        knots_x=knots_x, knots_t=knots_t, degree=np.array(config.degree),
    )
    summary = {
        "run_id": run_id, "month": month, "n_dates": len(expected), "n_eligible": len(frame),
        "feature_status_counts": {str(key): int(value) for key, value in feature_table["fit_status"].value_counts().items()},
        "score_status_counts": {str(key): int(value) for key, value in diagnostic_table["score_fit_status"].value_counts().items()},
        "error_units": "decimal annualized IV; multiply by 100 for volatility percentage points",
        "assessment": f"same-date heldout option reconstruction; {expected_split}; fixed frozen model" if study_spec is not None else "same-date heldout option fit; development pilot, not a forecasting or final evaluation result",
        **prediction_summary(predictions),
    }
    write_json(output_dir / "summary.json", summary)
    all_ok = feature_table["fit_status"].eq("ok").all() and diagnostic_table["score_fit_status"].eq("ok").all()
    metadata["status"] = "complete" if all_ok else "complete_with_failures"
    metadata["artifacts"] = {name: sha256_file(output_dir / name) for name in (
        "daily_features.parquet", "fit_diagnostics.csv", "heldout_predictions.parquet", "surface_fits.npz", "summary.json"
    )}
    write_json(output_dir / "run.json", metadata)
    if verbose:
        print(json.dumps(summary, indent=2, allow_nan=False))
        print(f"Saved monthly fits to {output_dir}")
    return summary


def run_pilot(month="2015-09", output_dir=None, input_dir=ROOT / "data" / "processed", config=None, seed=6416):
    """Retain the development-only pilot entry point and historical defaults."""
    return _run_month(month, output_dir, input_dir, config, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2015-09", help="Development month YYYY-MM (default: 2015-09).")
    parser.add_argument("--output-dir", type=Path, help="New or empty result directory.")
    parser.add_argument("--seed", type=int, default=6416)
    args = parser.parse_args()
    try:
        summary = run_pilot(args.month, args.output_dir, seed=args.seed)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))
    if summary["score_status_counts"].get("ok", 0) == 0 or summary["feature_status_counts"].get("ok", 0) == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
