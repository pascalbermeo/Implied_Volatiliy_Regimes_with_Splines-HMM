"""Tune spline candidates, confirm on separate dates, validate, and freeze a spec."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from splines.extract_features import ANCHORS, FEATURE_NAMES, extract_features, supported_points
from splines.fit_surfaces import SplineConfig, holdout_mask, make_knots, predict_surface
from splines.model_selection import (
    acceptance_check, comparison_plan, feature_scales, feature_sensitivity,
    next_candidate, rank_candidates, score_errors, stable_features, validate_plan,
)
from splines.run_splines import INPUT_COLUMNS, fit_frame, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]


def read_month(month, phase, input_dir, input_hashes):
    """Read only authorized months and reconcile all expected fitting rows."""
    expected_split = "validation" if phase == "validation" else "development"
    if phase not in {"tuning", "confirmation", "validation"} or not "2015-09" <= month <= "2024-12":
        raise ValueError("No evaluation-period input is permitted in model selection.")
    if (expected_split == "validation") != month.startswith("2024-"):
        raise ValueError("Month does not belong to the requested selection phase.")
    summary_path = input_dir / "quality/daily_summary.csv"
    dates = pd.read_csv(summary_path, parse_dates=["date"])
    dates = dates.loc[dates["month"].eq(month)].sort_values("date")
    if dates.empty or dates["date"].duplicated().any() or not dates["split"].eq(expected_split).all():
        raise ValueError(f"Invalid expected dates/splits for {month}")
    path = input_dir / "options" / f"{month}.parquet"
    input_hashes[str(path.relative_to(input_dir))] = sha256_file(path)
    frame = pd.read_parquet(path, columns=INPUT_COLUMNS, filters=[("fit_eligible", "=", True)])
    frame = frame.sort_values(["date", "secid", "optionid"]).reset_index(drop=True)
    if frame[["secid", "date", "optionid", "split"]].isna().any().any() or frame.duplicated(["secid", "date", "optionid"]).any():
        raise ValueError(f"Invalid option keys in {month}")
    if not frame["date"].isin(dates["date"]).all() or not frame["split"].eq(expected_split).all():
        raise ValueError(f"Unexpected input dates/splits in {month}")
    counts = frame.groupby("date").size().reindex(dates["date"], fill_value=0)
    if not np.array_equal(counts.to_numpy(), dates["fit_eligible_rows"].to_numpy()):
        raise ValueError(f"Fitting sample counts differ from preprocessing summary: {month}")
    groups = {date: group for date, group in frame.groupby("date", sort=True)}
    return [(date, groups.get(date, frame.iloc[:0])) for date in dates["date"]]


def feature_row(fit, frame, config, date, candidate_id, phase, fit_role):
    values, support = extract_features(fit, frame, config)
    return {"date": date, "candidate_id": candidate_id, "phase": phase,
            "fit_role": fit_role, "condition_number": fit.condition_number,
            **values, **{f"supported_{name}": valid for name, valid in support.items()}}


def failed_features(date, candidate_id, phase, fit_role, error):
    return {"date": date, "candidate_id": candidate_id, "phase": phase,
            "fit_role": fit_role, "condition_number": np.nan,
            "fit_status": "fit_failed", "error": str(error),
            **dict.fromkeys(FEATURE_NAMES, np.nan)}


def fit_score(train, test, config, date, candidate_id, phase):
    """Keep heldout responses completely outside the coefficient solve."""
    row = {"date": date, "month": date.strftime("%Y-%m"), "candidate_id": candidate_id,
           "phase": phase, "n_train": len(train), "n_heldout": len(test),
           "fit_status": "fit_failed", "feature_status": "fit_failed", "error": "",
           **dict.fromkeys(("sse", "sae", "rmse", "mae", "bias", "short_sse", "condition_number", "train_rmse"), np.nan),
           "n_short": 0, "n_nonpositive": 0}
    try:
        fit = fit_frame(train, config)
        prediction = predict_surface(fit, test["log_moneyness"], test["maturity_years"], config)
        values = feature_row(fit, train, config, date, candidate_id, phase, "score_training")
        row.update(score_errors(test["implied_volatility"].to_numpy(), prediction, test["maturity_years"].to_numpy()),
                   fit_status="ok", feature_status=values["fit_status"],
                   condition_number=fit.condition_number, train_rmse=fit.train_rmse)
        return row, values, fit.coefficients, prediction
    except (ValueError, np.linalg.LinAlgError) as error:
        row["error"] = str(error)
        return row, failed_features(date, candidate_id, phase, "score_training", error), np.full((config.n_basis_x, config.n_basis_t), np.nan), np.full(len(test), np.nan)


def fit_full(frame, config, date, candidate_id, phase):
    try:
        fit = fit_frame(frame, config)
        return feature_row(fit, frame, config, date, candidate_id, phase, "all_eligible"), fit.coefficients
    except (ValueError, np.linalg.LinAlgError) as error:
        return failed_features(date, candidate_id, phase, "all_eligible", error), np.full((config.n_basis_x, config.n_basis_t), np.nan)


def split_day(day, plan):
    mask = holdout_mask(day, fraction=plan["holdout_fraction"], seed=plan["holdout_seed"])
    if not mask.any() or mask.all():
        raise ValueError("A date cannot provide the prescribed disjoint tuning/scoring split.")
    return day.loc[~mask], day.loc[mask]


def run_tuning(plan, configs, input_dir, output_dir, input_hashes):
    folder = output_dir / "tuning"
    folder.mkdir()
    scores, features, keys, dates = [], [], [], []
    coefficients = {name: [] for name in configs}
    for month in plan["tuning_months"]:
        for date, day in read_month(month, "tuning", input_dir, input_hashes):
            train, test = split_day(day, plan)
            dates.append(date.strftime("%Y-%m-%d"))
            keys.append(test[["secid", "date", "optionid", "log_moneyness", "maturity_years"]])
            for name, config in configs.items():
                record, feature, coef, _ = fit_score(train, test, config, date, name, "tuning")
                scores.append(record)
                features.append(feature)
                coefficients[name].append(coef)
        print(f"Tuning {month}: {len(dates)} dates, {len(configs)} candidates", flush=True)
    scores, features = pd.DataFrame(scores), pd.DataFrame(features)
    scores.to_parquet(folder / "daily_scores.parquet", index=False)
    features.to_parquet(folder / "training_features.parquet", index=False)
    pd.concat(keys, ignore_index=True).to_parquet(folder / "holdout_keys.parquet", index=False)
    np.savez_compressed(folder / "score_coefficients.npz", dates=np.array(dates, dtype="U10"), **{name: np.stack(values) for name, values in coefficients.items()})
    ranking = rank_candidates(scores, plan)
    ranking.to_csv(folder / "ranking.csv", index=False)
    return ranking, features


def refit_tuning_features(name, config, plan, input_dir, folder, input_hashes):
    rows, coefficients, dates = [], [], []
    for month in plan["tuning_months"]:
        for date, day in read_month(month, "tuning", input_dir, input_hashes):
            row, coef = fit_full(day, config, date, name, "tuning")
            rows.append(row)
            coefficients.append(coef)
            dates.append(date.strftime("%Y-%m-%d"))
    table = pd.DataFrame(rows)
    table.to_parquet(folder / f"{name}_features.parquet", index=False)
    knots_x, knots_t = make_knots(config)
    np.savez_compressed(folder / f"{name}_surfaces.npz", dates=np.array(dates, dtype="U10"), coefficients=np.stack(coefficients), knots_x=knots_x, knots_t=knots_t, degree=np.array(config.degree))
    return table


def select_development(ranking, training_features, plan, configs, input_dir, output_dir, input_hashes):
    folder = output_dir / "stability"
    folder.mkdir()
    baseline_id = plan["baseline_id"]
    baseline = refit_tuning_features(baseline_id, configs[baseline_id], plan, input_dir, folder, input_hashes)
    scales = feature_scales(baseline)
    full_fits = {baseline_id: baseline}
    checks, sensitivities, rejected = [], [], []
    while True:
        name = next_candidate(ranking, rejected, plan)
        if name not in full_fits:
            full_fits[name] = refit_tuning_features(name, configs[name], plan, input_dir, folder, input_hashes)
        training = training_features.loc[training_features["candidate_id"].eq(name)]
        sensitivity = feature_sensitivity(training, full_fits[name], scales)
        sensitivity["candidate_id"] = name
        sensitivities.append(sensitivity)
        passed = stable_features(sensitivity, full_fits[name], baseline, plan)
        checks.append({"candidate_id": name, "passed": passed,
                       "maximum_scaled_rms": float(sensitivity["scaled_rms"].max()),
                       "maximum_scaled_p95": float(sensitivity["scaled_p95"].max())})
        print(f"Development stability: {name}, pass={passed}", flush=True)
        if passed:
            break
        rejected.append(name)
    pd.concat(sensitivities, ignore_index=True).to_csv(folder / "perturbation_checks.csv", index=False)
    locked = {"selected_candidate_id": name, "selected_config": asdict(configs[name]),
              "baseline_id": baseline_id, "reference_feature_scales": scales,
              "stability_checks": checks, "selected_at_utc": datetime.now(timezone.utc).isoformat(),
              "selection_data": "Tuning dates and feature sensitivity only; confirmation and 2024 option inputs not yet read.",
              "plan_sha256": sha256_file(output_dir / "plan.json")}
    write_json(output_dir / "development_selection.json", locked)
    return locked


def run_assessment(phase, selected_id, plan, configs, input_dir, output_dir, input_hashes, scales):
    """Fit only the locked candidate and baseline on confirmation or validation."""
    folder = output_dir / phase
    folder.mkdir()
    roles = {"baseline": plan["baseline_id"], "selected": selected_id}
    scores, features, predictions, dates = [], [], [], []
    coefficient_sets = {f"{role}_{fit}": [] for role in roles for fit in ("score", "full")}
    for month in plan[f"{phase}_months"]:
        month_predictions = []
        for date, day in read_month(month, phase, input_dir, input_hashes):
            train, test = split_day(day, plan)
            dates.append(date.strftime("%Y-%m-%d"))
            saved = test.copy()
            saved["locally_supported"] = supported_points(train, test["log_moneyness"], test["maturity_years"])
            saved["phase"] = phase
            for role, name in roles.items():
                config = configs[name]
                record, training, coef_score, prediction = fit_score(train, test, config, date, name, phase)
                full, coef_full = fit_full(day, config, date, name, phase)
                record["model_role"] = role
                scores.append(record)
                training["model_role"] = full["model_role"] = role
                features.extend([training, full])
                saved[f"prediction_{role}"] = prediction
                saved[f"candidate_{role}"] = name
                saved[f"score_status_{role}"] = record["fit_status"]
                coefficient_sets[f"{role}_score"].append(coef_score)
                coefficient_sets[f"{role}_full"].append(coef_full)
            month_predictions.append(saved)
        combined = pd.concat(month_predictions, ignore_index=True)
        combined.to_parquet(folder / f"heldout_predictions_{month}.parquet", index=False)
        predictions.append({"month": month, "n_heldout": len(combined)})
        print(f"{phase.capitalize()} {month}: {len(month_predictions)} dates, {len(combined):,} heldout options", flush=True)
    scores, features = pd.DataFrame(scores), pd.DataFrame(features)
    scores.to_parquet(folder / "daily_scores.parquet", index=False)
    features.to_parquet(folder / "daily_features.parquet", index=False)
    np.savez_compressed(folder / "surface_fits.npz", dates=np.array(dates, dtype="U10"), **{key: np.stack(values) for key, values in coefficient_sets.items()})
    gates, metrics, sensitivity = acceptance_check(scores, features, scales, plan)
    metrics.to_csv(folder / "metrics.csv", index=False)
    sensitivity.to_csv(folder / "feature_sensitivity.csv", index=False)
    write_json(folder / "acceptance.json", gates)
    write_json(folder / "prediction_manifest.json", {"months": predictions, "roles": roles})
    return gates


def frozen_specification(plan, configs, selected_id, confirmation, validation, output_dir):
    """Apply the predeclared fallback; do not change parameters after validation."""
    if confirmation["selected_pass"] and validation["selected_pass"]:
        frozen_id = selected_id
        decision = "Development-selected candidate passed both independent-date confirmation and 2024 validation acceptance screens."
    elif confirmation["baseline_pass"] and validation["baseline_pass"]:
        frozen_id = plan["baseline_id"]
        decision = "Predeclared fallback to baseline because the development-selected candidate failed one or more acceptance screens."
    else:
        write_json(output_dir / "freeze_decision.json", {"status": "not_accepted", "confirmation": confirmation, "validation": validation})
        raise ValueError("Neither candidate nor baseline passed the predeclared acceptance policy; no accepted specification was frozen.")
    config = configs[frozen_id]
    knots_x, knots_t = make_knots(config)
    spec = {
        "status": "frozen_after_validation", "schema_version": 1,
        "candidate_id": frozen_id, "development_selected_id": selected_id,
        "decision": decision, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config), "knots_x": knots_x.tolist(), "knots_t": knots_t.tolist(),
        "coefficient_order": "C order: x-major, maturity-minor",
        "coordinate_units": {"x": "ln(strike / forward_price)", "t": "effective days / 365", "response": "decimal annualized vendor IV"},
        "objective": "mean squared IV error + penalty_x ||D2x C||_F^2 + penalty_t ||C D2t.T||_F^2 + ridge ||C||_F^2",
        "feature_definition_version": "finite_differences_30d_90d_h0.05_v1",
        "feature_anchors": {name: list(value) for name, value in ANCHORS.items()},
        "features": {
            "atm_level": "f(0,30/365); decimal IV",
            "downside_skew": "[f(-0.05,30/365)-f(0,30/365)]/0.05; IV per log-moneyness",
            "curvature": "[f(-0.05,30/365)-2f(0,30/365)+f(0.05,30/365)]/0.05^2; IV per log-moneyness squared",
            "term_structure": "[f(0,90/365)-f(0,30/365)]/(60/365); IV per maturity year",
        },
        "input_policy": "Use fit_eligible unchanged; equal observation weights; no extra quote filters or clipping.",
        "support_policy": "Every anchor requires moneyness support at both bracketing observed maturity levels; exact maturity uses its own range. If any anchor is unsupported or IV is nonpositive/nonfinite, retain the date with all four features missing and explicit status.",
        "fit_roles": {"score": "exclude grouped heldout coordinates", "features": "all-eligible same-date refit with these fixed settings"},
        "holdout_seed": plan["holdout_seed"], "holdout_fraction": plan["holdout_fraction"],
        "validation_period": "2024-01 through 2024-12", "evaluation_period": "2025-01 through 2025-08 remains untouched",
        "acceptance": {"confirmation": confirmation, "validation": validation},
        "plan_sha256": sha256_file(output_dir / "plan.json"),
        "development_selection_sha256": sha256_file(output_dir / "development_selection.json"),
        "limitations": ["Finite predeclared grid, not a global optimum.", "Same-date surface reconstruction, not forecasting.", "No static-arbitrage constraints.", "Engineering stability screens do not establish true feature accuracy.", "The partial comparison tables are not the full-study HMM handoff."],
    }
    write_json(output_dir / "frozen_spec.json", spec)
    return spec


def run_comparison(output_dir, input_dir=ROOT / "data/processed", plan=None):
    plan = plan or comparison_plan()
    validate_plan(plan)
    output_dir, input_dir = Path(output_dir), Path(input_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Choose a new or empty comparison folder: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    plan["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output_dir / "plan.json", plan)
    configs = {name: SplineConfig(**value) for name, value in plan["candidates"].items()}
    source_dir = output_dir / "source_snapshot"
    source_dir.mkdir()
    source_names = ["__init__.py", "fit_surfaces.py", "extract_features.py", "run_splines.py", "model_selection.py", "run_comparison.py"]
    for name in source_names:
        shutil.copyfile(Path(__file__).parent / name, source_dir / name)
    manifest = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "plan_sha256": sha256_file(output_dir / "plan.json"),
                "versions": {package: version(package) for package in ("numpy", "pandas", "pyarrow", "scipy")},
                "source_hashes": {name: sha256_file(source_dir / name) for name in source_names},
                "input_hashes": {"quality/daily_summary.csv": sha256_file(input_dir / "quality/daily_summary.csv")}}
    write_json(output_dir / "run.json", manifest)
    try:
        ranking, training_features = run_tuning(plan, configs, input_dir, output_dir, manifest["input_hashes"])
        locked = select_development(ranking, training_features, plan, configs, input_dir, output_dir, manifest["input_hashes"])
        manifest["development_selection_sha256"] = sha256_file(output_dir / "development_selection.json")
        write_json(output_dir / "run.json", manifest)
        selected = locked["selected_candidate_id"]
        confirmation = run_assessment("confirmation", selected, plan, configs, input_dir, output_dir, manifest["input_hashes"], locked["reference_feature_scales"])
        write_json(output_dir / "run.json", manifest)
        # The recorded selection must be immutable before and after validation.
        if sha256_file(output_dir / "development_selection.json") != manifest["development_selection_sha256"]:
            raise ValueError("Development selection changed before validation.")
        validation = run_assessment("validation", selected, plan, configs, input_dir, output_dir, manifest["input_hashes"], locked["reference_feature_scales"])
        if sha256_file(output_dir / "development_selection.json") != manifest["development_selection_sha256"]:
            raise ValueError("Development selection changed during validation.")
        frozen = frozen_specification(plan, configs, selected, confirmation, validation, output_dir)
        manifest.update(status="complete", frozen_candidate_id=frozen["candidate_id"], completed_at_utc=datetime.now(timezone.utc).isoformat())
        manifest["artifacts"] = {str(path.relative_to(output_dir)): sha256_file(path) for path in sorted(output_dir.rglob('*')) if path.is_file() and path.name != "run.json"}
        write_json(output_dir / "run.json", manifest)
        print(json.dumps({"frozen_candidate": frozen["candidate_id"], "confirmation": confirmation, "validation": validation}, indent=2), flush=True)
        return frozen
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(output_dir / "run.json", manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/splines/comparison_v1")
    args = parser.parse_args()
    try:
        run_comparison(args.output_dir)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
