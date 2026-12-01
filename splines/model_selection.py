"""Predeclared candidate grid, development ranking, and stability criteria."""

from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from .extract_features import FEATURE_NAMES
from .fit_surfaces import SplineConfig


BASELINE_ID = "uniform7_x1e-04_t1e-04"


def candidate_grid():
    """Separate basis placement from dimension with a uniform 9-basis control."""
    base = SplineConfig()
    bases = {
        "uniform7": base,
        "uniform9": replace(base, n_basis_t=9),
        "short9": replace(base, n_basis_t=9, interior_knots_t=tuple(np.array([14, 30, 60, 90, 180]) / 365)),
    }
    candidates = {}
    for basis, config in bases.items():
        for penalty_x in (1e-6, 1e-4, 1e-2):
            for penalty_t in (1e-6, 1e-4, 1e-2):
                name = f"{basis}_x{penalty_x:.0e}_t{penalty_t:.0e}"
                candidates[name] = replace(config, penalty_x=penalty_x, penalty_t=penalty_t)
    return candidates


def comparison_plan():
    """Return a fixed search and acceptance protocol before any candidate fits."""
    return {
        "schema_version": 1,
        "tuning_months": ["2015-09", "2016-03", "2017-06", "2018-09", "2019-12", "2020-03", "2021-06", "2022-09"],
        "confirmation_months": ["2023-01", "2023-04", "2023-07", "2023-10"],
        "validation_months": [f"2024-{month:02d}" for month in range(1, 13)],
        "excluded": "All 2025 evaluation option data; no full-study feature generation or HMM fitting in this experiment.",
        "baseline_id": BASELINE_ID,
        "candidates": {name: asdict(config) for name, config in candidate_grid().items()},
        "holdout_seed": 6416,
        "holdout_fraction": 0.2,
        "holdout_unit": "Exact (log_moneyness, maturity_years) coordinate groups; stratified by maturity and fixed moneyness bins.",
        "selection_score": "Mean of per-date tuning-holdout RMSEs; each trading date has equal weight.",
        "tuning_interpretation": "Within-date holdouts are the inner selection set. Disjoint 2023 months provide a separate date-level confirmation. This is one hierarchical split, not repeated nested cross-validation. Earlier pilot diagnostics informed the grid, so tuning scores are not independent performance estimates.",
        "tie_relative_tolerance": 0.01,
        "tie_rule": "Within 1% of the best remaining eligible score, prefer fewer coefficients, then lower mean daily RMSE, then candidate ID. Reject unstable candidates and repeat.",
        "max_condition_number": 1e10,
        "minimum_training_feature_coverage": 0.99,
        "stability_rms_limit": 0.25,
        "stability_p95_limit": 0.5,
        "stability_definition": "Compare each feature from an 80%-training fit with its all-eligible refit, scaled by the baseline all-eligible feature standard deviation on tuning dates. Require RMS <=0.25 and p95 absolute change <=0.5 for all four features, coverage >=baseline, and finite stable systems. Thresholds are predeclared engineering sensitivity screens, not statistical confidence bounds.",
        "acceptance_error_ratio": 1.02,
        "acceptance_rule": "On both 2023 confirmation and 2024 validation require selected mean daily RMSE, mean daily MAE, and pooled <=30-day RMSE <=1.02 times baseline; all score fits succeed, no nonpositive heldout predictions, max condition <=1e10, feature coverage >=baseline, and the same feature perturbation screen passes. Otherwise freeze the baseline only if its own numerical/feature screens pass both periods. If neither passes, do not issue an accepted specification.",
        "feature_policy": "Preserve all existing 30d/90d, h=0.05 definitions and all-or-none support policy. Negative curvature alone is not an invalid feature.",
        "sample_policy": "Use existing fit_eligible and equal observation weights. No additional exclusions, clipping, quote weighting, or volatility transformations.",
        "penalty_note": "Second coefficient differences plus explicit ridge; for nonuniform knots this is not a physical derivative penalty. Each basis has its own independently assessed penalty grid.",
        "parameter_policy": "Choose on development only. Lock selected ID before reading 2024 option files. Validation permits only the predeclared baseline fallback, no adaptive search or gate revision.",
    }


def validate_plan(plan):
    """Reject overlap and any attempt to include final-evaluation months."""
    all_months = []
    for phase, lower, upper in (("tuning", "2015-09", "2022-12"), ("confirmation", "2023-01", "2023-12"), ("validation", "2024-01", "2024-12")):
        months = plan[f"{phase}_months"]
        if not months or any(pd.Timestamp(month + "-01").strftime("%Y-%m") != month or not lower <= month <= upper for month in months):
            raise ValueError(f"Invalid {phase} months: {months}")
        all_months.extend(months)
    if len(set(all_months)) != len(all_months):
        raise ValueError("Tuning, confirmation, and validation months must be disjoint.")
    for config in plan["candidates"].values():
        SplineConfig(**config)
    if plan["baseline_id"] not in plan["candidates"]:
        raise ValueError("The baseline must be a candidate.")


def score_errors(observed, predicted, maturity):
    """Sufficient error statistics preserve pooled and date-weighted scores."""
    observed, predicted, maturity = map(np.asarray, (observed, predicted, maturity))
    if observed.size == 0 or not np.isfinite(predicted).all():
        raise ValueError("Heldout predictions must be nonempty and finite.")
    error = predicted - observed
    short = maturity <= 30 / 365 + 1e-12
    return {
        "n_heldout": len(error), "sse": float(error @ error),
        "sae": float(np.abs(error).sum()), "bias": float(error.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))), "mae": float(np.abs(error).mean()),
        "n_short": int(short.sum()), "short_sse": float(np.sum(error[short]**2)),
        "n_nonpositive": int(np.count_nonzero(predicted <= 0)),
    }


def aggregate_scores(scores, group="candidate_id"):
    records = []
    for identifier, rows in scores.groupby(group, sort=True):
        good = rows.loc[rows["fit_status"].eq("ok")]
        n = int(good["n_heldout"].sum())
        short_n = int(good["n_short"].sum())
        records.append({
            group: identifier, "n_dates": len(rows), "n_fit_ok": len(good), "n_heldout": n,
            "mean_daily_rmse": good["rmse"].mean(), "mean_daily_mae": good["mae"].mean(),
            "pooled_rmse": np.sqrt(good["sse"].sum() / n) if n else np.nan,
            "pooled_mae": good["sae"].sum() / n if n else np.nan,
            "short_rmse": np.sqrt(good["short_sse"].sum() / short_n) if short_n else np.nan,
            "max_condition": good["condition_number"].max(),
            "n_nonpositive": int(good["n_nonpositive"].sum()),
            "training_feature_coverage": rows["feature_status"].eq("ok").mean(),
        })
    return pd.DataFrame(records)


def rank_candidates(scores, plan):
    """Ranking may consume only tuning scores; later data cannot select a grid ID."""
    if not scores["phase"].eq("tuning").all():
        raise ValueError("Candidate ranking must use tuning dates only.")
    rank = aggregate_scores(scores)
    rank["n_coefficients"] = rank["candidate_id"].map(lambda name: plan["candidates"][name]["n_basis_x"] * plan["candidates"][name]["n_basis_t"])
    rank["eligible"] = (
        rank["n_fit_ok"].eq(rank["n_dates"])
        & rank["max_condition"].le(plan["max_condition_number"])
        & rank["training_feature_coverage"].ge(plan["minimum_training_feature_coverage"])
        & rank["n_nonpositive"].eq(0)
        & np.isfinite(rank["mean_daily_rmse"])
    )
    return rank.sort_values(["mean_daily_rmse", "n_coefficients", "candidate_id"]).reset_index(drop=True)


def next_candidate(ranking, rejected, plan):
    remaining = ranking.loc[ranking["eligible"] & ~ranking["candidate_id"].isin(rejected)]
    if remaining.empty:
        raise ValueError("No candidate passes the development eligibility/stability rules.")
    cutoff = remaining["mean_daily_rmse"].min() * (1 + plan["tie_relative_tolerance"])
    tied = remaining.loc[remaining["mean_daily_rmse"].le(cutoff)]
    return tied.sort_values(["n_coefficients", "mean_daily_rmse", "candidate_id"]).iloc[0]["candidate_id"]


def feature_scales(baseline_full):
    scales = baseline_full.loc[baseline_full["fit_status"].eq("ok"), list(FEATURE_NAMES)].std(ddof=1)
    if not np.isfinite(scales).all() or scales.le(1e-12).any():
        raise ValueError("Baseline tuning features must have finite nonzero scale for stability screening.")
    return scales.to_dict()


def feature_sensitivity(training, full, scales):
    """Quantify sample perturbation on paired dates, preserving missing coverage."""
    joined = training.merge(full, on="date", suffixes=("_training", "_full"), validate="one_to_one")
    valid = joined["fit_status_training"].eq("ok") & joined["fit_status_full"].eq("ok")
    paired = joined.loc[valid]
    rows = []
    for feature in FEATURE_NAMES:
        delta = paired[f"{feature}_training"] - paired[f"{feature}_full"]
        rows.append({
            "feature": feature, "n_dates": len(joined), "n_paired": len(paired),
            "full_coverage": full["fit_status"].eq("ok").mean(),
            "training_coverage": training["fit_status"].eq("ok").mean(),
            "reference_std": scales[feature], "mean_shift": delta.mean(),
            "rms_change": np.sqrt(np.mean(delta**2)), "p95_absolute_change": delta.abs().quantile(0.95),
            "scaled_rms": np.sqrt(np.mean(delta**2)) / scales[feature],
            "scaled_p95": delta.abs().quantile(0.95) / scales[feature],
        })
    return pd.DataFrame(rows)


def stable_features(sensitivity, full, baseline_full, plan):
    """Coverage and perturbation rules are frozen in the pre-fit plan."""
    return bool(
        len(sensitivity) == len(FEATURE_NAMES)
        and sensitivity["scaled_rms"].le(plan["stability_rms_limit"]).all()
        and sensitivity["scaled_p95"].le(plan["stability_p95_limit"]).all()
        and sensitivity["training_coverage"].ge(plan["minimum_training_feature_coverage"]).all()
        and full["fit_status"].eq("ok").sum() >= baseline_full["fit_status"].eq("ok").sum()
        and full["condition_number"].notna().all()
        and full["condition_number"].le(plan["max_condition_number"]).all()
    )


def acceptance_check(scores, features, scales, plan):
    """Compare a locked candidate with baseline, without selecting new parameters."""
    metrics = aggregate_scores(scores, group="model_role").set_index("model_role")
    details = {}
    full_baseline = features.loc[features["model_role"].eq("baseline") & features["fit_role"].eq("all_eligible")]
    sensitivities = []
    for role in ("baseline", "selected"):
        training = features.loc[features["model_role"].eq(role) & features["fit_role"].eq("score_training")]
        full = features.loc[features["model_role"].eq(role) & features["fit_role"].eq("all_eligible")]
        sensitivity = feature_sensitivity(training, full, scales)
        sensitivity["model_role"] = role
        sensitivities.append(sensitivity)
        row = metrics.loc[role]
        numeric = bool(row.n_fit_ok == row.n_dates and row.n_nonpositive == 0 and row.max_condition <= plan["max_condition_number"])
        details[role + "_numerical_pass"] = numeric
        details[role + "_feature_pass"] = stable_features(sensitivity, full, full_baseline, plan)
    ratios = {name: float(metrics.loc["selected", name] / metrics.loc["baseline", name]) for name in ("mean_daily_rmse", "mean_daily_mae", "short_rmse")}
    details["selected_error_ratios"] = ratios
    details["selected_pass"] = bool(details["selected_numerical_pass"] and details["selected_feature_pass"] and all(np.isfinite(value) and value <= plan["acceptance_error_ratio"] for value in ratios.values()))
    details["baseline_pass"] = bool(details["baseline_numerical_pass"] and details["baseline_feature_pass"])
    return details, metrics.reset_index(), pd.concat(sensitivities, ignore_index=True)
