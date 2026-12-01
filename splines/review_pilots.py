"""Audit and summarize saved development pilots without fitting any models."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("atm_level", "downside_skew", "curvature", "term_structure")
MATURITY_BINS = [7, 14, 30, 60, 90, 180, 365]
MATURITY_LABELS = ["7–14", "15–30", "31–60", "61–90", "91–180", "181–365"]
MONEYNESS_BINS = [-0.3, -0.1, -0.025, 0.025, 0.1, 0.3]
MONEYNESS_LABELS = ["[-.30, -.10]", "(-.10, -.025]", "(-.025, .025]", "(.025, .10]", "(.10, .30]"]


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare_errors(frame):
    """Use prediction minus observed IV; bucket physical maturity in days."""
    result = frame.copy()
    numeric = result[["implied_volatility", "predicted_iv", "training_mean_iv", "log_moneyness", "maturity_years"]]
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Scored predictions must be finite; inspect failed-fit diagnostics separately.")
    result["month"] = result["date"].dt.strftime("%Y-%m")
    result["days_to_expiry"] = np.rint(result["maturity_years"] * 365).astype(int)
    if not np.allclose(result["maturity_years"] * 365, result["days_to_expiry"], atol=1e-10, rtol=0):
        raise ValueError("Expected whole effective maturity days from prepared inputs.")
    result["error"] = result["predicted_iv"] - result["implied_volatility"]
    result["absolute_error"] = result["error"].abs()
    result["squared_error"] = result["error"].pow(2)
    result["baseline_squared_error"] = (result["training_mean_iv"] - result["implied_volatility"]).pow(2)
    result["maturity_bucket"] = pd.cut(result["days_to_expiry"], MATURITY_BINS, labels=MATURITY_LABELS, include_lowest=True)
    # Tiny boundary deviations permitted by eligibility are assigned to edge bins.
    x = result["log_moneyness"]
    if ((x < -0.3 - 1e-12) | (x > 0.3 + 1e-12)).any():
        raise ValueError("Moneyness outside the prepared fitting domain.")
    result["moneyness_bucket"] = pd.cut(x.clip(-0.3, 0.3), MONEYNESS_BINS, labels=MONEYNESS_LABELS, include_lowest=True)
    if result[["maturity_bucket", "moneyness_bucket"]].isna().any().any():
        raise ValueError("Some observations were not assigned to diagnostic bins.")
    return result


def error_metrics(frame):
    """Report pooled errors and equal-date means as different quantities."""
    if frame.empty:
        raise ValueError("Cannot score an empty set of predictions.")
    daily = frame.groupby("date", observed=True)
    mse = float(frame["squared_error"].mean())
    baseline_mse = float(frame["baseline_squared_error"].mean())
    return {
        "n_options": len(frame), "n_dates": frame["date"].nunique(),
        "rmse": np.sqrt(mse), "mae": frame["absolute_error"].mean(),
        "bias": frame["error"].mean(),
        "mean_daily_rmse": np.sqrt(daily["squared_error"].mean()).mean(),
        "mean_daily_mae": daily["absolute_error"].mean().mean(),
        "baseline_rmse": np.sqrt(baseline_mse),
        "absolute_error_p95": frame["absolute_error"].quantile(0.95),
        "absolute_error_p99": frame["absolute_error"].quantile(0.99),
        "max_absolute_error": frame["absolute_error"].max(),
        "sse": frame["squared_error"].sum(),
        "support_fraction": frame["locally_supported"].mean(),
        "n_nonpositive": int(frame["predicted_iv"].le(0).sum()),
    }


def grouped_errors(frame, columns):
    """Keep only observed groups, with shares relative to all input predictions."""
    total_sse = frame["squared_error"].sum()
    records = []
    for key, group in frame.groupby(columns, observed=True, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        record = dict(zip(columns, key))
        record.update(error_metrics(group))
        record["option_share"] = len(group) / len(frame)
        record["sse_share"] = record["sse"] / total_sse if total_sse > 0 else 0.0
        records.append(record)
    return pd.DataFrame(records)


def load_pilots(plan, pilots_root):
    """Require completed, comparable runs and verify their recorded artifacts."""
    predictions, features, diagnostics, provenance = [], [], [], []
    months = [plan["existing_month"], *plan["additional_months"]]
    if len(set(months)) != len(months):
        raise ValueError("Review months must be distinct.")
    for month in months:
        if not "2015-09" <= month <= "2023-12":
            raise ValueError("Review is restricted to development months.")
        folder = Path(pilots_root) / f"pilot_{month}"
        metadata = json.loads((folder / "run.json").read_text())
        if metadata["month"] != month or metadata["status"] not in {"complete", "complete_with_failures"}:
            raise ValueError(f"Pilot is not complete for requested month: {folder}")
        for key in ("config", "seed", "feature_definition_version"):
            if metadata[key] != plan[key]:
                raise ValueError(f"Pilot {month} differs from the fixed review plan: {key}")
        for filename, digest in metadata["artifacts"].items():
            if file_hash(folder / filename) != digest:
                raise ValueError(f"Artifact checksum mismatch: {folder / filename}")
        required = {"heldout_predictions.parquet", "daily_features.parquet", "fit_diagnostics.csv", "surface_fits.npz", "summary.json"}
        if not required.issubset(metadata["artifacts"]):
            raise ValueError(f"Pilot {month} lacks the required artifact hashes.")
        # Historical outputs remain reviewable after the fitting code evolves.
        # Require the same recorded fitting sources across these baseline runs.
        if provenance and metadata["source_files"] != provenance[0]["source_files"]:
            raise ValueError(f"Pilot {month} used different fitting sources from the other pilots.")
        pred = pd.read_parquet(folder / "heldout_predictions.parquet")
        feat = pd.read_parquet(folder / "daily_features.parquet")
        diag = pd.read_csv(folder / "fit_diagnostics.csv", parse_dates=["date"])
        for table in (pred, feat, diag):
            if not table["split"].eq("development").all() or not table["date"].dt.strftime("%Y-%m").eq(month).all():
                raise ValueError(f"Unexpected split or date in pilot {month}.")
            if not table["run_id"].eq(metadata["run_id"]).all():
                raise ValueError(f"Mixed run identifiers in pilot {month}.")
            table["month"] = month
        if feat["date"].duplicated().any() or diag["date"].duplicated().any():
            raise ValueError(f"Duplicate feature/diagnostic dates: {month}")
        if set(feat["date"]) != set(diag["date"]) or not pred["date"].isin(feat["date"]).all():
            raise ValueError(f"Inconsistent date coverage in {month}.")
        if pred.duplicated(["secid", "date", "optionid"]).any() or not pred["model_role"].eq("score").all():
            raise ValueError(f"Invalid scoring rows: {month}")
        predictions.append(pred)
        features.append(feat)
        diagnostics.append(diag)
        provenance.append({"month": month, "run_id": metadata["run_id"], "run_json_sha256": file_hash(folder / "run.json"), "input_hashes": metadata["input_files"], "source_files": metadata["source_files"]})
    return (pd.concat(predictions, ignore_index=True), pd.concat(features, ignore_index=True),
            pd.concat(diagnostics, ignore_index=True), provenance)


def make_figures(monthly, maturity, cross, features, output_dir):
    """Export publication-friendly static figures using only saved outcomes."""
    # Keep Matplotlib's cache in a writable temporary folder on restricted hosts.
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "spline-review-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    index = np.arange(len(monthly))
    axes[0, 0].plot(index, 100 * monthly["rmse"], "o-", color="#156082", label="Spline")
    axes[0, 0].plot(index, 100 * monthly["baseline_rmse"], "s--", color="#888888", label="Daily constant IV")
    axes[0, 0].set(xticks=index, xticklabels=monthly["month"], ylabel="RMSE (volatility percentage points; log scale)", title="Same-date held-out errors by sampled month", yscale="log")
    axes[0, 0].tick_params(axis="x", rotation=45)
    axes[0, 0].legend(frameon=False)
    ordered = maturity.set_index("maturity_bucket").reindex(MATURITY_LABELS)
    axes[0, 1].bar(MATURITY_LABELS, ordered["rmse"] * 100, color="#156082")
    axes[0, 1].set(xlabel="Effective days to expiration", ylabel="RMSE (volatility percentage points)", title="Error by maturity, pooled across sampled months")
    pivot = cross.pivot(index="moneyness_bucket", columns="maturity_bucket", values="rmse").reindex(index=MONEYNESS_LABELS, columns=MATURITY_LABELS) * 100
    im = axes[1, 0].imshow(pivot.to_numpy(), cmap="YlOrRd", aspect="auto", vmin=0)
    axes[1, 0].set(xticks=np.arange(len(MATURITY_LABELS)), xticklabels=MATURITY_LABELS,
                   yticks=np.arange(len(MONEYNESS_LABELS)), yticklabels=MONEYNESS_LABELS,
                   xlabel="Effective days to expiration", ylabel="Log-moneyness", title="RMSE by surface region")
    for row in range(len(MONEYNESS_LABELS)):
        for column in range(len(MATURITY_LABELS)):
            value = pivot.iloc[row, column]
            if np.isfinite(value):
                axes[1, 0].text(column, row, f"{value:.2f}", ha="center", va="center", color="white" if value > np.nanmax(pivot) * 0.65 else "black", fontsize=9)
    fig.colorbar(im, ax=axes[1, 0], label="Volatility percentage points")
    axes[1, 1].bar(index, (1 - monthly["support_fraction"]) * 100, color="#d58b36")
    axes[1, 1].set(xticks=index, xticklabels=monthly["month"], ylabel="Held-out options outside local support (%)", title="Observed-domain coverage of held-out predictions")
    axes[1, 1].tick_params(axis="x", rotation=45)
    fig.suptitle("Fixed spline baseline: nine development-month pilots", fontsize=16)
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"error_diagnostics.{extension}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    titles = ["30-day ATM IV", "Downside skew", "Finite-difference curvature", "30-to-90-day term slope"]
    labels = ["Volatility percentage points", "IV / log-moneyness", "IV / log-moneyness²", "IV / maturity year"]
    for axis, name, title, label in zip(axes.flat, FEATURES, titles, labels):
        scale = 100 if name == "atm_level" else 1
        values = [features.loc[features["month"].eq(month), name].dropna().to_numpy() * scale for month in monthly["month"]]
        axis.boxplot(values, tick_labels=monthly["month"], widths=0.6, patch_artist=True,
                     boxprops={"facecolor": "#bbd6e4"}, medianprops={"color": "#16405b"})
        axis.set(title=title, ylabel=label)
        axis.tick_params(axis="x", rotation=45)
    fig.suptitle("Daily feature distributions; separate sampled months", fontsize=16)
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"feature_diagnostics.{extension}", dpi=180)
    plt.close(fig)
    return matplotlib.__version__


def markdown_table(frame, columns, labels):
    lines = ["| " + " | ".join(labels) + " |", "|" + "---|" * len(labels)]
    for row in frame[columns].itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{value:.3f}" if isinstance(value, (float, np.floating)) else str(value) for value in row) + " |")
    return "\n".join(lines)


def review(plan_path, pilots_root, output_dir):
    """Write diagnostics and a reproducible review of the predeclared months."""
    plan_path, output_dir = Path(plan_path), Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Choose a new or empty output folder: {output_dir}")
    plan = json.loads(plan_path.read_text())
    pred, feat, diag, provenance = load_pilots(plan, pilots_root)
    errors = prepare_errors(pred)
    monthly = grouped_errors(errors, ["month"])
    for month in monthly["month"]:
        selected = monthly["month"].eq(month)
        dates = diag.loc[diag["month"].eq(month)]
        feature_rows = feat.loc[feat["month"].eq(month)]
        monthly.loc[selected, "n_expected_dates"] = len(dates)
        monthly.loc[selected, "n_eligible"] = dates["n_eligible"].sum()
        monthly.loc[selected, "n_features_ok"] = feature_rows["fit_status"].eq("ok").sum()
        monthly.loc[selected, "max_score_condition"] = dates["score_condition_number"].max()
        monthly.loc[selected, "max_feature_condition"] = dates["feature_condition_number"].max()
    tables = {
        "monthly_summary.csv": monthly,
        "error_by_maturity.csv": grouped_errors(errors, ["maturity_bucket"]),
        "error_by_moneyness.csv": grouped_errors(errors, ["moneyness_bucket"]),
        "error_by_support.csv": grouped_errors(errors, ["locally_supported"]),
        "error_by_maturity_moneyness.csv": grouped_errors(errors, ["maturity_bucket", "moneyness_bucket"]),
        "error_by_month_maturity.csv": grouped_errors(errors, ["month", "maturity_bucket"]),
        "daily_diagnostics.csv": diag.merge(grouped_errors(errors, ["date"]), on="date", how="left", validate="one_to_one"),
        "worst_options.csv": errors.nlargest(50, "absolute_error"),
        "worst_options_each_month.csv": errors.sort_values("absolute_error", ascending=False).groupby("month", sort=True).head(10).sort_values(["month", "absolute_error"], ascending=[True, False]),
    }
    feature_summary = []
    for month, group in feat.groupby("month", sort=True):
        for name in FEATURES:
            values = group[name].dropna()
            feature_summary.append({"month": month, "feature": name, "n_valid": len(values), "n_missing": group[name].isna().sum(), "minimum": values.min(), "median": values.median(), "maximum": values.max(), "std": values.std(ddof=1)})
    tables["feature_summary.csv"] = pd.DataFrame(feature_summary)
    summary = {key: float(value) if isinstance(value, (np.floating, float)) else int(value) for key, value in error_metrics(errors).items()}
    short = errors["days_to_expiry"].le(30)
    downside = errors["log_moneyness"].le(-0.1)
    summary.update(
        n_months=len(monthly), n_expected_dates=len(diag), n_eligible=int(diag["n_eligible"].sum()),
        feature_status_counts={str(key): int(value) for key, value in feat["fit_status"].value_counts().items()},
        score_status_counts={str(key): int(value) for key, value in diag["score_fit_status"].value_counts().items()},
        n_supported=int(errors["locally_supported"].sum()),
        max_score_condition=float(diag["score_condition_number"].max()),
        max_feature_condition=float(diag["feature_condition_number"].max()),
        short_maturity_option_share=float(short.mean()),
        short_maturity_sse_share=float(errors.loc[short, "squared_error"].sum() / summary["sse"]),
        downside_sse_share=float(errors.loc[downside, "squared_error"].sum() / summary["sse"]),
        short_downside_option_share=float((short & downside).mean()),
        short_downside_sse_share=float(errors.loc[short & downside, "squared_error"].sum() / summary["sse"]),
        months=monthly["month"].tolist(),
        units="Errors in decimal annualized IV. Multiply by 100 for volatility percentage points.",
        assessment="Fixed-baseline diagnostic review of selected development months; no hyperparameter selection or full-study performance claim.",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(), "plan_sha256": file_hash(plan_path), "review_source_sha256": file_hash(__file__), "pilots": provenance}
    write_json(output_dir / "review_manifest.json", manifest)
    for filename, table in tables.items():
        table.to_csv(output_dir / filename, index=False)
    write_json(output_dir / "summary.json", summary)
    matplotlib_version = make_figures(monthly, tables["error_by_maturity.csv"], tables["error_by_maturity_moneyness.csv"], feat, output_dir)
    display = monthly.copy()
    display[["rmse", "mae", "baseline_rmse"]] *= 100
    display["support_fraction"] *= 100
    display["n_dates"] = display["n_dates"].astype(int)
    monthly_text = markdown_table(display, ["month", "n_dates", "rmse", "mae", "baseline_rmse", "support_fraction"], ["Month", "Scored dates", "RMSE (vpp)", "MAE (vpp)", "Constant RMSE (vpp)", "Supported (%)"])
    worst_day = tables["daily_diagnostics.csv"].sort_values("rmse", ascending=False).iloc[0]
    report = f"""# Development spline diagnostic review

The fixed baseline was assessed on {len(monthly)} calendar-selected months,
covering {len(diag):,} dates, {summary['n_eligible']:,} eligible observations,
and {len(errors):,} held-out options. Feature statuses: {summary['feature_status_counts']}.
Scoring statuses: {summary['score_status_counts']}.

The [review plan](../development_review_plan.json) fixed the extra months before
inspecting their results: one month per complete development year, rotating
March, June, September, and December, alongside the existing September 2015 pilot.
The same basis, penalties, seed, and feature definitions were used throughout.
No 2024 validation or 2025 evaluation option data were fitted or assessed.
This is calendar coverage, not a random sample or a full-study performance estimate.

## Error and support findings

Pooled held-out RMSE is **{100 * summary['rmse']:.3f} volatility percentage points**
(vpp), and pooled MAE is **{100 * summary['mae']:.3f} vpp**. The constant daily
training-mean-IV baseline has RMSE {100 * summary['baseline_rmse']:.3f} vpp.
Mean daily RMSE is {100 * summary['mean_daily_rmse']:.3f} vpp; this averages daily
RMSEs equally, whereas the pooled score weights individual options equally.
All rows, including observations outside local support, enter pooled scores.

{monthly_text}

Options with 7–30 effective days are {100 * summary['short_maturity_option_share']:.1f}%
of scored observations but contribute **{100 * summary['short_maturity_sse_share']:.1f}% of squared error**.
Log-moneyness at or below −0.10 accounts for {100 * summary['downside_sse_share']:.1f}%
of squared error. Their short-maturity intersection contains
{100 * summary['short_downside_option_share']:.1f}% of observations and contributes
{100 * summary['short_downside_sse_share']:.1f}% of squared error.
These shares describe this review sample; they are not population estimates.

Local support holds for {summary['n_supported']:,}/{len(errors):,} held-out options
({100 * summary['support_fraction']:.2f}%). There are {summary['n_nonpositive']}
nonpositive held-out predictions. Feature-support checks and positive anchor
values do not establish accuracy of the features or absence of surface arbitrage.
Largest regularized-system condition numbers are
{summary['max_score_condition']:.1f} for scoring fits and
{summary['max_feature_condition']:.1f} for feature fits.
The worst daily pooled RMSE is {100 * worst_day['rmse']:.3f} vpp on
{worst_day['date']:%Y-%m-%d}; see the saved daily and option-level diagnostics.

![Error and support diagnostics](error_diagnostics.png)

![Feature distributions](feature_diagnostics.png)

## Implications for the next modeling experiment

The present maturity basis places its first interior knot at 96.5 days, leaving
all 7–30-day observations in the first cubic segment. Concentrated short-end
errors motivate comparing denser short-maturity knots or a transformed maturity
coordinate, together with separate moneyness/maturity penalty settings.
This is a candidate explanation, not a demonstrated cause: extreme quote errors
and unequal observation noise also need inspection before changing weights or
exclusions. The largest-error rows are retained in `worst_options.csv` and
`worst_options_each_month.csv`; no outliers were removed in this assessment.

Feature formulas and all current fit settings remain unchanged. Before producing
the complete HMM feature table, compare candidate settings using inner training
holdouts or separate development tuning dates, then use 2024 for validation.
If this review informs the candidates, these months are development evidence;
their reported scores must not be reused as independent evidence for a selected
replacement model. Keep 2025 reserved for final assessment. Sequence-gap handling
and final feature definitions still need agreement before HMM implementation.

## Artifacts and reproduction

All metric CSVs use decimal annualized IV, with signed bias defined as predicted
minus observed IV. Maturity bins include their right endpoints; the first bin
includes 7 days. Moneyness bins follow the interval labels in the tables.
Tables include monthly and daily metrics, maturity/moneyness/support groups,
50 worst observations overall, 10 worst per month, and monthly feature summaries.
PNG figures have matching vector PDF versions for export. The manifest records
input run hashes, the plan and review-code hashes, and output hashes. The review
checks pilot output checksums and source/configuration consistency before use.
It reads saved model results and never refits models.

```bash
.venv/bin/python splines/review_pilots.py --output-dir results/splines/development_review_repeat
```

Existing nonempty output directories are protected. Missing monthly pilots must
first be run with `splines/run_splines.py --month YYYY-MM`, using the months in
the plan. Repeating the review does not read raw option tables or change pilots.
"""
    (output_dir / "README.md").write_text(report, encoding="utf-8")
    manifest.update(status="complete", matplotlib_version=matplotlib_version,
                    artifacts={path.name: file_hash(path) for path in sorted(output_dir.iterdir()) if path.name != "review_manifest.json"})
    write_json(output_dir / "review_manifest.json", manifest)
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"Saved diagnostic review to {output_dir}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "results/splines/development_review_plan.json")
    parser.add_argument("--pilots-root", type=Path, default=ROOT / "results/splines")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/splines/development_review")
    args = parser.parse_args()
    try:
        review(args.plan, args.pilots_root, args.output_dir)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
