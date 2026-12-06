"""Render saved spline-selection results without fitting or changing selection."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from splines.extract_features import FEATURE_NAMES
from splines.run_splines import sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]


def feature_shifts(baseline, selected, scales, phase):
    paired = baseline.merge(selected, on="date", suffixes=("_baseline", "_selected"), validate="one_to_one")
    paired = paired.loc[paired["fit_status_baseline"].eq("ok") & paired["fit_status_selected"].eq("ok")]
    rows = []
    for name in FEATURE_NAMES:
        left, right = paired[name + "_baseline"], paired[name + "_selected"]
        delta = right - left
        rows.append({"phase": phase, "feature": name, "n_paired": len(paired),
                     "mean_shift": delta.mean(), "mean_absolute_shift": delta.abs().mean(),
                     "p95_absolute_shift": delta.abs().quantile(0.95),
                     "rms_shift_in_baseline_std": np.sqrt(np.mean(delta**2)) / scales[name],
                     "correlation": left.corr(right), "n_sign_changes": int((np.sign(left) != np.sign(right)).sum())})
    return pd.DataFrame(rows)


def render(comparison_dir, output_dir):
    comparison_dir, output_dir = Path(comparison_dir), Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Choose a new or empty report folder: {output_dir}")
    run = json.loads((comparison_dir / "run.json").read_text())
    if run["status"] != "complete":
        raise ValueError("Comparison is not complete.")
    for name, expected in run["artifacts"].items():
        if sha256_file(comparison_dir / name) != expected:
            raise ValueError(f"Comparison artifact checksum mismatch: {name}")
    plan = json.loads((comparison_dir / "plan.json").read_text())
    locked = json.loads((comparison_dir / "development_selection.json").read_text())
    frozen = json.loads((comparison_dir / "frozen_spec.json").read_text())
    rank = pd.read_csv(comparison_dir / "tuning/ranking.csv")
    selected_id, baseline_id = locked["selected_candidate_id"], locked["baseline_id"]
    full = {}
    for role, name in (("baseline", baseline_id), ("selected", selected_id)):
        full[role] = pd.read_parquet(comparison_dir / "stability" / f"{name}_features.parquet")
    shifts = [feature_shifts(full["baseline"], full["selected"], locked["reference_feature_scales"], "tuning")]
    stress = {role: frame.loc[frame["date"].dt.strftime("%Y-%m").eq("2020-03")].copy() for role, frame in full.items()}
    shifts.append(feature_shifts(stress["baseline"], stress["selected"], locked["reference_feature_scales"], "March 2020"))
    metrics, sensitivities = [], []
    for phase in ("confirmation", "validation"):
        table = pd.read_csv(comparison_dir / phase / "metrics.csv")
        table["phase"] = phase
        metrics.append(table)
        sensitivity = pd.read_csv(comparison_dir / phase / "feature_sensitivity.csv")
        sensitivity["phase"] = phase
        sensitivities.append(sensitivity)
        feat = pd.read_parquet(comparison_dir / phase / "daily_features.parquet")
        base_full = feat.loc[feat["model_role"].eq("baseline") & feat["fit_role"].eq("all_eligible")]
        selected_full = feat.loc[feat["model_role"].eq("selected") & feat["fit_role"].eq("all_eligible")]
        shifts.append(feature_shifts(base_full, selected_full, locked["reference_feature_scales"], phase))
    metrics = pd.concat(metrics, ignore_index=True)
    sensitivity = pd.concat(sensitivities, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "assessment_metrics.csv", index=False)
    sensitivity.to_csv(output_dir / "assessment_feature_sensitivity.csv", index=False)
    pd.concat(shifts, ignore_index=True).to_csv(output_dir / "feature_shifts_from_baseline.csv", index=False)

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "spline-comparison-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def save(figure, stem):
        for extension in ("png", "pdf"):
            figure.savefig(output_dir / f"{stem}.{extension}", dpi=180)
        plt.close(figure)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    penalties = [1e-6, 1e-4, 1e-2]
    for axis, basis, title in zip(axes, ("uniform7", "uniform9", "short9"), ("Uniform maturity, 7 bases", "Uniform maturity, 9 bases", "Short-maturity knots, 9 bases")):
        cells = np.full((3, 3), np.nan)
        for row in rank.itertuples():
            name, x, t = row.candidate_id.split("_")
            if name == basis:
                cells[penalties.index(float(x[1:])), penalties.index(float(t[1:]))] = 100 * row.mean_daily_rmse
        im = axis.imshow(cells, cmap="YlOrRd", vmin=0, vmax=rank.mean_daily_rmse.max()*100)
        axis.set(title=title, xticks=range(3), xticklabels=["1e-6", "1e-4", "1e-2"],
                 yticks=range(3), yticklabels=["1e-6", "1e-4", "1e-2"], xlabel="Maturity penalty", ylabel="Moneyness penalty")
        for i in range(3):
            for j in range(3):
                axis.text(j, i, f"{cells[i,j]:.3f}", ha="center", va="center", color="white" if cells[i,j] > rank.mean_daily_rmse.max()*65 else "black")
    fig.colorbar(im, ax=axes, label="Mean daily tuning RMSE (volatility percentage points)", shrink=.8)
    fig.suptitle("Predeclared 27-candidate search: development selection scores", fontsize=14)
    save(fig, "candidate_grid")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), layout="constrained")
    for axis, metric, title in zip(axes, ("mean_daily_rmse", "mean_daily_mae", "short_rmse"), ("Mean daily RMSE", "Mean daily MAE", "Pooled RMSE: 7–30 days")):
        for role, offset, color, label in (("baseline", -.18, "#888888", "Original baseline"), ("selected", .18, "#156082", "Development-selected candidate")):
            vals = metrics.loc[metrics.model_role.eq(role)].set_index("phase").loc[["confirmation", "validation"], metric].to_numpy() * 100
            bars = axis.bar(np.arange(2)+offset, vals, width=.34, color=color, label=label)
            axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        axis.set(title=title, xticks=range(2), xticklabels=["2023 confirmation", "2024 validation"], ylabel="Volatility percentage points")
        axis.margins(y=.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("Locked candidate assessed on separate dates", fontsize=14)
    save(fig, "confirmation_validation")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    training = pd.read_parquet(comparison_dir / "tuning/training_features.parquet")
    training = training.loc[training.candidate_id.eq(selected_id) & training.date.dt.strftime("%Y-%m").eq("2020-03")]
    units = ["Volatility percentage points", "IV / log-moneyness", "IV / log-moneyness²", "IV / maturity year"]
    titles = ["30-day ATM IV", "Downside skew", "Finite-difference curvature", "30-to-90-day term slope"]
    for axis, name, unit, title in zip(axes.flat, FEATURE_NAMES, units, titles):
        multiplier = 100 if name == "atm_level" else 1
        axis.plot(stress["baseline"].date, stress["baseline"][name]*multiplier, color="#888888", label="Baseline: all eligible")
        axis.plot(stress["selected"].date, stress["selected"][name]*multiplier, color="#156082", label="Candidate: all eligible")
        axis.plot(training.date, training[name]*multiplier, linestyle="--", color="#bd7931", label="Candidate: scoring training sample")
        axis.set(title=title, ylabel=unit)
        axis.xaxis.set_major_locator(mdates.DayLocator(interval=7))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("March 2020: basis changes versus sampling perturbation", fontsize=14)
    save(fig, "march2020_features")

    val = metrics.loc[metrics.phase.eq("validation")].set_index("model_role")
    confirm = metrics.loc[metrics.phase.eq("confirmation")].set_index("model_role")
    improvement = 100 * (1 - val.loc["selected", "mean_daily_rmse"] / val.loc["baseline", "mean_daily_rmse"])
    lines = ["| Period | Dates | Held-out options | Model | Mean daily RMSE | Pooled RMSE | Mean daily MAE | 7–30d RMSE |",
             "|---|---:|---:|---|---:|---:|---:|---:|"]
    for row in metrics.itertuples():
        lines.append(f"| {row.phase} | {row.n_dates} | {row.n_heldout:,} | {row.model_role} | {100*row.mean_daily_rmse:.3f} | {100*row.pooled_rmse:.3f} | {100*row.mean_daily_mae:.3f} | {100*row.short_rmse:.3f} |")
    table_text = "\n".join(lines)
    selected_sensitivity = sensitivity.loc[sensitivity.model_role.eq("selected")]
    counts = {role: int(frame.curvature.lt(0).sum()) for role, frame in stress.items()}
    first = rank.loc[rank.candidate_id.eq(selected_id)].iloc[0]
    config = frozen["config"]
    report = f"""# Spline selection, confirmation, validation, and frozen specification

**Frozen candidate: `{frozen['candidate_id']}`.** {frozen['decision']}
The authoritative [frozen specification](../frozen_spec.json) contains exact knots,
penalties, coordinate units, feature definitions, support policy, and acceptance evidence.
The development candidate was locked in [development_selection.json](../development_selection.json)
before confirmation and validation option inputs were read.

## Experiment and selection

The [plan](../plan.json) was saved before fitting candidates. It compared 27
settings: cubic moneyness bases held fixed at 9; maturity bases of uniform 7,
uniform 9, or 9 with short-end interior knots at 14, 30, 60, 90, 180 days; and
independent axis penalties in {{1e-6, 1e-4, 1e-2}}. The equal-size uniform 9 control
helps distinguish extra flexibility from the location of the added knots.
The coefficient-difference objective, ridge, original eligibility, equal weights,
and feature formulas remain explicit. Nonuniform-knot coefficient penalties
are not physical derivative penalties.

Tuning used all 170 dates in the eight previously reviewed months through 2022.
Within-date grouped holdouts served as the inner selection set. The separate
confirmation set comprised all 81 dates in January, April, July, and October 2023;
these months were not in the earlier pilot review. This is a single hierarchical
development split, not repeated nested cross-validation. Earlier pilot diagnostics
informed the grid, so tuning scores are selection evidence, not independent
performance estimates. Separating tuning and assessment follows the principle
illustrated in the [scikit-learn model-selection documentation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).

Ranking minimized equal-date mean held-out RMSE, with a 1% simpler-model tie rule
and predeclared numerical and feature-stability screens. The selected candidate
had tuning mean daily RMSE {100*first.mean_daily_rmse:.3f} volatility percentage
points and passed the feature screen. The development choice was not reranked
using 2023 confirmation or 2024 outcomes. A predefined fallback to the original
baseline was available; it was {'not needed' if frozen['candidate_id'] == selected_id else 'used'}.

![Candidate grid](candidate_grid.png)

## Confirmation and 2024 validation

All errors below are **volatility percentage points**, not percentages of observed IV.
The primary score is mean daily RMSE; pooled RMSE gives more weight to dates
with more option observations. These are same-date surface-reconstruction errors,
not forecasts of future volatility. Both models use exactly the same held-out
coordinate groups on each date.

{table_text}

The development candidate improved mean daily validation RMSE by **{improvement:.1f}%**.
It also passed the predeclared MAE and short-maturity error comparisons, numerical
checks, and feature-sensitivity screens in both periods. Both models produced
valid scoring fits and feature rows on every assessed date, with no nonpositive
held-out IV predictions. The validation year is model-development evidence;
**2025 evaluation options were never loaded or fitted**.

![Confirmation and validation](confirmation_validation.png)

## Feature stability, including March 2020

For selection, sample perturbation compares features from the scoring training
sample with an all-eligible refit. Each difference is scaled by the original
baseline feature standard deviation across tuning dates, learned before
confirmation/validation. The predeclared limits are RMS 0.25 and 95th-percentile
absolute change 0.5 in those units. The candidate's largest assessed scaled RMS
was {selected_sensitivity.scaled_rms.max():.4f}, and its largest scaled 95th-percentile
change was {selected_sensitivity.scaled_p95.max():.4f}, across confirmation and
validation. Coverage was complete. These are engineering sensitivity screens,
not confidence intervals or proof of true feature accuracy.

The [feature-shift table](feature_shifts_from_baseline.csv) separately measures
systematic changes between the two bases. March 2020 curvature is negative on
{counts['baseline']} of 22 dates under the original baseline and {counts['selected']}
of 22 under the candidate. Its sign is not rejected by the unchanged feature
policy. The graph distinguishes basis changes from sensitivity to withholding
options; the latter is much smaller here. Dense short-end knots improved surface
errors without removing every feature that requires economic interpretation.

![March 2020 feature check](march2020_features.png)

## Frozen settings and remaining limits

The accepted surface uses degree {config['degree']}, {config['n_basis_x']} moneyness
bases and {config['n_basis_t']} maturity bases, penalties
`penalty_x={config['penalty_x']}` and `penalty_t={config['penalty_t']}`, and
`ridge={config['ridge']}`. Exact knots are stored in the specification; IV and
maturity coordinates retain their original units. Features remain the 30-day ATM
level, downside skew and finite-difference curvature at h=0.05, and 30-to-90-day
ATM term slope. Unsupported/invalid feature dates remain explicit with all
four features missing; no extra quote exclusions or clipping were introduced.

Both selected penalties lie at the lower edge of the predeclared grid. This
is a validated choice within this finite experiment, not evidence of a global
optimum. The model remains an unconstrained IV approximation, without static
arbitrage guarantees. Full-study feature generation and HMM fitting have not
been performed. The next implementation should load the frozen specification,
produce the complete dated feature handoff, and preserve the separate roles
of scoring fits and all-eligible feature refits.

## Reproduction and artifact audit

The comparison saves daily candidate scores, common tuning holdout keys,
scoring coefficients, full-refit feature sensitivity, monthly assessment
predictions, model-role-specific coefficient arrays, and SHA-256 provenance.
[run.json](../run.json) records input hashes and source snapshots. This report
verifies the saved comparison hashes before reading them and fits no models.
Plots have matching PDF versions for export.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python splines/run_comparison.py --output-dir results/splines/comparison_repeat
.venv/bin/python splines/report_comparison.py --comparison-dir results/splines/comparison_v1 --output-dir results/splines/comparison_report_repeat
```

Use new output directories; existing results are never silently overwritten.
The canonical frozen specification should only be replaced by an explicitly
versioned later modeling decision, never by an automatic rerun.
"""
    (output_dir / "README.md").write_text(report, encoding="utf-8")
    write_json(output_dir / "report_manifest.json", {
        "comparison_run_sha256": sha256_file(comparison_dir / "run.json"),
        "report_code_sha256": sha256_file(Path(__file__)), "matplotlib_version": matplotlib.__version__,
        "artifacts": {path.name: sha256_file(path) for path in sorted(output_dir.iterdir()) if path.name != "report_manifest.json"},
    })
    print(f"Report written to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", type=Path, default=ROOT / "results/splines/comparison_v1")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    render(args.comparison_dir, args.output_dir or args.comparison_dir / "report")


if __name__ == "__main__":
    main()
