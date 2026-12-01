# Spline selection, confirmation, validation, and frozen specification

**Frozen candidate: `short9_x1e-06_t1e-06`.** Development-selected candidate passed both independent-date confirmation and 2024 validation acceptance screens.
The authoritative [frozen specification](../frozen_spec.json) contains exact knots,
penalties, coordinate units, feature definitions, support policy, and acceptance evidence.
The development candidate was locked in [development_selection.json](../development_selection.json)
before confirmation and validation option inputs were read.

## Experiment and selection

The [plan](../plan.json) was saved before fitting candidates. It compared 27
settings: cubic moneyness bases held fixed at 9; maturity bases of uniform 7,
uniform 9, or 9 with short-end interior knots at 14, 30, 60, 90, 180 days; and
independent axis penalties in {1e-6, 1e-4, 1e-2}. The equal-size uniform 9 control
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
had tuning mean daily RMSE 0.419 volatility percentage
points and passed the feature screen. The development choice was not reranked
using 2023 confirmation or 2024 outcomes. A predefined fallback to the original
baseline was available; it was not needed.

![Candidate grid](candidate_grid.png)

## Confirmation and 2024 validation

All errors below are **volatility percentage points**, not percentages of observed IV.
The primary score is mean daily RMSE; pooled RMSE gives more weight to dates
with more option observations. These are same-date surface-reconstruction errors,
not forecasts of future volatility. Both models use exactly the same held-out
coordinate groups on each date.

| Period | Dates | Held-out options | Model | Mean daily RMSE | Pooled RMSE | Mean daily MAE | 7–30d RMSE |
|---|---:|---:|---|---:|---:|---:|---:|
| confirmation | 81 | 97,551 | baseline | 0.789 | 0.799 | 0.477 | 1.192 |
| confirmation | 81 | 97,551 | selected | 0.300 | 0.307 | 0.204 | 0.444 |
| validation | 252 | 373,480 | baseline | 0.768 | 0.785 | 0.473 | 1.187 |
| validation | 252 | 373,480 | selected | 0.311 | 0.327 | 0.209 | 0.479 |

The development candidate improved mean daily validation RMSE by **59.4%**.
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
was 0.0062, and its largest scaled 95th-percentile
change was 0.0132, across confirmation and
validation. Coverage was complete. These are engineering sensitivity screens,
not confidence intervals or proof of true feature accuracy.

The [feature-shift table](feature_shifts_from_baseline.csv) separately measures
systematic changes between the two bases. March 2020 curvature is negative on
18 of 22 dates under the original baseline and 19
of 22 under the candidate. Its sign is not rejected by the unchanged feature
policy. The graph distinguishes basis changes from sensitivity to withholding
options; the latter is much smaller here. Dense short-end knots improved surface
errors without removing every feature that requires economic interpretation.

![March 2020 feature check](march2020_features.png)

## Frozen settings and remaining limits

The accepted surface uses degree 3, 9 moneyness
bases and 9 maturity bases, penalties
`penalty_x=1e-06` and `penalty_t=1e-06`, and
`ridge=1e-10`. Exact knots are stored in the specification; IV and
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
