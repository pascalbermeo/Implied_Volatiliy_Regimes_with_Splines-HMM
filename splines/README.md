# Spline surfaces and features

**Status: spline specification validated and frozen.** See the
[comparison report](../results/splines/comparison_v1/report/README.md) and
[frozen specification](../results/splines/frozen_spec.json). The historical
monthly runner retains its original 9 × 7 pilot defaults. The full-study runner now applies this configuration to all 2,514 dates and
publishes the complete feature handoff. HMM modeling remains to implement.

| File | Responsibility |
|---|---|
| `fit_surfaces.py` | Construct the basis, solve penalized daily fits, and assign reproducible option holdouts. |
| `extract_features.py` | Check observed support and calculate fixed-coordinate features. |
| `run_full_study.py` | Apply the frozen model to all 120 months, retain every date, and publish the complete feature handoff. |
| `audit_full_study.py` | Verify hashes, dates, all saved predictions, feature reconstruction, and reproduction of the locked 2024 model. |
| `run_splines.py` | Validate monthly inputs, fit separate scoring and feature models, and save auditable artifacts. |
| `model_selection.py` | Define the candidate grid, phase plan, ranking, and acceptance screens. |
| `run_comparison.py` | Tune, confirm, validate, and freeze with saved coefficients and provenance. |
| `report_comparison.py` | Render the saved comparison without refitting. |
| `review_pilots.py` | Audit saved development pilots and export error tables, feature diagnostics, and PNG/PDF figures without refitting. |

## Inputs and execution

Use the shared [requirements.txt](../requirements.txt), including SciPy 1.16.3
for fitting and Matplotlib 3.10.7 for diagnostic figures.
From the repository root:

```bash
.venv/bin/python splines/run_splines.py --month 2015-09
```

The defaults are month `2015-09`, seed `6416`, and output directory
`results/splines/pilot_2015-09`. The CLI also accepts `--seed` and `--output-dir`.
Choose a new or empty output directory for each run; existing results are not
overwritten. For example, to reproduce the numerical results separately:

```bash
.venv/bin/python splines/run_splines.py --month 2015-09 --seed 6416 --output-dir results/splines/pilot_2015-09_repeat
.venv/bin/python -m unittest discover -s tests
```

The runner accepts development months from `2015-09` through `2023-12` only.
It reads `fit_eligible == True` from
`data/processed/options/YYYY-MM.parquet`, using `log_moneyness`,
`maturity_years`, and `implied_volatility` as the two coordinates and response.
It checks dates, split labels, unique option identifiers, and daily eligible
counts against `data/processed/quality/daily_summary.csv`. Every expected date
is retained, including dates with failed fits or missing features. See the
[data guide](../data/README.md) for units and eligibility rules.

## Pilot surface and holdout

Each daily surface uses a cubic tensor-product B-spline basis with 9 basis
functions in log-moneyness and 7 in maturity. Knots are clamped at the fixed
domain boundaries, with uniformly spaced interior knots in the physical
coordinates `x in [-0.3, 0.3]` and `T in [7/365, 1]` years. There are 63
coefficients, stored as a `(9, 7)` matrix `C`; flattening uses C order,
x-major and maturity-minor. Predictions outside the fixed domain are rejected,
apart from a numerical boundary tolerance of `1e-12`.

The fit minimizes:

```text
mean((observed_iv - fitted_iv)^2)
  + 1e-4 * ||D2x C||_F^2
  + 1e-4 * ||C D2t.T||_F^2
  + 1e-10 * ||C||_F^2
```

`D2x` and `D2t` take second differences of coefficients. These are coefficient
penalties, not integrals of physical-coordinate second derivatives; in
particular, the clamped basis need not give zero penalty for an affine surface
in physical coordinates. Basis evaluation uses SciPy's
[BSpline implementation](https://docs.scipy.org/doc/scipy-1.16.3/reference/generated/scipy.interpolate.BSpline.html).
The penalties and tiny ridge are fixed provisional
values, with no tuning against the pilot holdout. A fit requires at least 63
observations and at least four distinct values on each coordinate axis.

For each date, the holdout groups identical `(log_moneyness, maturity_years)`
coordinates together, so duplicate coordinates cannot occur on both sides of
the split. Strata cross exact observed maturities with fixed moneyness bins
bounded by `[-0.3, -0.1, -0.025, 0.025, 0.1, 0.3]`. For each stratum containing
`g > 1` coordinate groups, the holdout takes
`min(g - 1, max(1, floor(0.2 * g)))` groups; singletons remain in training.
Thus the actual held-out row fraction can differ from 20%. Hash rankings depend
only on coordinates, date, and seed, making assignments independent of input
row order and observed IV.

Two models are fitted independently on each date:

- The scoring model excludes held-out coordinates. Its saved predictions,
  RMSE, and MAE measure same-date option interpolation. A training-mean IV
  baseline is also saved.
- The feature model refits all eligible observations for that date. Only this
  model supplies the daily features.

## Feature definitions and support

Let `s(x, T)` be the feature model, `h = 0.05`, `T30 = 30/365`, and
`T90 = 90/365`. IV is decimal annualized volatility and maturity is in years.

| Column | Definition | Interpretation and units |
|---|---|---|
| `atm_level` | `s(0, T30)` | 30-day ATM IV, decimal annualized volatility. |
| `downside_skew` | `(s(-h, T30) - s(0, T30)) / h` | Downside IV premium per unit log-moneyness; positive when downside IV is higher. |
| `curvature` | `(s(-h, T30) - 2*s(0, T30) + s(h, T30)) / h^2` | Symmetric finite-difference curvature, IV per squared log-moneyness. |
| `term_structure` | `(s(0, T90) - s(0, T30)) / (T90 - T30)` | 30-to-90-day ATM slope, IV per year of maturity. |

Each feature anchor must lie within the observed moneyness range at both
neighboring observed maturity slices. At an exact observed maturity, only
that slice's range is required. This prevents extrapolation across the
irregular observed domain, but does not guarantee dense observations inside
the bracketing rectangle.

If any of the four anchors lacks support, all four features are missing and
`fit_status` is `unsupported_features`. Nonfinite or nonpositive anchor
predictions give `invalid_feature_predictions`. Other statuses are `ok`,
`no_eligible_data`, and `fit_failed`. Diagnostics retain individual anchor
support flags and fit errors. Held-out predictions separately record whether
they have local support in the scoring model's training observations.

## Artifacts and limits

Each run writes `run.json`, `summary.json`, `surface_fits.npz`,
`fit_diagnostics.csv`, `heldout_predictions.parquet`, and
`daily_features.parquet`; see [the artifact guide](../results/splines/README.md).
Metadata records basis knots, settings, seed, model roles, feature version,
package versions, and input/source/artifact hashes. Run identifiers and
timestamps differ between executions even when numerical results reproduce.

This pilot does not establish optimal knots or penalties, enforce positivity
or static no-arbitrage constraints across the surface, forecast future dates,
or evaluate HMM regimes. Held-out options on the same date are not independent
future observations. Aggregate error is reported both pooled across options
and averaged across dates, with a separate supported-observation RMSE and a
count of nonpositive predictions. Review these diagnostics and support gaps
before expanding the run. The monthly `daily_features.parquet` is a pilot
artifact, not the complete study-date handoff required for HMM modeling.

## Development diagnostic review

The [review plan](../results/splines/development_review_plan.json) selects the
existing September 2015 pilot plus March 2016, June 2017, September 2018,
December 2019, March 2020, June 2021, September 2022, and December 2023.
The additional months were fixed before inspecting outcomes, following a
calendar rule: one month per complete development year, rotating quarters.
These are calendar-spread diagnostics, not a random sample or an estimate of
full-study performance. All nine pilots use the unchanged settings above.

The [completed review](../results/splines/development_review/README.md) covers
190 dates and 171,718 held-out observations. All dates produced scoring fits
and features. Short maturities account for most squared error, and motivated the completed comparison below.
Once these diagnostics inform model changes, the reviewed months are
development evidence, not independent assessment of the replacement model.
At that review stage, 2024 and 2025 were unused; the subsequent comparison uses
2024 for validation and preserves 2025 for evaluation.

To reproduce the review from saved pilots in a new directory:

```bash
.venv/bin/python splines/review_pilots.py --output-dir results/splines/development_review_repeat
```

The review checks pilot artifact hashes, source versions, configurations, seed,
feature version, and date/split consistency. It writes monthly/daily errors,
maturity/moneyness/support breakdowns, worst-option tables, feature summaries,
and two figures in PNG and PDF formats. It never refits models. Any missing
pilot must first be generated with the monthly runner. A separate
[quote-context audit](../results/splines/README.md#quote-context-and-feature-sensitivity)
joins selected large errors to their original prepared quote records.

## Completed comparison and frozen model

The comparison tested 27 combinations: 7 or 9 uniform maturity bases, or 9
maturity bases with interior knots at 14, 30, 60, 90, and 180 days; independently
varying each axis penalty over 1e-6, 1e-4, and 1e-2. Moneyness retains 9 cubic
bases. Selection used grouped option holdouts on 170 development dates, followed
by confirmation on 81 separate 2023 dates and validation on all 252 dates of
2024. The choice was locked before either assessment period was read.

The accepted configuration is `short9_x1e-06_t1e-06`: 81 coefficients, degree 3,
short-end maturity knots, both penalties 1e-6, and ridge 1e-10. Eligibility,
weights, feature formulas, support checks, and score/refit separation are
unchanged. Both penalties are at the grid boundary; this is a validated finite-grid
choice, not a global optimum. March 2020 negative curvature persists and is
reported explicitly. No 2025 option observations were loaded.

Reproduce into fresh folders:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python splines/run_comparison.py --output-dir results/splines/comparison_repeat
.venv/bin/python splines/report_comparison.py --comparison-dir results/splines/comparison_repeat
```

The full-study runner loads the frozen configuration explicitly, equivalent to:

```python
import json
from pathlib import Path
from splines.fit_surfaces import SplineConfig
spec = json.loads(Path("results/splines/frozen_spec.json").read_text())
config = SplineConfig(**spec["config"])
```

The root specification is an identical copy of the immutable experiment's
`comparison_v1/frozen_spec.json`. Partial comparison feature tables are not the
complete HMM input.

## Full-study feature generation

The completed [full-study run](../results/splines/full_study_v1/README.md) applies
the frozen configuration from September 2015 through August 2025. No model
selection occurs in this runner. The 2025 period is now used for final
same-date surface-reconstruction evaluation, with settings fixed beforehand.
Earlier reports saying 2025 was untouched describe the selection stage.

The canonical [daily feature table](../results/splines/daily_features.parquet)
contains one chronological row per study date, original split labels, explicit
status, four features, monthly and study run IDs, candidate ID, and feature
version. [Diagnostics](../results/splines/fit_diagnostics.csv) retain sample
counts, scoring errors, condition numbers, and support flags. The
[handoff manifest](../results/splines/daily_features_manifest.json) identifies
the run and hashes both canonical files.

The run folder contains combined coefficient arrays, split-specific errors,
coverage issues, source snapshots, and all monthly scoring predictions. Feature
fits use all eligible observations on each date; predictions used for evaluation
come only from the separate fits that excluded held-out coordinate groups.
Missing or unsupported dates remain explicit; do not silently bridge gaps in an
HMM sequence. No feature scaling is fitted here.

Reproduce into a fresh directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python splines/run_full_study.py --output-dir results/splines/full_study_repeat
```

The initial run used `--publish-handoff` to create the canonical files. This
option refuses to replace existing handoffs. Interrupted runs retain their
partial monthly artifacts; restart in a new directory. The monthly pilot CLI
remains development-only and preserves its historical defaults.

The completed handoff has 2,513 valid feature rows; 2017-08-17 is retained with
`unsupported_features` and four missing values. All 2,514 surface scoring fits
succeeded. The HMM must handle that sequence gap explicitly.
