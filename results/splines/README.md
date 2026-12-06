# Spline results

The [spline stage](../../splines/README.md) writes each development-only monthly
pilot to a separate directory, defaulting to `pilot_YYYY-MM/`. The runner
refuses to overwrite a nonempty directory. Keep the verified option tables in
`data/processed/`; do not copy them here.

| Artifact | Contents |
|---|---|
| `run.json` | Run ID, month, completion status, basis and knots, penalty settings, holdout seed/method, feature anchors/version, model roles, package versions, and SHA-256 input/source/artifact hashes. |
| `summary.json` | Date/row counts, fit-status counts, held-out RMSE/MAE, training-mean IV baseline errors, locally supported RMSE, and nonpositive prediction counts. |
| `surface_fits.npz` | Dates, knots, degree, and separate scoring/feature coefficient arrays with shape `(n_dates, 9, 7)` under default settings; unsuccessful fits remain NaN. Coefficient flattening is C order: x-major, maturity-minor. |
| `fit_diagnostics.csv` | Per-date fit statuses, errors, eligible/train/holdout counts, regularized-system condition numbers, training errors, holdout errors, and feature-anchor support flags where available. |
| `heldout_predictions.parquet` | Held-out option identifiers and coordinates, observed and predicted IV, the training-mean baseline, local support, run ID, and `model_role = score`. Every prediction comes from a fit that excluded its coordinate group. |
| `daily_features.parquet` | One row per expected date in the requested month: `date`, `split`, `run_id`, `fit_status`, `atm_level`, `downside_skew`, `curvature`, and `term_structure`. Features use a separate model refitted on all eligible observations. |

Read `run.json` before consuming outputs: its status is `running` until final
artifacts have been written, then `complete` or `complete_with_failures`.
Partial output can remain after an interrupted run; use a fresh directory to
rerun. Failed dates remain in the feature table with explicit status and
missing values. A successfully fitted surface can still have unavailable
features if the fixed anchors lack observed support or have invalid IV
predictions.

The summary distinguishes pooled option errors from equally weighted mean
daily errors. All IV prediction errors use decimal annualized volatility;
multiply by 100 for volatility percentage points. These are same-date held-out
option errors from a development pilot, not forecasting or final evaluation
results. These historical pilot settings predate the validated replacement documented below.

To generate the default pilot and run its tests from the repository root:

```bash
.venv/bin/python splines/run_splines.py --month 2015-09
.venv/bin/python -m unittest discover -s tests
```

Use `--output-dir` with a new directory to repeat an existing run, preserving
the same month and seed (`6416` by default). Run IDs and timestamps are unique
to each execution. See the [spline guide](../../splines/README.md) for formulas,
holdout rules, support checks, and limitations.

The monthly feature file is not the complete HMM handoff: HMM modeling,
evaluation, and the root pipeline runner remain placeholders. Consult the
[pipeline guide](../../docs/pipeline.md#proposed-handoff-splines-to-hmm) before
assembling or consuming a study-wide feature dataset.

## First pilot: September 2015

The saved [pilot summary](pilot_2015-09/summary.json) covers 21 dates and 58,375
eligible observations. All 21 scoring fits and all 21 daily feature rows
succeeded. The 10,900 held-out option observations gave:

| Measure | Decimal annualized IV | Volatility percentage points |
|---|---:|---:|
| Pooled RMSE | 0.0100301 | 1.00301 |
| Pooled MAE | 0.00560362 | 0.560362 |
| Training-mean constant baseline RMSE | 0.0970266 | 9.70266 |

Of the held-out observations, 10,692 passed the local support check; their
RMSE was 0.00980505. The remaining 208 still count in the pooled scores and
are flagged in the saved predictions. There were no nonpositive held-out IV
predictions. These are initial development results under fixed settings;
they do not establish final model selection or performance on later periods.

## Nine-month development review

The [diagnostic report](development_review/README.md) adds eight pilots under
the same fixed settings, following the predeclared
[calendar sampling plan](development_review_plan.json). Together, the nine
months contain 914,773 eligible observations across 190 dates. All 190 dates
produced scoring fits and four features. The review includes 171,718 held-out
predictions, with pooled RMSE **1.047 volatility percentage points**, MAE
**0.631**, and constant daily-IV baseline RMSE **9.866**.

The main finding is concentration of error at short maturities: 7–30-day
options are 33.94% of held-out observations but contribute 79.45% of squared
error. March 2020 has the largest monthly RMSE, 1.808 percentage points.
Local support holds for 98.40% of scored observations; unsupported observations
account for only 5.45% of squared error. No held-out predictions are nonpositive.
Largest regularized-system condition numbers are about 13,907 for scoring fits
and 13,779 for feature fits.

The report contains [error plots](development_review/error_diagnostics.png),
[feature plots](development_review/feature_diagnostics.png), matching vector
PDFs, metric tables, and a provenance manifest. Reproduce it with
`python splines/review_pilots.py --output-dir results/splines/development_review_repeat`.
All sampled months are development evidence. Neither 2024 nor 2025 was used
in that historical review; the subsequent comparison uses 2024 validation.

### Quote context and feature sensitivity

The [quote-context table](development_quote_context.csv) joins the three largest
absolute errors in each reviewed month to prepared option records on
`(secid, date, optionid)`. Its [provenance file](development_quote_context.json)
records source hashes, matched fields, and the selection rule. All nine source
file hashes match those recorded when fitting the pilots. No quote is removed
or reweighted by this audit.

Many selected large errors involve small option prices and wide relative
bid/ask spreads: 22 of these 27 observations have relative spreads of at least
50%. This is a selected extreme-error sample, not an estimate for all options.
However, the largest error is a locally supported, nearly ATM seven-day option
on March 13, 2020: observed IV 0.843457 versus predicted IV 0.626199. Its
relative quote spread is about 4.49%, so wide relative spreads alone do not
explain every large error.

The extracted curvature is negative on 18 of 22 March 2020 dates and one
September 2022 date. This is a feature to check for sensitivity to basis and
penalty choices; its sign alone does not make the feature invalid. The current
feature-support status checks coverage and positive anchor IV, not feature
accuracy.

The subsequent controlled comparison is complete; see below.

## Validated and frozen specification

The [comparison report](comparison_v1/report/README.md) includes the candidate
grid, assessment errors, feature sensitivity, March 2020 plots, and exportable
PDFs. The [frozen specification](frozen_spec.json) is an identical copy of
[the experiment specification](comparison_v1/frozen_spec.json).

The selected model uses 9 × 9 cubic bases, maturity interior knots at 14, 30,
60, 90, and 180 days, penalties 1e-6 on both axes, and ridge 1e-10. Selection
compared 27 candidates on 170 tuning dates. The choice was locked before
confirmation and validation, with no subsequent reranking.

| Assessment | Dates | Held-out options | Baseline pooled RMSE | Selected pooled RMSE |
|---|---:|---:|---:|---:|
| Separate 2023 confirmation | 81 | 97,551 | 0.799 | 0.307 |
| Full 2024 validation | 252 | 373,480 | 0.785 | 0.327 |

Errors are volatility percentage points. Mean daily validation RMSE improved
59.4%; all numerical and feature-stability checks passed. March 2020 curvature
remains negative on 19 of 22 dates, versus 18 under the original basis. This
sign is documented, not filtered. Both chosen penalties lie at the grid's lower
edge; the accepted model is a finite-grid choice, not a global optimum.

`comparison_v1/plan.json` records the prospective plan;
`development_selection.json` records the locked choice; `run.json` hashes input
files, source snapshots, and results. Phase folders save daily scores, feature
rows, coefficient arrays, and paired held-out predictions. The report verifies
these hashes before rendering and has its own artifact manifest.

At the end of selection, 2025 remained untouched. The completed full-study
run below now applies the frozen model to that period without retuning.

## Complete daily feature handoff

The [full-study report](full_study_v1/README.md) summarizes the frozen model on
all 2,514 study dates. The canonical [daily_features.parquet](daily_features.parquet)
is ready for the HMM stage; [fit_diagnostics.csv](fit_diagnostics.csv) supplies
coverage, errors, conditioning, and support checks. The
[handoff manifest](daily_features_manifest.json) hashes both files and identifies
the full-study run.

The run folder `full_study_v1/` retains the frozen JSON, code snapshots,
`surface_fits.npz`, `split_metrics.csv`, `coverage_issues.csv`, and all 120
monthly output folders. `prediction_manifest.json` maps months to separate
held-out predictions. No consolidated prediction file is required: readers can
stream the monthly files. `audit.json` reports independent reconstruction of
saved predictions and features, calendar reconciliation, and checksum checks.

The combined coefficient arrays have shape `(2514, 9, 9)` for each fit role,
with matching dates and exact knots. Handoff rows retain original split labels,
monthly `run_id`, `study_run_id`, frozen `candidate_id`, and feature version.
The 2025 errors are final same-date reconstruction results, not forecasts.
Settings were fixed before that period was loaded. HMM fitting and scaling are
separate next steps.

The completed handoff has 2,513 valid feature rows; 2017-08-17 is retained with
`unsupported_features` and four missing values. All 2,514 surface scoring fits
succeeded. The HMM must handle that sequence gap explicitly.
