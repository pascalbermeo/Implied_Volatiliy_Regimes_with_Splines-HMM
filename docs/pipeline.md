# Pipeline and shared interfaces

This document connects the four project parts. It is a reviewable starting point
for the team, not a completed specification for unimplemented models.

**Established:** the folder layout, verified processed dataset, existing
columns and split labels, and the responsibilities of the four stages.
**Implemented:** daily spline fits, held-out predictions, feature extraction,
and completed basis/penalty selection with separate confirmation and full 2024
validation. The version 1 spline specification is frozen and has been applied
to all 2,514 study dates, with a complete feature handoff.
**Still open:** HMM settings,
HMM output serialization, and consolidated evaluation protocols.

The HMM, evaluation, and root runner scripts remain explicit placeholders.
Internal helper design is left to each stage's implementer.

## Responsibilities

| Part | Reads | Produces | Does not repeat |
|---|---|---|---|
| Data preparation | External monthly exports and their JSON sidecars. | Existing `data/processed/` tables and quality reports. | Model fitting. |
| Spline surfaces and features | Cleaned monthly options, selecting `fit_eligible`. | Daily surface fits, diagnostics, held-out predictions, and daily features. | Raw cleaning or forward-price matching. |
| HMM regime modeling | The agreed daily feature table. | Candidate fits, saved transformations, model summaries, and dated state outputs. | Surface fitting or raw cleaning. |
| Evaluation and interpretation | Saved spline/HMM outputs and relevant processed underlying history. | Comparison tables, figures, and interpretation. | Training models merely to reproduce a figure. |

The spline pilot runs through `splines/run_splines.py`. The future root runner will
coordinate splines, HMM, and evaluation using the committed prepared data.
Rebuilding raw-data preparation remains an explicit, separate operation.

## Existing input: prepared data

The full schema and cleaning rules are in the [data guide](../data/README.md).
The model stages should consume these existing fields rather than derive a
second, potentially inconsistent version of them.

| Input | Fields relevant to the next stages |
|---|---|
| `data/processed/options/YYYY-MM.parquet` | `date`, `optionid`, `split`, `fit_eligible`, `log_moneyness`, `maturity_years`, `implied_volatility`; other quote and contract fields remain available. |
| `data/processed/underlying_daily.parquet` | `date`, `split`, `close`, `log_return`, `realized_volatility_21d`; initial lookback rows are included. |
| `data/processed/quality/daily_summary.csv` | Expected study dates and retained/fitting counts, plus coverage over all cleaned observations. |

Option rows are uniquely identified by `(secid, date, optionid)`. The initial
spline sample uses `fit_eligible == True`: 7-365 effective days, absolute
log-moneyness at most 0.30, and the recorded put/call selection. Read monthly
files and group by date rather than requiring the whole option dataset in memory.

Reuse the existing `split` column:

| Label | Period | Intended role |
|---|---|---|
| `lookback` | June-August 2015, underlying history only. | Initialize trailing volatility. |
| `development` | September 2015-December 2023. | Estimation and development. |
| `validation` | January-December 2024. | Model and setting selection. |
| `evaluation` | January-August 2025. | Final held-out assessment. |

Fit learned transformations using the applicable training portion only. Select
settings without using the final evaluation outcomes. Any later refit policy
must be explicit; a model refitted on more dates must remain distinguishable from
the model used to report held-out performance.

## Implemented first spline pilot

Run `python splines/run_splines.py --month 2015-09` from the repository root.
Only development months, September 2015 through December 2023, are accepted.
The default destination is `results/splines/pilot_YYYY-MM/`; use a new
`--output-dir` for repeat experiments. Existing nonempty output folders are
never overwritten. The runner processes one monthly file and retains every
date listed for that month in the prepared daily summary.

The baseline uses cubic tensor-product B-splines with 9 moneyness bases and 7
maturity bases, clamped boundaries and uniform interior knots on
`[-0.30, 0.30] × [7/365, 1]`. Coordinates stay in their existing units. For the
9-by-7 coefficient matrix C, the fitting objective is:

```text
mean((observed_iv - fitted_iv)^2)
  + 1e-4 * ||D2_x C||_F^2
  + 1e-4 * ||C D2_t.T||_F^2
  + 1e-10 * ||C||_F^2
```

Observation weights are equal. D2 denotes second coefficient differences,
not a derivative in physical coordinates. The small explicit ridge stabilizes
the penalty nullspace; regularized-system condition numbers are saved.
These penalty settings are fixed for the pilot, with no selection on its holdout.
Later tuning needs inner training folds or separate development tuning dates,
followed by validation before the final evaluation period is used.

Approximately 20% of each day's distinct `(log_moneyness, maturity_years)`
coordinates are held out, with duplicate coordinates kept together. Strata
combine each exact maturity level with moneyness bins bounded by
`[-0.30, -0.10, -0.025, 0.025, 0.10, 0.30]`. Date/seed-dependent hashes rank
coordinate groups without using IV; the default seed is 6416. Each stratum
keeps at least one training coordinate. Singletons stay in training, so the
realized holdout fraction can differ from 20%.

Two fits are saved per date: `score` excludes held-out observations and alone
generates their predictions; `features` refits all eligible observations to
summarize the day's surface. Both use the same fixed settings. The saved
training-mean-IV predictor provides a simple constant surface comparison.
Errors describe same-date option fitting, not forecasting performance.

Each pilot folder contains:

| File | Existing pilot contents |
|---|---|
| `run.json` | Run ID, settings, exact knots, coefficient order, feature version, seeds, source/input/artifact hashes, package versions, and completion status. |
| `surface_fits.npz` | Dated scoring and feature coefficient matrices, knots, and degree; failed fits remain NaN. Load without pickle. |
| `daily_features.parquet` | Partial feature table, with dates, original split, run ID, status, and four features. |
| `fit_diagnostics.csv` | Sample sizes, fit errors, condition numbers, anchor-support flags, and explicit failure reasons. |
| `heldout_predictions.parquet` | Contract/date IDs, coordinates, original split, observed IV, scoring-fit IV, training-mean baseline, local-support flag, run ID, and model role. |
| `summary.json` | Status counts, pooled option errors, equal-date mean errors, and baseline comparison. |

See the [spline guide](../splines/README.md) for the support policy and limitations.

### Development diagnostic review completed

The fixed baseline has now been run on September 2015 and eight additional
months chosen by a calendar rule before inspecting their outputs: March 2016,
June 2017, September 2018, December 2019, March 2020, June 2021, September 2022,
and December 2023. The [review report](../results/splines/development_review/README.md)
covers 190 dates, with valid feature rows on all dates. The pooled held-out
RMSE is 0.0104657 decimal IV. Options with 7–30 effective days contribute
79.45% of squared error while representing 33.94% of held-out observations.

The review uses saved results and adds no model fits. Basis settings, penalties,
feature formulas, and eligibility rules remain unchanged. It identifies
short-maturity flexibility and separate axis penalties as candidates for the
next controlled comparison, not as selected replacements. Inspect quote noise
and feature sensitivity as part of that comparison. Use inner training folds
or separate development tuning dates; then validate on 2024. Neither 2024 nor
2025 option data were used in this review. The sampled months are development
evidence for future changes, so their diagnostics cannot serve as independent
performance estimates of a replacement selected using them.

## Validated spline specification

The [comparison report](../results/splines/comparison_v1/report/README.md)
documents the completed 27-candidate experiment. Tuning used 170 dates in eight
reviewed development months; confirmation used 81 dates in January, April,
July, and October 2023; validation used all 252 dates of 2024. Grouped within-date
holdouts and separate dates provide a hierarchical assessment, not repeated
nested cross-validation. The development choice was locked before assessment.

The [frozen specification](../results/splines/frozen_spec.json) replaces the
historical pilot configuration for subsequent full-study work: cubic 9 × 9
bases, maturity interior knots at 14, 30, 60, 90, and 180 days, both coefficient
penalties 1e-6, ridge 1e-10. Domains, eligibility, equal weights, feature formulas,
and support policy are unchanged. Validation pooled held-out RMSE is 0.327
versus 0.785 volatility percentage points for the original baseline; equal-date
mean RMSE improved 59.4%. Numerical and feature-sensitivity screens passed on
all confirmation and validation dates. Negative March 2020 curvature persists.

This is a finite-grid choice with penalties at its lower boundary, not a global
optimum or an arbitrage-constrained model. The 2025 option period was untouched
during selection; the completed full-study run now evaluates it without retuning. Future revisions require a distinct experiment; do not adaptively
expand this grid and reuse 2024 as independent assessment. The monthly pilot
runner still reproduces historical defaults. `splines/run_full_study.py` loads
the frozen JSON explicitly and has generated the complete handoff.

## Proposed handoff: splines to HMM

**Implemented:** [daily_features.parquet](../results/splines/daily_features.parquet)
is the complete study handoff: one row per date, in chronological order, with
`date` as the unique key. It covers all 2,514 dates and preserves the original
split labels. Pilot and comparison subsets remain historical artifacts.

The [full-study report](../results/splines/full_study_v1/README.md) records coverage,
errors by split, and numerical diagnostics. The canonical
[fit diagnostics](../results/splines/fit_diagnostics.csv) and
[handoff manifest](../results/splines/daily_features_manifest.json) identify the
fit conditions and provenance. The run folder retains dated scoring and
feature coefficients and monthly held-out option predictions. Scoring fits
exclude held-out coordinate groups; feature fits use all eligible same-date
observations. Evaluation-year settings were fixed before loading those options.

The table also stores `run_id` (monthly fit), `study_run_id`, `candidate_id`, and
`feature_definition_version`. No scaling, imputation, or HMM fitting is applied.

The frozen model implements these fields using h = 0.05, t1 = 30/365,
t2 = 90/365, and the all-eligible fitted IV surface f(x, t):

| Proposed field | Intended meaning | Status |
|---|---|---|
| `date` | Original observation date, retaining all study dates. | Reuse existing date convention. |
| `split` | Original chronological split label. | Preserve the input label. |
| `fit_status` | Feature extraction result. | Pilot: `ok`, `no_eligible_data`, `fit_failed`, `unsupported_features`, or `invalid_feature_predictions`. |
| `atm_level` | f(0, t1), decimal annualized IV. | Implemented pilot definition. |
| `downside_skew` | [f(-h, t1) - f(0, t1)] / h, IV per unit log-moneyness; positive means higher downside IV. | Implemented finite-difference definition. |
| `curvature` | [f(-h, t1) - 2f(0, t1) + f(h, t1)] / h², IV per squared log-moneyness. | Implemented finite-difference definition. |
| `term_structure` | [f(0, t2) - f(0, t1)] / (t2 - t1), IV per maturity year. | Implemented pilot definition. |

The pilot also saves `run_id`. It requires each feature anchor's moneyness to
be inside the observed range at both neighboring maturity levels; an exact
observed maturity uses its own range. Support uses the actual feature-fitting
sample. All four features become missing if any anchor is unsupported or any
anchor IV is nonpositive/nonfinite. This checks interpolation support, not
local density or absence of arbitrage.

Use consistent feature definitions across dates. Preserve failed or unsupported
dates with an explicit status and missing feature values, rather than inventing
values or silently dropping rows. The team must agree how the HMM handles any
resulting sequence gaps before fitting; separated dates must not silently become
consecutive observations.

Alongside the feature table, save enough information to reconstruct a surface:
coefficients, basis definition (including knots and degrees), and fitting
settings. Also save fit diagnostics and the identifiers, observed IVs, and
predictions for held-out options needed by surface evaluation. The pilot uses
the historical artifacts listed above; the full-study run additionally saves
combined coefficient arrays and a manifest of monthly prediction files.
Document how held-out observations were selected and ensure their predictions
come from fits that excluded them.

These are model-derived outputs, not additional raw-data cleaning. Keep them
under `results/splines/` without copying the large cleaned option tables there.

## Proposed handoff: HMM to evaluation

Store HMM outputs under `results/hmm/`. Exact filenames and schemas are to be
agreed, but downstream evaluation needs:

- A model identifier and the candidate state count for each fitted model.
- Saved feature ordering, fitted scaling or other transformations, and model
  parameters sufficient to reproduce inference.
- Training/selection information, convergence diagnostics, and the settings and
  random seed used for each candidate fit.
- Dated regime assignments and state probabilities, preserving split labels and
  identifying which model generated them.
- Transition and emission parameters for interpretation and regime persistence.

State numbers are model-specific labels. Define and document any interpretation
or relabeling instead of assuming that state 0 means the same regime across fits.
Label the inference method and information used: filtered probabilities and
retrospective smoothed probabilities or Viterbi paths answer different questions.
Do not present future-informed retrospective labels as real-time predictions.

Underlying returns and realized volatility are available for interpretation.
They are not automatically additional HMM inputs; changing the input feature set
requires an explicit modeling decision.

## Evaluation and result handling

Store final metric tables and figures under `results/evaluation/<model>/<run>/`
(`splines`, `gaussian_hmm`, later `msvar`; see [evaluation/README.md](../evaluation/README.md)). Join daily
outputs to features and underlying history by date, not by row position, and
state how missing dates are treated in each comparison.

Surface evaluation uses held-out option predictions for RMSE/MAE. HMM comparison
uses the one-regime baseline and candidate regime models, with held-out
log-likelihood and appropriately computed AIC/BIC. These measures refer to
different modeling targets; do not treat surface error as HMM prediction error.
Persistence, expected regime duration, surface shape, and underlying volatility
support interpretation. Final formulas, aggregation rules, and plots remain to
be agreed in the evaluation stage.

Each modeling stage should retain the diagnostics and selection scores needed
to choose its settings. Evaluation consolidates saved outputs and documented
comparisons; it should not silently select settings using the final holdout or
rerun training when producing a plot.

Save the settings and model/run identifiers needed to distinguish results from
different experiments. Choose the detailed run-folder convention and which
generated artifacts to commit before publishing results. Spline pilot artifacts
are available under their run folders; HMM and consolidated evaluation result
folders still contain documentation only.

## Decisions to confirm before modeling

| Decision | Discuss with |
|---|---|
| Task ownership and runners for the full-study spline stage, HMM, and evaluation. | Whole team. |
| Implement the frozen feature formulas, units, anchors, and support policy in the full HMM handoff. | Spline and HMM implementers. |
| Consume the completed frozen-spline handoff and preserve its provenance and split labels. | HMM and evaluation implementers. |
| Feature scaling, sequence-gap handling, candidate state counts, emissions, and convergence checks. | HMM and evaluation implementers. |
| Filtered versus retrospective inference, state interpretation, and any refit policy. | HMM and evaluation implementers. |
| Output filenames/formats, run identifiers, scoring aggregation, and final plots. | Producers and consumers of each output. |

**HMM and evaluation decisions were agreed on 2026-12-05.** The model is frozen
as K3_full in [results/hmm/frozen_spec.json](../results/hmm/frozen_spec.json).
The refit policy (development + validation refit is primary), comparison models,
metrics, uncertainty, inference method per analysis and report outputs are
fixed in the approved [evaluation_protocol.md](evaluation_protocol.md).

Update this document when an interface decision is agreed, then keep the stage
READMEs consistent with it. Internal helper functions need not be standardized.
Changing an output column or its meaning should be discussed with its consumer
before integration. Pilot defaults do not assign task ownership or settle the
remaining full-study modeling choices.

The completed handoff has 2,513 valid feature rows; 2017-08-17 is retained with
`unsupported_features` and four missing values. All 2,514 surface scoring fits
succeeded. The HMM must handle that sequence gap explicitly.
