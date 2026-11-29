# Pipeline and shared interfaces

This document connects the four project parts. It is a reviewable starting point
for the team, not a completed specification for unimplemented models.

**Established:** the folder layout, the verified processed dataset, its existing
columns and split labels, and the responsibilities of the four stages.
**Proposed:** the model-output names and fields described below.
**Still open:** exact feature formulas, model settings, output serialization,
and the evaluation protocols listed at the end. Confirm those choices before
implementing or consuming the corresponding output.

Internal functions are left to each implementer. The placeholder scripts contain
only a purpose/input/output description and an explicit error on direct
execution. They produce no model results and do not define mandatory function
signatures or working command-line options.

## Responsibilities

| Part | Reads | Produces | Does not repeat |
|---|---|---|---|
| Data preparation | External monthly exports and their JSON sidecars. | Existing `data/processed/` tables and quality reports. | Model fitting. |
| Spline surfaces and features | Cleaned monthly options, selecting `fit_eligible`. | Daily surface fits, diagnostics, held-out predictions, and daily features. | Raw cleaning or forward-price matching. |
| HMM regime modeling | The agreed daily feature table. | Candidate fits, saved transformations, model summaries, and dated state outputs. | Surface fitting or raw cleaning. |
| Evaluation and interpretation | Saved spline/HMM outputs and relevant processed underlying history. | Comparison tables, figures, and interpretation. | Training models merely to reproduce a figure. |

Each implemented stage should have its own runner. The future root runner will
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

## Proposed handoff: splines to HMM

The proposed main handoff is `results/splines/daily_features.parquet`. It is a
planned file, not an existing artifact. The intended unit is one row per study
date, in chronological order, with `date` as the unique key.

| Proposed field | Intended meaning | Status |
|---|---|---|
| `date` | Original observation date, retaining all study dates. | Reuse existing date convention. |
| `split` | Original chronological split label. | Preserve the input label. |
| `fit_status` | Whether feature extraction succeeded; failed dates remain explicit. | Values and failure handling to agree. |
| `atm_level` | At-the-money surface level. | Column name, reference maturity, and formula to confirm. |
| `downside_skew` | Downside shape of the fitted surface. | Column name, coordinates, formula, and units to confirm. |
| `curvature` | Curvature of the fitted surface. | Column name, coordinates, formula, and units to confirm. |
| `term_structure` | Change in surface level across maturity. | Column name, reference maturities, formula, and units to confirm. |

Use consistent feature definitions across dates. Preserve failed or unsupported
dates with an explicit status and missing feature values, rather than inventing
values or silently dropping rows. The team must agree how the HMM handles any
resulting sequence gaps before fitting; separated dates must not silently become
consecutive observations.

Alongside the feature table, save enough information to reconstruct a surface:
coefficients, basis definition (including knots and degrees), and fitting
settings. Also save fit diagnostics and the identifiers, observed IVs, and
predictions for held-out options needed by surface evaluation. Their filenames
and storage formats remain open. Document how the held-out observations were
selected and ensure their predictions come from fits that excluded them.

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

Store final metric tables and figures under `results/evaluation/`. Join daily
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
generated artifacts to commit before publishing results. The current result
folders contain READMEs only, with no fabricated data, models, or metrics.

## Decisions to confirm before modeling

| Decision | Discuss with |
|---|---|
| Task ownership and a minimal way to run each stage. | Whole team. |
| Daily-feature column names, formulas, units, maturity anchors, and unsupported-domain policy. | Spline and HMM implementers. |
| Surface basis, penalty selection, weighting, and within-date holdout design. | Spline and evaluation implementers. |
| Feature scaling, sequence-gap handling, candidate state counts, emissions, and convergence checks. | HMM and evaluation implementers. |
| Filtered versus retrospective inference, state interpretation, and any refit policy. | HMM and evaluation implementers. |
| Output filenames/formats, run identifiers, scoring aggregation, and final plots. | Producers and consumers of each output. |

Update this document when an interface decision is agreed, then keep the stage
READMEs consistent with it. Internal helper functions need not be standardized.
Changing an output column or its meaning should be discussed with its consumer
before integration. No task ownership or open modeling choice is assigned by
the placeholder files themselves.
