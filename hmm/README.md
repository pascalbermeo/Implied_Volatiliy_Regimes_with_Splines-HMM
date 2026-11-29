# HMM regime modeling

**Status: placeholders only.** The daily-feature input and HMM outputs do not
exist yet. Implementation details and internal functions remain the author's
choice, subject to the shared interfaces in
[docs/pipeline.md](../docs/pipeline.md).

## Responsibilities

| File | Intended responsibility |
|---|---|
| `fit_hmm.py` | Fit candidate models and any training-only feature transformations; retain model parameters and selection summaries. |
| `infer_regimes.py` | Use saved models and transformations to calculate dated regime assignments and probabilities. |
| `run_hmm.py` | Coordinate model fitting and inference for this stage. |

## Inputs and planned outputs

The proposed input is `results/splines/daily_features.parquet`. Retain its dates,
chronological split labels, and fit status. Use only the agreed surface features
as HMM inputs. Underlying returns and realized volatility are available for
interpretation; including them as model inputs would require a separate decision.

Fit learned transformations, such as scaling, using training data and save them
with the model. Use validation data for selection and reserve the evaluation
period for the final assessment. Compare a one-regime baseline with models
containing two or more regimes; candidate counts and model details remain open.

Save model parameters, fitted transformations, candidate-model summaries, and
dated inference outputs under [results/hmm/](../results/hmm/). Artifact filenames
and serialization formats remain for review. Clearly identify the inference
method: filtered probabilities, smoothed probabilities, and decoded state paths
serve different purposes and should not be silently substituted for one another.

Do not silently drop failed feature dates and treat separated observations as
adjacent. Agree on sequence-gap handling before fitting or inference.

## Decisions before implementation

Agree on the feature columns and transformations, emission specification,
candidate state counts, initialization and selection rules, missing-date
handling, inference outputs, and state-label convention. Record the chosen
settings with each set of results.

## Planned execution

From the repository root, the intended entry point is:

```text
python hmm/run_hmm.py
```

This command currently raises `NotImplementedError` and writes no results.
Command-line options will be defined during implementation. Maintain dependencies
in the shared [requirements.txt](../requirements.txt).
