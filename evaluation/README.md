# Evaluation and interpretation

**Status: placeholders only.** This stage will use saved model outputs; no
metrics or figures have been generated. Shared output definitions and unresolved
choices are recorded in [docs/pipeline.md](../docs/pipeline.md).

## Responsibilities

| File | Intended responsibility |
|---|---|
| `evaluate_splines.py` | Assess held-out option IV predictions, including RMSE and MAE. |
| `evaluate_hmm.py` | Compare candidate regime models and summarize their persistence and characteristics. |
| `plot_results.py` | Produce figures for surface behavior, regimes, and interpretation. |
| `run_evaluation.py` | Coordinate the evaluation tables and figures. |

## Inputs and planned outputs

Read spline features, fit diagnostics, and held-out option predictions from
`results/splines/`; model summaries, parameters, and dated inference outputs from
`results/hmm/`; and `data/processed/underlying_daily.parquet` for interpretation.
Join daily series by date, never by row position.

Save final comparison tables and figures under
[results/evaluation/](../results/evaluation/). Specific filenames and figure
selections remain for review. Reuse fitting-stage selection summaries and saved
predictions rather than refitting models in this stage.

Surface RMSE/MAE and HMM likelihood answer different evaluation questions and
must be reported separately. Compare HMM held-out likelihood on the agreed
evaluation sample; calculate AIC/BIC using the appropriate fitted likelihood,
parameter count, and sample convention. Those definitions must be agreed before
implementation. Summaries may also include transition probabilities, expected
regime duration, surface-feature distributions, and underlying realized volatility.

Distinguish retrospective regime interpretation from any prospective evaluation:
outputs that use future observations must not be described as real-time signals.
Interpret associations without treating them as evidence of causation.

## Decisions before implementation

Agree on option-error aggregation, HMM comparison definitions, inference methods
used for each analysis, and the figures and tables needed for the report. Keep
final evaluation separate from choices made using validation data.

These choices are fixed in [docs/evaluation_protocol.md](../docs/evaluation_protocol.md),
approved by the team on 2026-12-05. Implement this stage against it. Open 2025
rows of the HMM outputs only through the single evaluation run it defines.

## Planned execution

From the repository root, the intended entry point is:

```text
python evaluation/run_evaluation.py
```

This command currently raises `NotImplementedError` and writes no results.
Command-line options will be defined during implementation. Use the shared
[requirements.txt](../requirements.txt) for Python dependencies.
