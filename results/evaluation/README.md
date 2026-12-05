# Evaluation results

Outputs of [the evaluation stage](../../evaluation/README.md), one folder per
model so that branches merge cleanly:

| Folder | Contents |
|---|---|
| [`splines/`](splines/README.md) | Spline surface reconstruction errors (shared by all regime models). |
| [`gaussian_hmm/`](gaussian_hmm/README.md) | Gaussian HMM evaluation runs ([protocol](../../docs/evaluation_protocol.md)). |
| [`msvar/`](msvar/README.md) | Regime-switching VAR(1) evaluation runs ([protocol](../../docs/evaluation_protocol_msvar.md)). |
| `comparison/` | Cross-model tables and figures (added after both models are merged). |

Inside each folder, every run is a versioned subfolder (`eval_v1`, …) with a
`run.json` recording its protocol commit, specification hash and input run IDs.
Runs are never overwritten. Generate outputs from saved results and processed
inputs only. Do not refit models to regenerate a figure.
