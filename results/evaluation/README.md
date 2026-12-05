# Evaluation results

Outputs of [the evaluation stage](../../evaluation/README.md), one folder per
model so that branches merge cleanly:

| Folder | Contents | Status |
|---|---|---|
| [`splines/`](splines/README.md) | Spline surface reconstruction errors (shared by all regime models). | `eval_v1` produced; reproduces the published `split_metrics.csv`. |
| [`gaussian_hmm/`](gaussian_hmm/README.md) | Gaussian HMM evaluation runs ([protocol](../../docs/evaluation_protocol.md)). | `eval_v1` (2025) produced on 2026-12-05 from commit `713e41a`, after the MS-VAR spec was frozen and committed (A1.8). |
| [`msvar/`](msvar/README.md) | Regime-switching VAR(1) evaluation runs ([protocol](../../docs/evaluation_protocol_msvar.md)). | `eval_v1` (2025) produced on 2026-12-05 from commit `0665e24`; dry runs go to the git-ignored `dry_run/`. |
| [`comparison/`](comparison/README.md) | Cross-model tables and figures. | `eval_v1` produced: MS-VAR K3 against the Gaussian HMMs (protocol §6). |

Inside each folder, every run is a versioned subfolder (`eval_v1`, …) with a
`run.json` recording its protocol commit, specification hash and input run IDs.
Runs are never overwritten. Generate outputs from saved results and processed
inputs only. Do not refit models to regenerate a figure.
