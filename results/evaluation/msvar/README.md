# MS-VAR evaluation results

These folders hold runs of `evaluation/msvar/run_evaluation.py`, following
[docs/evaluation_protocol_msvar.md](../../../docs/evaluation_protocol_msvar.md) §6:

| Folder | Contents |
|---|---|
| [`eval_v1/`](eval_v1/README.md) | The single 2025 run (Phase 7), produced on 2026-12-05 from commit `0665e24` on a clean tree with `--open-holdout`. MS-VAR K3 minus VAR(1): +1.676 per date (3.0 NW SE). |
| `dry_run/` | Rehearsals on 2024 (`--target-split validation`). Git-ignored and never committed. |

The models are K3 MS-VAR (`calm`, `turbulent`, `crisis`) and the plain VAR(1).
Each has three parameter sets from `results/msvar/refit_v1/`: `no_refit`
(primary), `update` and `full_refit`. Comparisons with the Gaussian HMMs are
made in `results/evaluation/comparison/` after both branches are merged.

Cross-model results are in [`../comparison/`](../comparison/README.md).
