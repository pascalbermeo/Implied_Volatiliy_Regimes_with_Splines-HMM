# MS-VAR evaluation results

These folders hold runs of `evaluation/msvar/run_evaluation.py`, following
[docs/evaluation_protocol_msvar.md](../../../docs/evaluation_protocol_msvar.md) §6:

| Folder | Contents |
|---|---|
| `eval_v1/` | The single 2025 run (Phase 7). It needs `--open-holdout`, a clean git tree and the team's go-ahead, and runs together with the Gaussian HMM evaluation. **Not produced yet.** |
| `dry_run/` | Rehearsals on 2024 (`--target-split validation`). Git-ignored and never committed. |

The models are K3 MS-VAR (`calm`, `turbulent`, `crisis`) and the plain VAR(1).
Each has three parameter sets from `results/msvar/refit_v1/`: `no_refit`
(primary), `update` and `full_refit`. Comparisons with the Gaussian HMMs are
made in `results/evaluation/comparison/` after both branches are merged.

No 2025 MS-VAR result has been computed or viewed.
