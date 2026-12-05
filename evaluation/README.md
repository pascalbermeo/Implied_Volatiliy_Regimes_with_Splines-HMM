# Evaluation and interpretation

**Status: shared helpers in `common/` implemented and tested; model and spline evaluations are placeholders.** This stage reads saved model
outputs and never refits models. Each regime model has its own folder, so that
evaluations developed on separate branches merge without touching the same files.

## Layout

| Folder | Owner | Responsibility |
|---|---|---|
| `common/` | shared | Model-agnostic helpers, implemented (`tests/test_evaluation_common.py`): `metrics.py` (`paired_comparison`, `newey_west_se`, `moving_block_bootstrap_se`, protocol §5 `reading`) and `realized_vol.py` (`forward_realized_vol`). |
| `splines/` | shared | `evaluate_splines.py`: held-out option IV errors for the frozen spline surfaces. The same for every regime model. |
| `gaussian_hmm/` | branch `hmm-modeling` | Gaussian-emission HMM: `evaluate_hmm.py`, `plot_results.py`, `run_evaluation.py`. Protocol: [docs/evaluation_protocol.md](../docs/evaluation_protocol.md). |
| `msvar/` | branch `msvar-modeling` | MS-VAR: `evaluate_msvar.py`, `plot_results.py`, `run_evaluation.py` (implemented; 2024 dry run only). Protocol: [docs/evaluation_protocol_msvar.md](../docs/evaluation_protocol_msvar.md). |

Outputs mirror this layout under [results/evaluation/](../results/evaluation/README.md):
`results/evaluation/splines/<run>/`, `results/evaluation/gaussian_hmm/<run>/`
and `results/evaluation/msvar/<run>/`. Runs are versioned folders (`eval_v1`,
`eval_v2`, …) and are never overwritten.

## Conventions for adding a model (merge without conflicts)

- **Fitting code and results:** put them in a new top-level folder and its
  results folder (for the VAR model, `msvar/` and `results/msvar/`). Do not
  edit `hmm/` or `results/hmm/`.
- **Evaluation code:** put it in `evaluation/<model>/` and write only to
  `results/evaluation/<model>/`.
- **Protocol:** keep a separate file, `docs/evaluation_protocol_<model>.md`.
  The existing `docs/evaluation_protocol.md` is the Gaussian HMM protocol.
- **Shared helpers:** treat `common/` and `splines/` as read-only from model
  branches. Changes go through their own small pull request, so two branches
  never edit them at the same time.
- **Cross-model comparisons:** after both branches are merged, add a separate
  folder (e.g. `evaluation/comparison/` → `results/evaluation/comparison/`).
- **Shared docs:** expect small, easy conflicts in status tables (root
  `README.md`, this table). Add rows; do not rewrite other models' rows.

## Rules for every model

- Join daily series by date, never by row position.
- Surface RMSE/MAE and regime-model likelihoods answer different questions;
  report them separately.
- Label inference methods. Filtered probabilities are real-time; smoothed
  probabilities and Viterbi paths are retrospective and never described as
  signals.
- **The 2025 holdout is opened only by a model's single, protocol-defined
  evaluation run**, after that model's specification is frozen and committed.
- Describe associations as associations, not causal effects.

## Planned execution

From the repository root (all currently raise `NotImplementedError`):

```text
python evaluation/splines/evaluate_splines.py
python evaluation/gaussian_hmm/run_evaluation.py
```

Command-line options will be defined during implementation. Use the shared
[requirements.txt](../requirements.txt).
