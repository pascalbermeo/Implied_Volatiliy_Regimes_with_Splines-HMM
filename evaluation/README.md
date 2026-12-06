# Evaluation and interpretation

**Status:**
- **Shared helpers** (`common/`): implemented and tested.
- **Spline evaluation** (`splines/`): implemented and run. [`results/evaluation/splines/eval_v1/`](../results/evaluation/splines/README.md) reproduces every published value.
- **Gaussian HMM evaluation** (`gaussian_hmm/`): implemented and tested, with a 2024 dry run. Its single 2025 run was produced on 2026-12-05 (`results/evaluation/gaussian_hmm/eval_v1`, commit `713e41a`), after the regime-switching VAR(1) specification was frozen and committed (A1.8).

This stage reads saved model outputs and never refits regime models. The one
exception is the VAR(1) reference, which the protocol places in this stage.
Each regime model has its own folder, so evaluations developed on separate
branches merge without touching the same files.

## Layout

| Folder | Owner | Responsibility |
|---|---|---|
| `common/` | shared | Model-agnostic helpers (`tests/test_evaluation_common.py`): `metrics.py` (`paired_comparison`, `newey_west_se`, `moving_block_bootstrap_se`, protocol §5 `reading`) and `realized_vol.py` (`forward_realized_vol`). |
| `splines/` | shared | `evaluate_splines.py`: held-out option IV errors for the frozen spline surfaces (protocol S5). The same for every regime model. |
| `gaussian_hmm/` | branch `hmm-modeling` | Gaussian-emission HMM: `evaluate_hmm.py`, `plot_results.py`, `run_evaluation.py`. Protocol: [docs/evaluation_protocol.md](../docs/evaluation_protocol.md). |
| `msvar/` | branch `msvar-modeling` | MS-VAR: `evaluate_msvar.py`, `plot_results.py`, `run_evaluation.py`; 2025 run `eval_v1` produced. Protocol: [docs/evaluation_protocol_msvar.md](../docs/evaluation_protocol_msvar.md). |
| `comparison/` | branch `msvar-modeling` | `compare_models.py`: pairs the MS-VAR and Gaussian HMM 2025 runs (protocol §6 secondary comparisons). |

Outputs mirror this layout under [results/evaluation/](../results/evaluation/README.md):
`results/evaluation/splines/<run>/`, `results/evaluation/gaussian_hmm/<run>/`
and `results/evaluation/msvar/<run>/`. Runs are versioned folders (`eval_v1`,
`eval_v2`, …) and are never overwritten.

## Spline evaluation (`splines/evaluate_splines.py`)

```bash
python evaluation/splines/evaluate_splines.py            # writes results/evaluation/splines/eval_v1/
python evaluation/splines/evaluate_splines.py --output-dir results/evaluation/splines/eval_v2
```

- **Input:** only the `model_role = score` predictions of
  `results/splines/full_study_v1/`, streamed one month at a time from the files
  in `prediction_manifest.json`. Each file's SHA-256 is checked against its
  monthly `run.json`, and that file is checked against the manifest.
- **Metrics:** errors are reported in volatility points:
  - pooled RMSE and MAE;
  - mean daily RMSE and MAE;
  - 7–30-day RMSE;
  - RMSE on supported coordinates;
  - the constant daily-IV baseline;
  - bias.

  They are broken down by split, and by split × maturity × moneyness bucket
  (bucket edges from `splines/review_pilots.py`).
- **Check:** the recomputed split metrics must equal
  `results/splines/full_study_v1/split_metrics.csv` (relative tolerance 1e-10;
  counts exact). Otherwise nothing is written.

## Gaussian HMM evaluation (`gaussian_hmm/`)

```bash
python evaluation/gaussian_hmm/run_evaluation.py --target-split validation   # dry run on 2024
python evaluation/gaussian_hmm/run_evaluation.py --open-holdout              # the 2025 run, only after A1.8 lifts the hold
python evaluation/gaussian_hmm/plot_results.py --run-dir <run folder>        # redraw figures for a run without figures/
```

### Models (A1.8)

| Model | Status | Parameter sets |
|---|---|---|
| `K3_full` | **pre-registered** | `refit_dev_val` primary (D1 = b), `no_refit` sensitivity, both from `results/hmm/refit_v1/` |
| `K1_full`, `K2_full`, `K5_full` | comparison models (K1 required baseline, K2/K5 sensitivity D3) | same files; development fits are the `hmm_v3` ones (checked) |
| `VAR1` | persistence reference (D2) | fitted here (below) |
| `K4_full` | **exploratory** | `no_refit` = draft spec v2 development parameters; `refit_dev_val` = the full refit in `results/hmm/refit_v2_preview/` (a further exploratory view whose regimes are reorganized). Its A1.7 instability (`results/hmm/stability_v1/`) is reported alongside. |

### VAR(1) reference

- **Model:** `y_t = c + A y_{t-1} + e_t` on the standardized features (30
  parameters), using the development scaler of `results/hmm/frozen_spec.json`.
- **Estimation:** least squares on consecutive pairs inside the fit splits.
  Pairs touching the missing date 2017-08-17 are excluded, which leaves 2,094
  development pairs and 2,346 development + validation pairs. Σ is the
  conditional MLE.
- **Fit sample by parameter set:** development for `no_refit`, development +
  validation for `refit_dev_val`.
- **Predictive density:**
  - one step ahead on ordinary dates;
  - two steps ahead on the day after the missing date;
  - the stationary density on the first date.

### Analyses

All analyses use the window that ends on the last date of the target split.

| Protocol | Output tables |
|---|---|
| §5 predictive log-likelihood | `predictive_loglik_by_split`, `_monthly`, `_daily`; `paired_differences` (K3 vs K1, K2, K5, VAR(1); K4 vs K1, K2, K3, K5, VAR(1)), with Newey–West lag 21, the block bootstrap and the pre-specified reading |
| S1 fit criteria | `fit_criteria`: log-likelihood, AIC and BIC on each parameter set's fit sample, cross-checked against the saved values |
| S2 regime behaviour (filtered) | `regime_shares_target`, `regime_switches_target`, `regime_durations_target`, `regime_feature_means_target`, `atm_order_check_target` |
| S3 forward realized volatility | `forward_rv_by_state` (HAC SEs from a state-dummy regression), `forward_rv_ordering`, `forward_rv_regression` and `_tests` (D4) |
| S4 retrospective | `retrospective_profile`, `transition_matrix`, `transition_checks` (A1.6, K4), `episodes_retrospective` |
| K4 instability | `k4_stability`, `k4_stability_summary` (A1.7 rule recomputed from `stability_v1/states.csv`) |

### Figures

- regime timelines;
- target-split filtered probabilities;
- forward realized volatility by state;
- example calm and stressed surfaces;
- the `k_checks_v1` K-selection figures.

### Labels

Every table carries `model`, `model_status`, `parameter_set`, `inference` and
`period`. Filtered results are labelled real-time; smoothed and Viterbi results
are labelled retrospective.

### Integrity safeguards

- **Truncated inputs:** features and the underlying history are cut at the
  target split's last date before any recursion runs.
- **Filtered reads:** saved `regimes.parquet` and `predictive_loglik.parquet`
  are read with a row filter on `split`, so later rows are never loaded.
- **Checks against saved outputs:** recomputed predictive log-likelihoods and
  filtered probabilities must equal the saved ones on the window. Saved
  smoothed and Viterbi values depend on later data, so they are compared only
  when the window covers the whole saved sequence.
- **Guarded 2025 run:** `--target-split evaluation` (the default) requires
  `--open-holdout` and a clean git working tree. The run is built in
  `<output>.partial/` and renamed only on success.
- **Dry runs:**
  - they go to `results/evaluation/gaussian_hmm/dry_run/` (git-ignored);
  - an `eval_v*` folder name is refused;
  - under `refit_dev_val`, 2024 is in-sample, so dry-run numbers are not
    out-of-sample.
- **Provenance:** `run.json` records:
  - the git commit (`git rev-parse HEAD`) and the approved protocol commit;
  - spec and code hashes;
  - input run IDs and file hashes;
  - all checks;
  - package versions.

## Tests

```bash
python -m unittest discover -s tests
```

`tests/test_evaluation_gaussian_hmm.py` and `tests/test_evaluation_splines.py`
use synthetic data only. They cover:
- window truncation and the row-filtered reader;
- VAR(1) estimation and its one-step, two-step and stationary densities;
- HAC regression against `newey_west_se`;
- the ordering and episode logic;
- a full synthetic evaluation, including that results do not change when
  later-split data change;
- the saved-output check, including detection of an altered value;
- the A1.7 stability table and the runner guard;
- the spline evaluation's streamed aggregation.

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
  `predictive_loglik_daily.csv` in each run gives the daily scores to pair.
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

Use the shared [requirements.txt](../requirements.txt).
