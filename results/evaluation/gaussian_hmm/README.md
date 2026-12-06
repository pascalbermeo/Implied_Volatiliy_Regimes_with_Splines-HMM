# Gaussian HMM evaluation results

Runs of `evaluation/gaussian_hmm/run_evaluation.py`, following
[docs/evaluation_protocol.md](../../../docs/evaluation_protocol.md) §5–§8 and
Amendment 1 (A1.8).

**The protocol run `eval_v1` (2025) was produced on 2026-12-05 from commit `713e41a`** on a clean tree with `--open-holdout`, after the MS-VAR specification was frozen and committed (A1.8). See [`eval_v1/README.md`](eval_v1/README.md).

- **`eval_v1/`** is the single 2025 run. It was held until the
  regime-switching VAR(1) specification was frozen and committed (A1.8), then
  produced once. The runner refuses the evaluation split unless
  `--open-holdout` is passed and the git working tree is clean, and it never
  overwrites an existing run.
- **`dry_run/`** (git-ignored) holds rehearsals on 2024 (`--target-split
  validation`). They read nothing dated after 2024-12-31, are labelled DRY RUN
  in their README, `run.json` and figures, and are never committed. Under
  `refit_dev_val`, 2024 was part of the refit sample, so their numbers are not
  out-of-sample.

## What a run contains

Each run (`eval_v1/` or a dry run) has its own generated `README.md` that
lists every file.

**Models**
- K3_full, pre-registered: `refit_dev_val` primary, `no_refit` sensitivity.
- K4_full, exploratory: draft spec v2 development parameters, plus the refit
  preview.
- Comparison models K1, K2 and K5, and the VAR(1) reference.

**Tables**

| Protocol | Tables |
|---|---|
| §5 | predictive log-likelihood (per split, per month, per date); paired differences with Newey–West SE, block bootstrap SE and the pre-specified reading |
| S1 | fit criteria |
| S2 | target-split regime shares, switches, durations, feature means; ATM-order check |
| S3 | forward 21-day RV by filtered state with HAC SEs; ordering check; D4 regression and Wald test |
| S4 | retrospective profiles, transition matrix, episode list; A1.6 check for K4 |
| K4 instability | A1.7 recurrence table, recomputed from `results/hmm/stability_v1/` |
| S5 | spline error summary, copied from [`../splines/eval_v1/`](../splines/README.md) |

**Figures** (PNG and PDF):
- regime timeline per model and parameter set;
- target-split filtered probabilities;
- forward realized volatility by state;
- example calm and stressed surfaces;
- `k_checks_v1` K-selection figures.

**`run.json`** records:
- the git commit and the approved protocol commit (`5f4f22c`);
- spec, code and input-file hashes;
- input run IDs;
- the D1 parameter policy;
- every input and saved-output check;
- the K4 stability verdict;
- package versions.

## 2024 dry run (not committed)

The last dry run, made on 2026-12-05, reproduced the saved HMM outputs exactly
(maximum difference 0) on all 10 model × parameter-set combinations. Every S1
log-likelihood matched its saved value. As a cross-check, K4 `no_refit` minus
K1 on 2024 came out at +0.60 per date with ratio 1.7, the figure quoted in
Amendment 1.
