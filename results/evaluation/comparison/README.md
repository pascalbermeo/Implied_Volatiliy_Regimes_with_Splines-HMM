# Cross-model comparison on 2025

Produced by `evaluation/comparison/compare_models.py`
([protocol §6](../../../docs/evaluation_protocol_msvar.md), secondary comparisons).

It reads the two protocol runs, refits nothing, and pairs their daily one-step
predictive log-likelihoods on the same 165 evaluation dates (2025-01-02 to
2025-08-29). Both models use identical feature transforms (checked):

- [`msvar/eval_v1`](../msvar/eval_v1/README.md): commit `0665e24`, frozen spec `fd19ee8e…`;
- [`gaussian_hmm/eval_v1`](../gaussian_hmm/eval_v1/README.md): commit `713e41a`.

```bash
python evaluation/comparison/compare_models.py --output-dir results/evaluation/comparison/eval_v1
```

## `eval_v1` results

**Ranking by 2025 per-date predictive log-likelihood** (higher is better; selected rows):

| Model (parameter set) | Per date | Median day | Worst day |
|---|---:|---:|---:|
| **MS-VAR K3 (no_refit, primary)** | **1.807** | 2.470 | **−10.1** |
| VAR(1) (no_refit) | 0.131 | 1.595 | −61.5 |
| Gaussian HMM K4 (refit_dev_val, exploratory) | −2.243 | −1.828 | −11.1 |
| Gaussian HMM K3 (refit_dev_val, pre-registered primary) | −2.457 | −1.858 | −10.1 |
| Gaussian HMM K1 (refit_dev_val, no regimes) | −3.713 | −2.921 | −27.8 |

The Gaussian HMM evaluation's own VAR(1) reference matches the MS-VAR run's
VAR(1) to three decimals (0.131 and 0.140 per date). These are two independent
implementations.

**Paired comparisons (MS-VAR K3, no_refit, minus comparator)**, with
Newey–West lag-21 SEs, the block bootstrap and the pre-specified reading:

| Comparator | Role | Mean difference per date | NW SE | Ratio | MS-VAR better on |
|---|---|---:|---:|---:|---:|
| VAR(1) (no_refit) | **key comparison** (MS-VAR run) | **+1.676** | 0.552 | 3.0 | — |
| HMM K3 (refit_dev_val) | HMM pre-registered primary | **+4.263** | 0.210 | 20.3 | 160/165 days |
| HMM K3 (no_refit) | HMM sensitivity | +4.715 | 0.274 | 17.2 | 162/165 |
| HMM K4 (no_refit) | HMM exploratory | +4.453 | 0.369 | 12.1 | 160/165 |
| HMM K4 (refit_dev_val) | HMM exploratory (refit preview) | +4.049 | 0.254 | 15.9 | 161/165 |
| HMM K1 (refit_dev_val) | no regimes, no dynamics | +5.520 | 0.194 | 28.5 | 160/165 |

Every comparison reads **clear difference**.

## Reading

- **Dynamics matter most.** Adding day-to-day persistence (VAR(1)) gains about
  3.9 log-likelihood units per date over the no-regime Gaussian model.
- **Regimes on top of dynamics help further.** MS-VAR K3 adds +1.68 per date
  over VAR(1). The gain is concentrated on shock days: the MS-VAR's worst 2025
  day scores −10.1, against −61.5 for VAR(1) (the April 2025 tariff shock). Its
  `turbulent` and `crisis` regimes widen the shock distribution when markets
  start moving violently.
- **Regimes without dynamics (the Gaussian HMMs) are far behind both.** That
  is consistent with the within-regime serial correlation found during their
  development.

All numbers are one-step predictive log-likelihoods of the four standardized
spline features. They are not trading or option-pricing performance.
Retrospective regime labels are never used here.

Files: `ranking_2025.csv`, `paired_comparisons_2025.csv`,
`daily_scores_2025.csv`, `figures/cumulative_differences.{png,pdf}`,
`run.json` (input run IDs and hashes, git state, code hashes).
