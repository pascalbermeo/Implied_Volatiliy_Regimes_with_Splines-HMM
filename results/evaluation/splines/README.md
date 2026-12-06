# Spline evaluation results

Runs of `evaluation/splines/evaluate_splines.py` (protocol S5). They hold
held-out option IV errors for the frozen spline specification, computed from
the saved scoring predictions in `results/splines/full_study_v1/`. Every
regime model shares them. They are surface-reconstruction errors and are never
mixed with HMM likelihoods.

## `eval_v1`

```bash
python evaluation/splines/evaluate_splines.py
```

- **Input:** 2,515,577 held-out predictions (`model_role = score`) in 120
  monthly files, streamed one month at a time. Each file is checked against its
  monthly `run.json` and the prediction manifest.
- **Check passed:** the recomputed split metrics reproduce all 39 published
  values in `results/splines/full_study_v1/split_metrics.csv`. The largest
  absolute difference is 1.1e-16 in decimal IV.
- **No refitting:** these 2025 errors were already published by the spline
  stage, after its settings were frozen.

Errors in volatility points:

| Split | Dates | Held-out options | Pooled RMSE | Pooled MAE | Mean daily RMSE | 7–30-day RMSE | Supported RMSE | Constant daily-IV baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| development | 2,097 | 1,880,448 | 0.400 | 0.258 | 0.382 | 0.577 | 0.391 | 8.49 |
| validation | 252 | 373,480 | 0.327 | 0.211 | 0.311 | 0.479 | 0.321 | 8.02 |
| **evaluation (2025, final)** | 165 | 261,649 | **0.373** | **0.227** | **0.365** | **0.578** | 0.357 | 8.07 |

RMSE by maturity:

| Maturity (days) | Development | Validation | Evaluation |
|---|---:|---:|---:|
| 7–14 | 0.698 | 0.582 | 0.739 |
| 15–30 | 0.498 | 0.403 | 0.441 |
| 31–60 | 0.342 | 0.269 | 0.259 |
| 61–90 | 0.239 | 0.176 | 0.145 |
| 91–180 | 0.170 | 0.141 | 0.094 |
| 181–365 | 0.157 | 0.124 | 0.087 |

RMSE by moneyness:

| Log-moneyness | Development | Validation | Evaluation |
|---|---:|---:|---:|
| [−0.30, −0.10] | 0.314 | 0.228 | 0.264 |
| (−0.10, −0.025] | 0.388 | 0.277 | 0.303 |
| (−0.025, 0.025] | 0.535 | 0.415 | 0.417 |
| (0.025, 0.10] | 0.415 | 0.390 | 0.459 |
| (0.10, 0.30] | 0.381 | 0.433 | 0.525 |

The 2025 surfaces reconstruct held-out quotes about as well as development and
2024 do, at roughly one twentieth of the constant-IV baseline error. Errors are
largest at the shortest maturities and, in 2025, for upside strikes.

### Files

| File | Contents |
|---|---|
| `split_summary.csv` | The table above (volatility points) |
| `split_metrics_recomputed.csv` | The published columns, recomputed (decimal IV) |
| `published_comparison.csv` | Recomputed vs published, metric by metric |
| `errors_by_maturity.csv`, `errors_by_moneyness.csv`, `errors_by_bucket.csv` | Breakdowns by split and bucket (RMSE, MAE, bias, baseline, supported RMSE) |
| `monthly_errors.csv` | Monthly pooled errors |
| `run.json` | Commit, code and input hashes (all 120 prediction files), check result, versions |

`run.json` records commit `e775c41` with `dirty: true`, because the evaluation
code was not yet committed when this run was made. The code's SHA-256 is
recorded in `code_sha256`, so the committed script can be matched to it.
