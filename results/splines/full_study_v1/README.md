# Complete frozen-spline study

The frozen spline model has been applied to all **2,514 dates** from September
2015 through August 2025, covering 120 monthly files and **13,364,055 eligible
option observations**. Every scoring and all-eligible surface fit succeeded.
There are **2,513 complete feature rows** and one explicitly unsupported date.
The run is marked `complete_with_failures` because its status convention includes
unsupported feature extraction; no numerical surface fit failed.

## Model and evaluation policy

The unchanged [frozen specification](frozen_spec.json) uses degree 3, a 9 × 9
basis, maturity interior knots at 14, 30, 60, 90, and 180 days, coefficient
penalties of 1e-6 on both axes, and ridge 1e-10. Eligibility, equal weights,
feature definitions, support checks, and grouped holdout seed 6416 are unchanged.

This run performs no tuning. Development outcomes remain development evidence;
2024 remains validation; 2025 is now final evaluation of the fixed spline model.
The historical specification's note that 2025 was untouched refers to the time
it was frozen. These are same-date surface-reconstruction results, not forecasts.
The frozen file is preserved byte-for-byte.

Each date has two models. The scoring model excludes approximately 20% of
coordinate groups and supplies only their held-out predictions. The feature
model refits all eligible observations and supplies the four daily features.
The held-out sample must not be scored using the all-eligible coefficients.

## Errors and coverage

Errors below are **volatility percentage points** (decimal IV errors × 100).
Pooled scores weight option observations equally; mean daily RMSE weights dates
equally. Held-out coordinate assignments depend on coordinates/date/seed, not IV.

| Split | Dates | Complete feature rows | Held-out options | Pooled RMSE | Pooled MAE | Mean daily RMSE |
|---|---:|---:|---:|---:|---:|---:|
| development | 2,097 | 2,096 | 1,880,448 | 0.400 | 0.258 | 0.382 |
| validation | 252 | 252 | 373,480 | 0.327 | 0.211 | 0.311 |
| evaluation | 165 | 165 | 261,649 | 0.373 | 0.227 | 0.365 |

There are **2,515,577 held-out predictions**
in total, with no nonpositive predictions. The largest regularized-system
condition numbers are 892,572
for scoring fits and 898,107
for feature fits, below the selection experiment's 1e10 numerical screen.
[Split metrics](split_metrics.csv) additionally include short-maturity errors,
local-support coverage, and the constant daily-IV baseline. No settings were
changed in response to evaluation results.

### One unsupported feature date

**2017-08-17** is retained with `fit_status = unsupported_features` and all four
features missing. The 30-day upside anchor is at log-moneyness +0.05. The
bracketing observed maturities are 29 and 32 days; their maximum observed
log-moneyness values are approximately 0.087173 and 0.048756, respectively.
The anchor therefore lacks support on the 32-day slice. The existing policy
requires support at both slices and rejects the full feature row rather than
extrapolating or clipping. Its surface fits and held-out predictions succeeded.

The row and all support flags are retained in [coverage_issues.csv](coverage_issues.csv).
The HMM implementation must choose an explicit treatment for this missing date;
it must not simply drop it and silently connect August 16 to August 18 as one
ordinary daily transition. No imputation or scaling has been applied here.

## Files and handoff

- [Canonical daily features](../daily_features.parquet): chronological rows with
  original dates/splits, status, ATM level, downside skew, curvature, and term
  slope, plus monthly/study run identifiers, candidate ID, and feature version.
- [Canonical diagnostics](../fit_diagnostics.csv): sample counts, scoring
  errors, condition numbers, support flags, statuses, and error messages.
- [Handoff manifest](../daily_features_manifest.json): run reference and hashes
  of the canonical files. Copies inside this run folder are identical.
- [Surface coefficients](surface_fits.npz): dates, exact knots, degree, and
  separate `(2514, 9, 9)` scoring and all-eligible coefficient arrays.
- [Prediction manifest](prediction_manifest.json): paths to 120 monthly
  held-out prediction files under `months/YYYY-MM/`. Stream these monthly files
  instead of loading the complete option data into memory.
- [Run manifest](run.json): source snapshots, versions in monthly manifests,
  frozen-specification hash, input hashes, and numerical artifact hashes.
- [Independent audit](audit.json): calendar and checksum verification,
  reconstruction of saved predictions/features, canonical-copy verification,
  and reproduction of the previously locked 2024 coefficients.

`run_id` in each feature row identifies the monthly fit; `study_run_id` identifies
this full study. Feature rows describe all-eligible refits, while every saved
held-out prediction has `model_role = score`. The complete table is ready for
the HMM stage, subject to its explicit missing-date policy.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python splines/run_full_study.py --output-dir results/splines/full_study_repeat
OPENBLAS_NUM_THREADS=1 .venv/bin/python splines/audit_full_study.py
```

The audit command targets the canonical `full_study_v1` run. The initial run
used `--publish-handoff`; publication refuses to overwrite an existing handoff.
Partial runs are retained for inspection and must be restarted in a fresh folder.
The report and audit are post-run documentation; the numerical run manifest
hashes the artifacts present at completion. No HMM has been fitted.
