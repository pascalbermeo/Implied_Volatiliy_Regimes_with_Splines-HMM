# Development spline diagnostic review

The fixed baseline was assessed on 9 calendar-selected months,
covering 190 dates, 914,773 eligible observations,
and 171,718 held-out options. Feature statuses: {'ok': 190}.
Scoring statuses: {'ok': 190}.

The [review plan](../development_review_plan.json) fixed the extra months before
inspecting their results: one month per complete development year, rotating
March, June, September, and December, alongside the existing September 2015 pilot.
The same basis, penalties, seed, and feature definitions were used throughout.
No 2024 validation or 2025 evaluation option data were fitted or assessed.
This is calendar coverage, not a random sample or a full-study performance estimate.

## Error and support findings

Pooled held-out RMSE is **1.047 volatility percentage points**
(vpp), and pooled MAE is **0.631 vpp**. The constant daily
training-mean-IV baseline has RMSE 9.866 vpp.
Mean daily RMSE is 0.942 vpp; this averages daily
RMSEs equally, whereas the pooled score weights individual options equally.
All rows, including observations outside local support, enter pooled scores.

| Month | Scored dates | RMSE (vpp) | MAE (vpp) | Constant RMSE (vpp) | Supported (%) |
|---|---|---|---|---|---|
| 2015-09 | 21 | 1.003 | 0.560 | 9.703 | 98.092 |
| 2016-03 | 22 | 0.931 | 0.614 | 8.586 | 97.726 |
| 2017-06 | 22 | 0.775 | 0.539 | 7.872 | 97.460 |
| 2018-09 | 19 | 0.855 | 0.587 | 9.513 | 98.207 |
| 2019-12 | 21 | 0.909 | 0.592 | 8.367 | 98.693 |
| 2020-03 | 22 | 1.808 | 1.204 | 15.847 | 98.616 |
| 2021-06 | 22 | 0.828 | 0.520 | 9.754 | 98.647 |
| 2022-09 | 21 | 0.683 | 0.421 | 6.040 | 98.646 |
| 2023-12 | 20 | 0.851 | 0.511 | 7.805 | 98.384 |

Options with 7–30 effective days are 33.9%
of scored observations but contribute **79.5% of squared error**.
Log-moneyness at or below −0.10 accounts for 45.0%
of squared error. Their short-maturity intersection contains
9.5% of observations and contributes
37.8% of squared error.
These shares describe this review sample; they are not population estimates.

Local support holds for 168,964/171,718 held-out options
(98.40%). There are 0
nonpositive held-out predictions. Feature-support checks and positive anchor
values do not establish accuracy of the features or absence of surface arbitrage.
Largest regularized-system condition numbers are
13906.8 for scoring fits and
13778.7 for feature fits.
The worst daily pooled RMSE is 3.319 vpp on
2020-03-13; see the saved daily and option-level diagnostics.

![Error and support diagnostics](error_diagnostics.png)

![Feature distributions](feature_diagnostics.png)

## Implications for the next modeling experiment

The present maturity basis places its first interior knot at 96.5 days, leaving
all 7–30-day observations in the first cubic segment. Concentrated short-end
errors motivate comparing denser short-maturity knots or a transformed maturity
coordinate, together with separate moneyness/maturity penalty settings.
This is a candidate explanation, not a demonstrated cause: extreme quote errors
and unequal observation noise also need inspection before changing weights or
exclusions. The largest-error rows are retained in `worst_options.csv` and
`worst_options_each_month.csv`; no outliers were removed in this assessment.

Feature formulas and all current fit settings remain unchanged. Before producing
the complete HMM feature table, compare candidate settings using inner training
holdouts or separate development tuning dates, then use 2024 for validation.
If this review informs the candidates, these months are development evidence;
their reported scores must not be reused as independent evidence for a selected
replacement model. Keep 2025 reserved for final assessment. Sequence-gap handling
and final feature definitions still need agreement before HMM implementation.

## Artifacts and reproduction

All metric CSVs use decimal annualized IV, with signed bias defined as predicted
minus observed IV. Maturity bins include their right endpoints; the first bin
includes 7 days. Moneyness bins follow the interval labels in the tables.
Tables include monthly and daily metrics, maturity/moneyness/support groups,
50 worst observations overall, 10 worst per month, and monthly feature summaries.
PNG figures have matching vector PDF versions for export. The manifest records
input run hashes, the plan and review-code hashes, and output hashes. The review
checks pilot output checksums and source/configuration consistency before use.
It reads saved model results and never refits models.

```bash
.venv/bin/python splines/review_pilots.py --output-dir results/splines/development_review_repeat
```

Existing nonempty output directories are protected. Missing monthly pilots must
first be run with `splines/run_splines.py --month YYYY-MM`, using the months in
the plan. Repeating the review does not read raw option tables or change pilots.
