# Prepared SPX data

This folder contains the cleaned inputs for the ISYE 6416 implied-volatility
splines and hidden Markov model project. The monthly tables retain valid option
observations and mark the baseline spline-fitting sample. Spline fitting, daily
surface features, and HMM estimation are separate modeling steps.

Raw exports are stored outside the repository. See [raw-data access](raw/README.md)
for the shared source and [preprocessing instructions](preprocessing/README.md)
to verify the committed data or reproduce it locally.

Python dependencies are managed in the repository's shared
[requirements.txt](../requirements.txt).

## Contents and coverage

| Path relative to `data/` | Contents |
|---|---|
| `preprocessing/` | Four preprocessing scripts and execution instructions. |
| `processed/options/YYYY-MM.parquet` | 120 monthly cleaned option tables, September 2015–August 2025. |
| `processed/underlying_daily.parquet` | Combined SPX underlying history, including June–August 2015 lookback data. |
| `processed/quality/source_manifest.csv` | Relative source filenames, SHA-256 hashes, compressed sizes, and expected row counts. |
| `processed/quality/raw_validation.json` | Source-validation result and expected totals. |
| `processed/quality/daily_summary.csv` | Daily exclusions, retained/fitting counts, and strike/maturity coverage. |
| `processed/quality/preprocessing_summary.json` | Preparation settings, totals, output hashes, package versions, and verification results. |
| `raw/README.md` | Source link and required raw-folder layout; no raw datasets are committed here. |

The saved study contains 2,514 observation dates from **2015-09-01 to 2025-08-29**.
Underlying history contains 2,579 observations from **2015-06-01 to 2025-08-29**.
The complete processed folder has 125 files totaling approximately 959 MB.
Parquet tables use Zstandard compression and preserve numerical and date types.

| Full-study result | Observations |
|---|---:|
| Raw option rows read | 40,950,221 |
| Cleaned option rows retained | 34,911,805 |
| Rows marked `fit_eligible` | 13,364,055 |
| Removed for invalid/missing implied volatility | 4,256,335 |
| Additional rows removed for invalid quotes | 1,782,081 |
| Rows removed by all other recorded rules | 0 |

Exclusions are counted sequentially: a row removed by an earlier rule is not
counted again. Every study date has fitting-eligible observations; the minimum
is 1,709 rows on a date.

## Cleaning rules

The scripts use the supplied OptionMetrics/IvyDB monthly exports for SPX
(`secid = 108105`). Options are cleaned in this order:

1. Remove identical duplicate rows.
2. Exclude invalid required identifiers, option types, settlement flags, missing
   expirations, or nonpositive/nonfinite raw strikes.
3. Keep standard contracts with `ss_flag = 0` and `contract_size = 100`.
4. Require finite, positive vendor implied volatility.
5. Require finite quotes satisfying `0 < bid <= ask`.
6. Require positive effective days to expiration.
7. Exclude options without a matching forward price.

Forward matching uses `secid`, observation date, expiration, and AM/PM settlement.
It replaces the embedded option forward field with the value from the separate
forward-price export. The match must be many options to one forward record.

Malformed dates, observations in the wrong monthly file, source-integrity or
row-count mismatches, conflicting contract/date records, duplicate or invalid
forward keys, invalid underlying prices, and missing underlying dates stop the
run. They are not silently repaired. Missing unused fields, such as Greeks, do
not cause exclusions.

Vendor IV is retained without recomputation or clipping. Zero volume or open
interest is allowed; negative, nonfinite, or fractional values in these optional
count fields become missing (`NaN`).

## Option-table schema

Each row describes one contract on one observation date. The unique key is
`(secid, date, optionid)`; rows are sorted by `date` and `optionid` within a month.

| Column | Meaning and units |
|---|---|
| `secid` | Vendor security identifier; 108105 for this SPX study. |
| `date` | Daily observation date. |
| `optionid` | Vendor option-contract identifier. |
| `expiration` | Contract expiration date. |
| `option_type` | `C` for call or `P` for put. |
| `am_settlement` | 1 for AM settlement; 0 for PM settlement. |
| `strike` | Strike in index points: raw `strike_price / 1000`. |
| `forward_price` | Matched forward price in index points. |
| `implied_volatility` | Vendor annualized IV in decimal units; 0.20 means 20%. |
| `bid` | Best bid in quoted price units. |
| `ask` | Best offer in the same quoted price units. |
| `volume` | Daily contract count; may be `NaN`. |
| `open_interest` | Outstanding contract count; may be `NaN`. |
| `calendar_days_to_expiry` | Calendar-day difference between expiration and observation date. |
| `days_to_expiry` | Effective maturity: `calendar_days_to_expiry - am_settlement`. |
| `maturity_years` | `days_to_expiry / 365`. |
| `log_moneyness` | Natural logarithm `ln(strike / forward_price)`. |
| `bid_ask_spread` | `ask - bid`, in quoted price units. |
| `relative_bid_ask_spread` | `(ask - bid) / ((ask + bid) / 2)`, a dimensionless ratio. |
| `fit_eligible` | Boolean flag selecting the baseline fitting sample described below. |
| `split` | Fixed chronological period: `development`, `validation`, or `evaluation`. |

The strike conversion and one-day AM maturity adjustment follow the supplied
IvyDB daily-data convention. Maturity does not represent precise intraday time
to settlement. Date columns use `datetime64[ns]`; IDs use `int64`, maturity-day
counts use `int32`, settlement uses `int8`, and numerical measures use `float64`.

## Baseline fitting sample and chronological splits

Select rows with `fit_eligible == True` for the initial spline-fitting sample.
The flag requires all of the following:

- 7–365 effective days to expiration, inclusive.
- `-0.30 <= log_moneyness <= 0.30`, with a `1e-12` boundary tolerance.
- Puts with `strike < forward_price`, or calls with `strike >= forward_price`.

The call is selected at exact strike/forward equality. These choices only set a
flag: other observations passing the cleaning rules remain in the saved tables.
The daily summary's unique strikes, unique expirations, and maturity/moneyness
extremes describe **all retained rows**, not only fitting-eligible rows.

| Split | Observation dates |
|---|---|
| `lookback` | June–August 2015; underlying table only. |
| `development` | September 2015–December 2023. |
| `validation` | January–December 2024. |
| `evaluation` | January–August 2025. |

No scaling, spline estimation, or HMM fitting is performed during preprocessing.
Learned transformations and model choices must respect the chronological split.

## Underlying-table schema

The unique key is `(secid, date)`, and observations are sorted chronologically.

| Column | Meaning and units |
|---|---|
| `secid` | SPX vendor security identifier, 108105. |
| `date` | Daily observation date. |
| `close` | Positive underlying index close, in index points. |
| `vendor_return` | Supplied vendor return, retained separately; nonfinite values become `NaN`. |
| `log_return` | `ln(close_t) - ln(close_previous_observation)`, a decimal log return. |
| `realized_volatility_21d` | Annualized trailing volatility in decimal units, defined below. |
| `split` | Chronological period, including the initial `lookback` observations. |

Trailing volatility is the **sample standard deviation** (`ddof=1`) of the last
21 observed trading-day log returns, including the current date, multiplied by
`sqrt(252)`. It uses no future observations. The first log return and the first
21 volatility values are intentionally missing; those initialization gaps occur
within the lookback period. All study-period volatility values are available.

## Verification and reproducibility

The uploaded data were downloaded and checked with `verify_processed.py` across
all 120 option tables and all 34,911,805 cleaned option observations. All ten
verification checks passed, covering file hashes and sizes, schemas, unique
keys, quotes, derived formulas, eligibility, splits, underlying calculations,
and daily/monthly count reconciliation. The saved report has `status: verified`
and no dates with zero fitting observations.

The original full run recorded Python 3.12.10, NumPy 2.3.5, Pandas 2.2.3, and
PyArrow 19.0.1. Exact source identities are recorded in the manifest; the summary
records the output hashes and preparation settings. Keep these small quality
files with the numerical tables. The repository's `.gitattributes` preserves
processed-file bytes so CSV line-ending conversion does not invalidate hashes.

Verification can run from the committed processed data without raw files.
Rebuilding requires the raw exports and their JSON sidecars, and must use a
separate output folder. See the [preprocessing instructions](preprocessing/README.md)
for commands and script responsibilities.

Passing these checks establishes compliance with the preparation rules; spline
basis coverage and numerical conditioning still require modeling diagnostics.
Date coverage is reconciled to the supplied underlying history rather than an
independent exchange-calendar audit.
