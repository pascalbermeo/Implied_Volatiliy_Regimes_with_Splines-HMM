# Implied Volatility Regimes with Splines and HMM

ISYE 6416 project studying SPX implied-volatility surfaces with splines and a
hidden Markov model. The prepared observations cover September 2015 through
August 2025.

The data preparation stage is complete. The repository contains 120 monthly
cleaned option tables, a combined underlying-price table, and the reports used
to verify them. The complete uploaded dataset passed the preprocessing verifier:
34,911,805 cleaned option observations, including 13,364,055 observations marked
for the initial spline-fitting sample, across 2,514 study dates.

Spline fitting, surface-feature construction, and HMM estimation are subsequent
modeling stages; the preprocessing scripts do not fit those models.

## Start here

| Location | Purpose |
|---|---|
| [Shared requirements](requirements.txt) | Python package versions used by the project; add dependencies here as components are implemented. |
| [Data guide](data/README.md) | Dataset layout, cleaning rules, column definitions, and fitting-sample selection. |
| [Processed data](data/processed/) | Verified Parquet tables and quality reports, about 959 MB in total. |
| [Raw-data source](data/raw/README.md) | Shared OneDrive link and required source files for reproduction. |
| [Preprocessing guide](data/preprocessing/README.md) | Environment setup, verification, and local reproduction commands. |

The processed data can be used without downloading the raw exports. To reproduce
the cleaning, keep the raw exports and rebuilt outputs in a separate local
working folder and follow the preprocessing guide. The repository tracks the
raw-source README; raw datasets placed under `data/raw/` are ignored by Git.
