"""Placeholder for fitting daily implied-volatility surfaces.

Read fitting-eligible observations from data/processed/options/YYYY-MM.parquet.
Use the prepared log_moneyness, maturity_years, and implied_volatility columns.
Planned outputs include coefficients with their basis specification, daily fit
diagnostics, and predictions for observations held out from the relevant fit.
Save model outputs under results/splines/. See docs/pipeline.md for open choices.
"""


if __name__ == "__main__":
    raise NotImplementedError(
        "Daily surface fitting is not implemented. See splines/README.md."
    )
