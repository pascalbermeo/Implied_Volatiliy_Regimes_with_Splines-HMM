# Spline surfaces and features

**Status: placeholders only.** The prepared inputs exist; this stage has not
been implemented. The files describe responsibilities without prescribing
internal functions. Run decisions and shared interfaces belong in
[docs/pipeline.md](../docs/pipeline.md).

## Responsibilities

| File | Intended responsibility |
|---|---|
| `fit_surfaces.py` | Fit daily penalized tensor-product B-spline surfaces and save the information needed to reconstruct and assess them. |
| `extract_features.py` | Derive comparable daily level, skew, curvature, and term-structure features from the fitted surfaces. |
| `run_splines.py` | Coordinate fitting and feature extraction for this stage. |

## Inputs and planned outputs

Read `data/processed/options/YYYY-MM.parquet` and select `fit_eligible == True`.
The coordinates and response already exist as `log_moneyness`, `maturity_years`,
and `implied_volatility`; retain `date` and `split`. Process monthly or daily
groups so the full option dataset need not be loaded at once. See the
[data guide](../data/README.md) for units and cleaning rules.

Save outputs under [results/splines/](../results/splines/). They should include
surface coefficients **with their basis specification**, fit diagnostics, and
predictions for held-out option observations. Those predictions must come from
fits that excluded the observations being assessed.

The proposed handoff to HMM modeling is `daily_features.parquet`, with one row
per study date, the existing split label, an explicit fit status, and the four
surface-shape features. Preserve unsuccessful dates and their status. Exact
feature definitions, column names, and other artifact filenames are still for
review in the shared pipeline document.

## Decisions before implementation

Agree on the spline basis, knots, penalty and selection procedure; the option
holdout scheme; feature formulas and reference maturities/moneyness; and how to
handle insufficient support or failed fits. Keep the final evaluation period
separate from model-selection decisions.

## Planned execution

From the repository root, the intended entry point is:

```text
python splines/run_splines.py
```

This command currently raises `NotImplementedError` and writes no results.
Command-line options will be defined during implementation. Use the shared
[requirements.txt](../requirements.txt); add any agreed packages there when
the methods are implemented. Existing preprocessing remains separate.
