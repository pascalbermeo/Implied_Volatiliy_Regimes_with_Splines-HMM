# Number-of-states checks (development data only)

> **Correction (2026-12-05).** Every optimum here was found from k-means++
> initializations. A K = 3 development optimum 174 log-likelihood units
> higher (−6,019.2 vs −6,193.5) exists and is never reached from 450 k-means++
> seeds; see [refit_v1](../refit_v1/README.md). The K = 3 "best optimum",
> restart stability, state profile and nesting below describe the best
> k-means++ optimum, not the maximum-likelihood estimate. Re-examine these
> results with a broader initialization before relying on them.

Produced by `hmm/check_state_counts.py` from the saved `hmm_v2` parameters.
It follows steps 2–4 of the pragmatic procedure in Pohle et al. (2017, JABES
22:270–293; full reference in the [HMM guide](../../../hmm/README.md#references))
for full-covariance HMMs with K = 1–5. **Only development dates
(2015-09 to 2023-12, 2,096 observed rows) are used. No 2024 or 2025
observation enters any number here.** Seed refits also use development only.

## Files

| File | Contents |
|---|---|
| `criteria.csv` | Training log-likelihood, BIC, ICL (Viterbi classification likelihood), ICL (BIC + 2 × exact path entropy), posterior certainty. |
| `pseudo_residuals.csv` | One-step forecast pseudo-residuals per feature: moments, Jarque–Bera, autocorrelation at lags 1/5/21, ACF of squares, Ljung–Box Q(10). |
| `pseudo_residual_qq.png/pdf`, `pseudo_residual_acf.png/pdf` | QQ plots for K = 2–5 and residual autocorrelation by K. |
| `seed_fits.csv`, `seed_stability.csv` | 50 k-means++ restarts per K: optimum frequency, distinct optima, agreement (ARI, Viterbi) with the best optimum. |
| `state_profiles.csv` | State means in feature units, expected and observed durations, occupancy, nearest-state Mahalanobis separation. |
| `nesting.csv` | How each state of K + 1 is carved out of the states of K (Viterbi cross-tab). |
| `run.json` | Source run, input hash, settings, definitions, versions. |

## Results

**1. Information criteria do not identify K.** BIC and both ICL variants fall
at every step through K = 5 (BIC change: −4,842, −1,928, −1,743, −886).
ICL adds almost nothing to BIC: daily regimes are so persistent that the
posterior is nearly certain at every K (mean maximum posterior 0.98–0.99).

**2. The misfit that more states cannot fix is within-regime serial correlation.**
Pseudo-residual lag-1 autocorrelation stays at 0.80–0.93 for every feature and
every K, and Ljung–Box Q(10) is in the thousands; the iid critical value is about 18.
The distributional misfit, by contrast, is largely fixed at K = 3:

| K | ATM excess kurtosis | Term-slope excess kurtosis | Term-slope skew | ATM lag-21 ACF |
|---:|---:|---:|---:|---:|
| 1 | 0.40 | 15.85 | −2.92 | 0.71 |
| 2 | 1.34 | 3.17 | −1.14 | 0.46 |
| 3 | 0.04 | 0.92 | −0.57 | 0.44 |
| 4 | 0.02 | 1.50 | −0.77 | 0.26 |
| 5 | −0.50 | 0.08 | −0.36 | 0.21 |

The QQ plots show one exception. The lower tail of the term slope, which
captures sudden curve inversions, stays heavy at K = 3 and K = 4 (down to
about −5). Only K = 5's crisis state absorbs it. A few large positive skew
residuals remain at every K.

Above K = 3, the main improvement is lower long-lag autocorrelation in the ATM
level. Additional states follow the slow drift of the volatility level, which
is the "mop-up" mechanism Pohle et al. describe for violated conditional
independence. They do not reveal new distributional shapes.

**3. Optimization stability degrades quickly with K.**

| K | Restarts reaching best optimum | Distinct optima | Median ARI of other optima vs best | Saved model is best of 50? |
|---:|---:|---:|---:|---|
| 2 | 100% | 1 | — | yes |
| 3 | 38% | 4 | 0.47 | yes |
| 4 | 18% | 9 | 0.93 | yes |
| 5 | 4% | 13 | 0.53 | **no**: best of 50 is 65 log-lik units higher |

For K = 3 the best optimum is clearly identified. A near-identical solution
(ARI 0.90) is 10 units lower, and the main alternative is 236 units lower.
For K = 5, the model saved in `hmm_v1`/`hmm_v2` is a local optimum, and the
regimes change materially between restarts. Its 2024 validation score, and
by extension the ranking of K ≥ 5, partly reflects which optimum ten restarts found.

**4. K = 3 states are distinct, persistent, and economically interpretable.**

| State | ATM IV | Skew | Curvature | Term slope | Share | Expected duration | Median episode |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 calm | 10.8% | 0.98 | 12.9 | +0.11 | 49% | 52 d | 30 d |
| 1 elevated, flat smile | 17.7% | 0.79 | 2.0 | +0.02 | 34% | 36 d | 21 d |
| 2 stressed, steep skew | 22.6% | 1.06 | 4.5 | +0.02 | 17% | 54 d | 14 d |

Nearest-state Mahalanobis separation is 3.2–3.5. At K = 4 it drops to 2.7,
and at K = 5 to 2.6. States 1 and 2 differ in smile shape as well as level.
Stressed episodes (Viterbi) are February–March 2018, late December 2018,
February 2020 – April 2021, late 2021, and January–March 2022. Long elevated
episodes include late 2015 – April 2016, autumn 2016, October–December 2018,
the 2019 trade-war months, and April 2022 – April 2023. The 2022 bear market
falls mostly in the flat-skew elevated state, not the steep-skew stressed state.

**5. Larger K splits states rather than finding new ones.** K = 3 adds an
intermediate state taken 56/44 from K = 2's calm and stressed states. K = 4
inserts another intermediate level (55/45 from calm/elevated). K = 5 splits
off a crisis tail (ATM about 29%, 6% of dates) and adds another mixed state.

## Reading for model choice

K = 3 is the largest K for which all three hold:

- the global optimum is clearly identified;
- states are separated by more than three standard units and last weeks rather than days;
- pseudo-residual marginals are approximately normal, apart from the term-slope
  lower tail (sudden inversions), which only a dedicated crisis state at K = 5 absorbs.

Further states mainly absorb within-regime persistence, which no K removes.
K = 2 is perfectly stable but leaves heavy-tailed term-slope residuals. This
supports reporting K = 3 as the primary regime model, with K = 2 and K = 5 as
sensitivity analyses (Pohle et al., step 6). The remaining serial correlation
points to autoregressive (Markov-switching VAR) emissions as the structural
improvement, rather than more states.

## Reproduction

```bash
python hmm/check_state_counts.py --run-dir results/hmm/hmm_v2 --output-dir results/hmm/k_checks_repeat
```

These outputs were produced with Python 3.13 / NumPy 2.1.2 / SciPy 1.14.1, not
the pinned NumPy 2.3.5 / SciPy 1.16.3. The saved K = 1–5 training
log-likelihoods reproduce to the printed precision under both versions.
