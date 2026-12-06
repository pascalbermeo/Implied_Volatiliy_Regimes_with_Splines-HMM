# MS-VAR development checks (Phase 3)

Produced by `msvar/check_states.py` from [msvar_v1](../msvar_v1/README.md),
using development dates only (2015-09 to 2023-12).

```bash
python msvar/check_states.py --run-dir results/msvar/msvar_v1 --output-dir results/msvar/checks_v1
```

## The serial-correlation problem is largely fixed

The table shows one-step forecast pseudo-residuals. They come from the mixture
predictive distribution Σ_k P(s_t = k | past) N(c_k + A y_{t−1}, Σ_k).

| Model | Lag-1 ACF (four features) | Excess kurtosis (range) | Ljung–Box Q(10) (range) |
|---|---|---|---|
| Gaussian HMM, any K (`k_checks_v2`) | **0.86 to 0.94** | 0.0 to 15.8 | ~5,000 to 17,000 |
| VAR(1), K = 1 | −0.20 to −0.08 | 4.8 to 16.0 | 26 to 187 |
| MS-VAR, K = 2 | −0.19 to −0.02 | 0.3 to 2.1 | 7 to 102 |
| MS-VAR, K = 3 | −0.17 to 0.00 | −0.1 to 0.6 | 6 to 73 |
| MS-VAR, K = 4 | −0.15 to 0.01 | −0.1 to 0.5 | 6 to 61 |

- **The shared A absorbs the day-to-day persistence.** The regimes fix the
  heavy tails that a single VAR(1) leaves.
- **Small negative lag-1 autocorrelation remains in skew and term slope**
  (about −0.15). This is consistent with small day-to-day noise in the spline
  features.
- **From K = 3 the residual marginals are close to Gaussian** (see
  `pseudo_residual_qq.png` and `pseudo_residual_acf.png`).

## What the regimes are now: shock regimes, not level phases

With persistence carried by A, the regimes separate on **how violently the
surface moves day to day** (Σ_k), not on long phases of IV level.
Durations are days to weeks.

| K = 3 regime | Share | Mean ATM IV | Daily shock sd of log ATM | Realized vol | S&P return (annualized) | Worst day | Expected duration | Episodes (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 71% | 13.1% | 0.053 | 12.1% | +37% | −2.5% | 13 d | 77 (9 d) |
| 1 | 27% | 20.9% | 0.108 | 21.7% | −41% | −6.1% | 5 d | 80 (4 d) |
| 2 | 1.6% | 43.9% | 0.210 | 55.4% | −257% | −12.8% | 8 d | 4 (3.5 d; COVID 2020) |

- **K = 2:** a "normal" regime (87%, shock sd 0.061, 21-day duration) and a
  "turbulent" one (13%, shock sd 0.153, 3-day duration).
- **K = 4:** splits the normal regime into a very calm part (47%, 40-day
  duration) and a moderate part.
- **Nesting:** K = 2 → 3 → 4 splits cleanly. Every new regime comes 60–100%
  from one parent.
- **Long-run levels μ_k = (I − A)⁻¹c_k are not meaningful for short-lived
  regimes when ρ(A) ≈ 0.99.** For example, μ for the K = 2 turbulent regime
  implies ATM above 100%. Interpret regimes through their shock covariances
  and episodes instead.

## Optimization

| K | Distinct optima | Share of starts reaching best |
|---:|---:|---:|
| 2 | 1 | 100% |
| 3 | 1 | 100% |
| 4 | 5 | 37% (k-means++ 51%, segments 22%, ATM-quantile yes) |

Files: `criteria.csv`, `pseudo_residuals.csv`, `optima.csv`, `profiles.csv`,
`episodes.csv`, `nesting.csv`, the figures, and `run.json`.
