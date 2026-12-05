# Number-of-states checks with broad EM initialization (development only)

These checks repeat [`k_checks_v1`](../k_checks_v1/README.md), but EM no longer
starts only from k-means++, which was shown to miss higher optima (see
[`refit_v1`](../refit_v1/README.md)).

- **Source run:** `results/hmm/hmm_v4`, fitted on development only with 50
  k-means++ starts, 50 random-segment starts and 1 ATM-quantile start per K.
- **Restart study here:** 100 k-means++ + 100 random-segment + 1 ATM-quantile
  starts per K, so 201 fits.

Everything uses development dates 2015-09 to 2023-12. The 2024 numbers come
from `hmm_v4`'s validation scores, which were already used for selection.
**No 2025 row was read.**

Command:
```bash
python hmm/check_state_counts.py --run-dir results/hmm/hmm_v4 --seeds 100 --output-dir results/hmm/k_checks_v2
```

## 1. The k-means++ optima were local for every K ≥ 2

| K | k-means++ best (v1/v3) | Broad-start best (v4) | Gain | Share of 201 fits reaching it | k-means++ fits reaching it |
|---:|---:|---:|---:|---:|---:|
| 2 | −7,230.4 | **−7,097.3** | 133 | 13% | 0% |
| 3 | −6,193.5 | **−6,014.5** | 179 | 4.5% | 0% |
| 4 | −5,241.7 | **−5,224.8** | 17 | 1.5% | 0% |
| 5 | −4,645.3 | −4,633.5 (v4) / **−4,599.2** (this study) | 46 | 0.5% | 0% |

Random contiguous segments find every best optimum. The ATM-quantile start
reaches −6,019.2 for K3, which is not the best. For K5 even `hmm_v4`'s 101
starts miss the best fit found here.

## 2. Is the best structure identified? (near-best optima and their agreement)

| K | Next distinct optimum | ARI with best | Reading |
|---:|---:|---:|---|
| 2 | 133 units lower | 0.47 | **Well identified.** |
| 3 | **4.7 units lower** (the level ladder) | **0.37** | **Not identified:** two very different regime structures fit almost equally well. |
| 4 | 0.9, 9.2 and 10.1 units lower | 0.96, 0.98, 0.95 | **Top structure consistent**, but only 3 of 201 fits reach it (5 within 11 units). |
| 5 | 19.7 units lower | 0.35 | **Not identified**, and found only once. |

## 3. 2024 predictive log-likelihood of the new optima (validation, from hmm_v4)

| Comparison (per date) | Mean difference | Newey–West SE (lag 21) | Ratio |
|---|---:|---:|---:|
| K2 − K1 | +0.013 | 0.256 | 0.05 |
| K3 − K1 | **−0.247** | 0.305 | −0.81 |
| K4 − K1 | +0.600 | 0.346 | 1.73 |
| K5 − K1 | +0.430 | 0.275 | 1.57 |
| K4 − K2 | +0.586 | 0.202 | 2.91 |
| K4 − K3 | +0.846 | 0.177 | 4.78 |
| K4 − K5 | +0.170 | 0.198 | 0.86 |

Per-date means: K1 −3.888, K2 −3.874, K3 −4.134, K4 −3.288, K5 −3.458 (the
`hmm_v4` K5 is not its best optimum). The K3 deficit is concentrated: five
days (2024-09-03, 12-18, 11-06, 10-22, 10-21) account for half of it. K4 beats
K1 in 10 of 12 months.

## 4. Development diagnostics at the new optima

- **Criteria:** BIC and ICL still fall at every K (BIC change −5,108, −2,020,
  −1,419, −1,007). Posterior certainty is about 1.0 for all K.
- **Serial correlation:** pseudo-residual lag-1 autocorrelation is 0.86–0.94
  for every K. This is unchanged, so within-regime persistence remains
  unmodelled. It is the likely cause of the rugged likelihood surface.
- **Term-slope tails:** excess kurtosis is 6.1 (K2), 4.0 (K3), 1.8 (K4) and 1.1 (K5).
- **State profiles (Viterbi, development):**

| K | States: ATM IV / skew / curvature / term slope (share, expected duration) |
|---:|---|
| 2 | 11.2% / 0.93 / 10.8 / +0.09 (53%, 134 d) · 19.5% / 0.94 / 4.4 / +0.04 (47%, 107 d) |
| 3 | 10.9% / 0.93 / 11.4 / +0.09 (50%, 74 d) · 17.1% / 1.09 / 8.1 / +0.12 (24%, 61 d) · 21.6% / 0.79 / 0.7 / −0.04 (26%, 26 d) |
| 4 | 10.8% / 0.90 / 12.7 / +0.08 (34%, 47 d) · 12.7% / 0.94 / 6.6 / +0.09 (23%, 37 d) · 16.9% / 1.08 / 8.0 / +0.11 (25%, 57 d) · 24.2% / 0.77 / −0.1 / −0.06 (18%, 28 d) |

- **Nesting:** each K + 1 state comes mostly (86–100%) from one K state for
  K = 2→3→4. K = 4→5 mixes two states (59/50%).

## Reading for the team

The basis for choosing K = 3 no longer holds:

- At its best development fit, K3 is **not identified**: two structures with
  ARI 0.37 lie within 5 log-likelihood units.
- It is the **worst** model on 2024, below the no-regime baseline.
- Its residual tails are worse than at the old local optimum.

The defensible candidates are now:

- **K2:** well identified and interpretable (calm vs elevated), but with no
  2024 predictive gain over K1.
- **K4:** best on 2024 (+0.60 per date vs K1, 1.7 SE; +0.59 vs K2, 2.9 SE),
  with a consistent top structure. It needs a broad search: 3 of 201 fits reach it.
- **A model with within-regime dynamics** (autoregressive/Markov-switching VAR
  emissions). It addresses the serial correlation that every K leaves behind,
  but it is a larger change that needs its own selection before 2025.

Choosing among these is a team decision, to be recorded as Amendment 1 to the
[evaluation protocol](../../../docs/evaluation_protocol.md) before any 2025 result is computed.
