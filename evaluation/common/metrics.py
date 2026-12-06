"""Model-independent metrics for comparing daily predictive scores.

Used by every regime model's evaluation (docs/evaluation_protocol.md §5):
- paired daily differences of predictive log-likelihoods;
- the Newey-West (Bartlett) standard error of their mean;
- a moving-block bootstrap standard error as a robustness check;
- the pre-specified reading (<1 SE, 1-2 SE, >2 SE).

Inputs are plain arrays in date order with no gaps inside the sample. NaN
entries (missing dates) are dropped before computing; with only a few missing
dates this barely affects the autocovariances.
"""

import numpy as np

NW_LAG = 21
BLOCK_LENGTH = 21
BOOTSTRAP_REPS = 4000
BOOTSTRAP_SEED = 6416


def _clean(x) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise ValueError("Need at least two finite observations.")
    return values


def newey_west_se(x, lag: int = NW_LAG) -> float:
    """Newey-West standard error of the sample mean (Bartlett kernel)."""
    values = _clean(x)
    n = values.size
    centered = values - values.mean()
    long_run = centered @ centered / n
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1 - k / (lag + 1)
        long_run += 2 * weight * (centered[k:] @ centered[:-k]) / n
    return float(np.sqrt(max(long_run, 0.0) / n))


def moving_block_bootstrap_se(x, block: int = BLOCK_LENGTH, reps: int = BOOTSTRAP_REPS,
                              seed: int = BOOTSTRAP_SEED) -> float:
    """Standard error of the mean from a moving-block bootstrap (overlapping blocks)."""
    values = _clean(x)
    n = values.size
    block = min(block, n)
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, n_blocks))
    index = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    return float(values[index].mean(axis=1).std(ddof=1))


def reading(ratio: float) -> str:
    """Pre-specified interpretation of mean difference / SE (protocol §5)."""
    size = abs(ratio)
    if size < 1:
        return "no detectable difference"
    if size <= 2:
        return "weak evidence"
    return "clear difference"


def paired_comparison(score_a, score_b, lag: int = NW_LAG, block: int = BLOCK_LENGTH,
                      reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> dict:
    """Compare two models' daily scores on the same dates: mean of a - b with SEs.

    Positive differences favour model a when scores are log-likelihoods.
    """
    a = np.asarray(score_a, dtype=float)
    b = np.asarray(score_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Scores must be aligned on the same dates.")
    diff = _clean(a - b)
    se = newey_west_se(diff, lag)
    ratio = diff.mean() / se if se > 0 else np.inf
    return {
        "n_dates": int(diff.size),
        "mean_difference": float(diff.mean()),
        "total_difference": float(diff.sum()),
        "newey_west_se": se,
        "ratio": float(ratio),
        "bootstrap_se": moving_block_bootstrap_se(diff, block, reps, seed),
        "reading": reading(ratio),
    }
