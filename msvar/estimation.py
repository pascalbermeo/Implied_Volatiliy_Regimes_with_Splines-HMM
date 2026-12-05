"""EM (expectation-conditional maximization) for the MSIH-VAR(1).

E-step: forward-backward on the regime-conditional VAR densities.
M-step, as two conditional maximizations (each raises the expected
complete-data log-likelihood, so the observed log-likelihood never decreases):

1. Given Sigma_k, the intercepts c_k and the shared A solve a weighted GLS
   problem in closed form. c_k = ybar_k - A xbar_k, and vec(A) solves
   [sum_k S_xx,k kron P_k] vec(A) = vec(sum_k P_k S_yx,k), with P_k = Sigma_k^-1
   and weighted, regime-centred cross-products S.
2. Given (c, A), Sigma_k is the weighted residual covariance (plus a floor).

Initialization turns a hard labelling into parameters with a pooled OLS that
has regime intercepts. Labellings come from k-means++ on the features, random
contiguous segments, or ATM-quantile bins, as in the Gaussian HMM's broad
search.
"""

import numpy as np

from msvar.model import MSVARParams, emission_rows, posteriors

COVARIANCE_FLOOR = 1e-6
INIT_STRATEGIES = ("kmeans++", "segments", "atm_quantile")
MIN_WEIGHT = 1e-8


# ------------------------------------------------------------ labellings


def kmeans_labels(data: np.ndarray, n_states: int, rng) -> np.ndarray:
    """k-means++ seeding followed by 20 Lloyd iterations; labels for the rows of data."""
    centers = [data[rng.integers(len(data))]]
    for _ in range(1, n_states):
        dist2 = np.min([((data - c) ** 2).sum(axis=1) for c in centers], axis=0)
        centers.append(data[rng.choice(len(data), p=dist2 / dist2.sum())])
    centers = np.array(centers)
    labels = np.zeros(len(data), dtype=int)
    for _ in range(20):
        labels = ((data[:, None, :] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
        for k in range(n_states):
            if np.any(labels == k):
                centers[k] = data[labels == k].mean(axis=0)
    return labels


def segment_labels(n_rows: int, n_states: int, rng, mean_length: int = 40) -> np.ndarray:
    """Contiguous blocks (geometric lengths) with uniformly drawn regimes."""
    labels = np.empty(n_rows, dtype=int)
    t = 0
    while t < n_rows:
        length = int(rng.geometric(1 / mean_length))
        labels[t : t + length] = rng.integers(n_states)
        t += length
    return labels


def quantile_labels(data: np.ndarray, n_states: int, column: int = 0) -> np.ndarray:
    """Equal-count bins of one feature (column 0: standardized log ATM level)."""
    edges = np.quantile(data[:, column], np.linspace(0, 1, n_states + 1)[1:-1])
    return np.searchsorted(edges, data[:, column], side="right")


def initial_labels(X: np.ndarray, n_states: int, strategy: str, seed: int) -> np.ndarray:
    """One label per date (-1 where the date is unobserved)."""
    observed = ~np.isnan(X).any(axis=1)
    labels = np.full(len(X), -1, dtype=int)
    if strategy == "kmeans++":
        labels[observed] = kmeans_labels(X[observed], n_states, np.random.default_rng(seed))
    elif strategy == "segments":
        labels[observed] = segment_labels(len(X), n_states, np.random.default_rng(seed))[observed]
    elif strategy == "atm_quantile":
        labels[observed] = quantile_labels(X[observed], n_states)
    else:
        raise ValueError(f"Unknown initialization strategy {strategy!r}; use one of {INIT_STRATEGIES}.")
    return labels


# ------------------------------------------------------------- M-step


def _pairs(X: np.ndarray):
    """Rows that carry an emission: responses y_t and lags y_{t-1}."""
    valid = emission_rows(X)
    index = np.flatnonzero(valid)
    return valid, X[index], X[index - 1]


def regression_step(X, weights, covariances, previous_intercepts=None):
    """Weighted GLS for (c_1..c_K, A) given the regime covariances."""
    valid, y, lag = _pairs(X)
    w = weights[valid]
    K, d = w.shape[1], X.shape[1]
    lhs = np.zeros((d * d, d * d))
    rhs = np.zeros(d * d)
    stats = []
    for k in range(K):
        total = w[:, k].sum()
        if total < MIN_WEIGHT:
            stats.append(None)
            continue
        ybar = w[:, k] @ y / total
        xbar = w[:, k] @ lag / total
        yc, xc = y - ybar, lag - xbar
        s_xx = (w[:, k, None] * xc).T @ xc
        s_yx = (w[:, k, None] * yc).T @ xc
        precision = np.linalg.inv(covariances[k])
        lhs += np.kron(s_xx, precision)  # column-major vec: vec(P A S) = (S kron P) vec(A)
        rhs += (precision @ s_yx).flatten(order="F")
        stats.append((ybar, xbar))
    ar = np.linalg.solve(lhs, rhs).reshape(d, d, order="F")
    intercepts = np.zeros((K, d)) if previous_intercepts is None else previous_intercepts.copy()
    for k, item in enumerate(stats):
        if item is not None:
            ybar, xbar = item
            intercepts[k] = ybar - ar @ xbar
    return intercepts, ar


def covariance_step(X, weights, intercepts, ar, previous=None):
    """Weighted residual covariance per regime, with a floor for positive definiteness."""
    valid, y, lag = _pairs(X)
    w = weights[valid]
    K, d = w.shape[1], X.shape[1]
    base = lag @ ar.T
    pooled_resid = None
    covariances = np.empty((K, d, d))
    for k in range(K):
        residual = y - intercepts[k] - base
        total = w[:, k].sum()
        if total > d:
            cov = (w[:, k, None] * residual).T @ residual / total
        elif previous is not None:
            cov = previous[k]
        else:
            if pooled_resid is None:
                pooled_resid = np.cov(residual, rowvar=False)
            cov = pooled_resid
        covariances[k] = cov + COVARIANCE_FLOOR * np.eye(d)
    return covariances


def params_from_labels(X: np.ndarray, labels: np.ndarray, n_states: int) -> MSVARParams:
    """Pooled OLS with regime intercepts, regime residual covariances, persistent transitions."""
    d = X.shape[1]
    weights = np.zeros((len(X), n_states))
    known = labels >= 0
    weights[np.flatnonzero(known), labels[known]] = 1.0
    identity = np.stack([np.eye(d)] * n_states)
    intercepts, ar = regression_step(X, weights, identity)
    covariances = covariance_step(X, weights, intercepts, ar)
    stay = 0.95 if n_states > 1 else 1.0
    transition = np.full((n_states, n_states), (1 - stay) / max(n_states - 1, 1))
    np.fill_diagonal(transition, stay)
    return MSVARParams(np.full(n_states, 1 / n_states), transition, intercepts, ar, covariances)


# ----------------------------------------------------------------- EM


def fit_em(X, n_states, init_strategy="kmeans++", seed=0, max_iter=500, tol=1e-6, init=None):
    """EM from one initialization (or warm start from `init`).

    Returns (params, log-likelihood history, converged). Convergence means the
    absolute log-likelihood change fell below tol.
    """
    if init is None:
        params = params_from_labels(X, initial_labels(X, n_states, init_strategy, seed), n_states)
    else:
        if init.n_states != n_states or init.n_features != X.shape[1]:
            raise ValueError("Warm-start parameters do not match n_states or the feature count.")
        params = MSVARParams(*(np.array(getattr(init, name), copy=True)
                               for name in ("start", "transition", "intercepts", "ar", "covariances")))
    history, converged = [], False
    for _ in range(max_iter):
        gamma, xi_sum, ll = posteriors(X, params)
        history.append(ll)
        if len(history) > 1 and abs(history[-1] - history[-2]) < tol:
            converged = True
            break
        start = gamma[0] + 1e-12
        transition = xi_sum + 1e-12
        transition /= transition.sum(axis=1, keepdims=True)
        intercepts, ar = regression_step(X, gamma, params.covariances, params.intercepts)
        covariances = covariance_step(X, gamma, intercepts, ar, params.covariances)
        params = MSVARParams(start / start.sum(), transition, intercepts, ar, covariances)
    return params, np.array(history), converged
