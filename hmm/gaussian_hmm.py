"""Gaussian-emission hidden Markov model written with NumPy and SciPy.

All recursions run in log space. A row of observations containing NaN is a
missing date: its emission log-density is set to zero, so the hidden state
still transitions through that date but the date adds no evidence. This keeps
separated dates from silently becoming adjacent observations.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

COVARIANCE_FLOOR = 1e-6


@dataclass
class HMMParams:
    """Parameters of a K-state HMM with d-dimensional Gaussian emissions."""

    start: np.ndarray  # (K,) initial state probabilities
    transition: np.ndarray  # (K, K) rows sum to one: P(s_t = j | s_{t-1} = i)
    means: np.ndarray  # (K, d)
    covariances: np.ndarray  # (K, d, d) full, or diagonal stored as full

    @property
    def n_states(self) -> int:
        return len(self.start)

    @property
    def n_features(self) -> int:
        return self.means.shape[1]


def n_free_parameters(n_states: int, n_features: int, covariance_type: str) -> int:
    """Count free parameters for AIC/BIC."""
    if covariance_type == "full":
        per_state_cov = n_features * (n_features + 1) // 2
    else:
        per_state_cov = n_features
    start = n_states - 1
    transition = n_states * (n_states - 1)
    emission = n_states * (n_features + per_state_cov)
    return start + transition + emission


def emission_log_density(X: np.ndarray, params: HMMParams) -> np.ndarray:
    """Return (T, K) log emission densities; missing rows are zero."""
    observed = ~np.isnan(X).any(axis=1)
    log_b = np.zeros((len(X), params.n_states))
    for k in range(params.n_states):
        dist = multivariate_normal(params.means[k], params.covariances[k])
        log_b[observed, k] = dist.logpdf(X[observed])
    return log_b


def forward(log_b: np.ndarray, params: HMMParams):
    """Scaled forward pass.

    Returns log alpha (T, K) normalized to filtered log-probabilities, and the
    per-step log normalizers c_t = log p(y_t | y_{1:t-1}). Their sum is the
    sequence log-likelihood.
    """
    # Rabiner scaling in probability space. Each emission row is shifted by
    # its maximum before exponentiating, and the shift is added back to log_c.
    T, K = log_b.shape
    shift = log_b.max(axis=1)
    b = np.exp(log_b - shift[:, None])
    A = params.transition
    alpha = np.empty((T, K))
    log_c = np.empty(T)
    current = params.start * b[0]
    for t in range(T):
        if t > 0:
            current = (alpha[t - 1] @ A) * b[t]
        total = current.sum()
        alpha[t] = current / total
        log_c[t] = np.log(total) + shift[t]
    with np.errstate(divide="ignore"):
        return np.log(alpha), log_c


def backward(log_b: np.ndarray, params: HMMParams, log_c: np.ndarray) -> np.ndarray:
    """Backward pass scaled with the forward normalizers."""
    T, K = log_b.shape
    shift = log_b.max(axis=1)
    b = np.exp(log_b - shift[:, None])
    scale = np.exp(log_c - shift)  # normalizer for the shifted emissions
    A = params.transition
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (b[t + 1] * beta[t + 1]) / scale[t + 1]
    with np.errstate(divide="ignore"):
        return np.log(beta)


def smoothed_posteriors(X: np.ndarray, params: HMMParams):
    """Return smoothed state probabilities, pairwise sums, and log-likelihood."""
    log_b = emission_log_density(X, params)
    log_alpha, log_c = forward(log_b, params)
    log_beta = backward(log_b, params, log_c)
    gamma = np.exp(log_alpha + log_beta)
    gamma /= gamma.sum(axis=1, keepdims=True)

    # Expected transition counts summed over time.
    log_A = np.log(params.transition)
    log_xi = (
        log_alpha[:-1, :, None]
        + log_A[None]
        + (log_b[1:] + log_beta[1:])[:, None, :]
        - log_c[1:, None, None]
    )
    xi_sum = np.exp(logsumexp(log_xi, axis=0))
    return gamma, xi_sum, float(log_c.sum())


def filtered_probabilities(X: np.ndarray, params: HMMParams) -> np.ndarray:
    """P(s_t | y_1..y_t): uses only information available on each date."""
    log_alpha, _ = forward(emission_log_density(X, params), params)
    return np.exp(log_alpha)


def log_likelihood(X: np.ndarray, params: HMMParams) -> float:
    """Sequence log-likelihood log p(y_1..y_T)."""
    _, log_c = forward(emission_log_density(X, params), params)
    return float(log_c.sum())


def stepwise_log_likelihood(X: np.ndarray, params: HMMParams) -> np.ndarray:
    """Per-date predictive terms log p(y_t | y_1..y_{t-1}); zero on missing dates."""
    _, log_c = forward(emission_log_density(X, params), params)
    return log_c


def viterbi(X: np.ndarray, params: HMMParams) -> np.ndarray:
    """Most likely state path given the full sequence."""
    log_b = emission_log_density(X, params)
    log_A = np.log(params.transition)
    T, K = log_b.shape
    delta = np.log(params.start) + log_b[0]
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        scores = delta[:, None] + log_A
        back[t] = scores.argmax(axis=0)
        delta = scores.max(axis=0) + log_b[t]
    path = np.empty(T, dtype=int)
    path[-1] = delta.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _regularize(cov: np.ndarray, covariance_type: str) -> np.ndarray:
    """Keep covariances positive definite; zero off-diagonals if diagonal."""
    if covariance_type == "diag":
        cov = np.diag(np.diag(cov))
    return cov + COVARIANCE_FLOOR * np.eye(len(cov))


def kmeans_plus_plus_init(X, n_states, covariance_type, rng) -> HMMParams:
    """Initialize means with k-means++ seeding and a few Lloyd iterations."""
    data = X[~np.isnan(X).any(axis=1)]
    centers = [data[rng.integers(len(data))]]
    for _ in range(1, n_states):
        dist2 = np.min([((data - c) ** 2).sum(axis=1) for c in centers], axis=0)
        centers.append(data[rng.choice(len(data), p=dist2 / dist2.sum())])
    centers = np.array(centers)
    for _ in range(20):
        labels = ((data[:, None, :] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
        for k in range(n_states):
            if np.any(labels == k):
                centers[k] = data[labels == k].mean(axis=0)

    pooled = np.cov(data, rowvar=False)
    covariances = np.empty((n_states, data.shape[1], data.shape[1]))
    for k in range(n_states):
        members = data[labels == k]
        cov = np.cov(members, rowvar=False) if len(members) > data.shape[1] else pooled
        covariances[k] = _regularize(cov, covariance_type)

    # Persistent starting transitions: daily regimes rarely switch.
    stay = 0.95 if n_states > 1 else 1.0
    transition = np.full((n_states, n_states), (1 - stay) / max(n_states - 1, 1))
    np.fill_diagonal(transition, stay)
    start = np.full(n_states, 1 / n_states)
    return HMMParams(start, transition, centers, covariances)


def _params_from_labels(data, labels, n_states, covariance_type) -> HMMParams:
    """Emission parameters from a hard labelling, with persistent starting transitions."""
    pooled = np.cov(data, rowvar=False)
    means = np.empty((n_states, data.shape[1]))
    covariances = np.empty((n_states, data.shape[1], data.shape[1]))
    for k in range(n_states):
        members = data[labels == k]
        means[k] = members.mean(axis=0) if len(members) else data.mean(axis=0)
        cov = np.cov(members, rowvar=False) if len(members) > data.shape[1] else pooled
        covariances[k] = _regularize(cov, covariance_type)
    stay = 0.95 if n_states > 1 else 1.0
    transition = np.full((n_states, n_states), (1 - stay) / max(n_states - 1, 1))
    np.fill_diagonal(transition, stay)
    return HMMParams(np.full(n_states, 1 / n_states), transition, means, covariances)


def segment_init(X, n_states, covariance_type, rng, mean_length=40) -> HMMParams:
    """Random persistent labelling: contiguous blocks of dates get random states.

    Block lengths are geometric with the given mean (in trading days), and
    each block's state is drawn uniformly. Because regimes are persistent,
    this explores partitions that k-means in feature space does not reach.
    """
    T = len(X)
    labels = np.empty(T, dtype=int)
    t = 0
    while t < T:
        length = int(rng.geometric(1 / mean_length))
        labels[t : t + length] = rng.integers(n_states)
        t += length
    observed = ~np.isnan(X).any(axis=1)
    return _params_from_labels(X[observed], labels[observed], n_states, covariance_type)


def quantile_init(X, n_states, covariance_type, column=0) -> HMMParams:
    """Deterministic labelling by equal-count quantile bins of one feature.

    With column 0 (standardized log ATM level), this starts EM from a pure
    volatility-level ladder.
    """
    data = X[~np.isnan(X).any(axis=1)]
    edges = np.quantile(data[:, column], np.linspace(0, 1, n_states + 1)[1:-1])
    labels = np.searchsorted(edges, data[:, column], side="right")
    return _params_from_labels(data, labels, n_states, covariance_type)


INIT_STRATEGIES = ("kmeans++", "segments", "atm_quantile")


def initial_parameters(X, n_states, covariance_type, strategy="kmeans++", seed=0) -> HMMParams:
    """Starting parameters for EM under one named initialization strategy."""
    if strategy == "kmeans++":
        return kmeans_plus_plus_init(X, n_states, covariance_type, np.random.default_rng(seed))
    if strategy == "segments":
        return segment_init(X, n_states, covariance_type, np.random.default_rng(seed))
    if strategy == "atm_quantile":
        return quantile_init(X, n_states, covariance_type, column=0)
    raise ValueError(f"Unknown initialization strategy {strategy!r}; use one of {INIT_STRATEGIES}.")


def baum_welch(X, n_states, covariance_type="full", seed=0, max_iter=500, tol=1e-6, init=None,
               init_strategy="kmeans++"):
    """Fit by EM from one initialization, or from `init` (warm start).

    Returns the fitted parameters and a history of log-likelihoods. Convergence
    means the log-likelihood change fell below tol (absolute, per sequence).
    `init_strategy` is one of INIT_STRATEGIES; `seed` drives the random ones.
    When `init` is given, EM starts from those parameters instead.
    """
    if init is None:
        params = initial_parameters(X, n_states, covariance_type, init_strategy, seed)
    else:
        if init.n_states != n_states or init.n_features != X.shape[1]:
            raise ValueError("Warm-start parameters do not match n_states or the feature count.")
        params = HMMParams(
            init.start.copy(), init.transition.copy(), init.means.copy(), init.covariances.copy()
        )
    observed = ~np.isnan(X).any(axis=1)
    X_obs = X[observed]
    history = []
    converged = False
    for _ in range(max_iter):
        gamma, xi_sum, ll = smoothed_posteriors(X, params)
        history.append(ll)
        if len(history) > 1 and abs(history[-1] - history[-2]) < tol:
            converged = True
            break

        # M-step. Missing dates inform transitions but not emissions.
        start = gamma[0] + 1e-12
        transition = xi_sum + 1e-12
        transition /= transition.sum(axis=1, keepdims=True)
        weights = gamma[observed]
        totals = weights.sum(axis=0) + 1e-12
        means = (weights.T @ X_obs) / totals[:, None]
        covariances = np.empty_like(params.covariances)
        for k in range(n_states):
            centered = X_obs - means[k]
            cov = (weights[:, k, None] * centered).T @ centered / totals[k]
            covariances[k] = _regularize(cov, covariance_type)
        params = HMMParams(start / start.sum(), transition, means, covariances)

    return params, np.array(history), converged


def relabel_by(params: HMMParams, order: np.ndarray) -> HMMParams:
    """Permute state labels so that new state i is old state order[i]."""
    return HMMParams(
        params.start[order],
        params.transition[np.ix_(order, order)],
        params.means[order],
        params.covariances[order],
    )
