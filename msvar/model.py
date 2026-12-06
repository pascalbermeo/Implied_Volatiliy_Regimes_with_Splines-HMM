"""Regime-switching VAR(1) with a shared autoregressive matrix (MSIH-VAR).

    y_t = c_{s_t} + A y_{t-1} + e_t,   e_t ~ N(0, Sigma_{s_t})

The hidden regime s_t follows a first-order Markov chain. A is shared across
regimes; intercepts c_k and covariances Sigma_k are regime-specific.

Likelihood conventions (docs/evaluation_protocol_msvar.md, section 2):
- The first date has no lag, so it contributes no emission (density 1).
- A missing date contributes no emission. The date after a missing date also
  contributes none, because its lag is missing; it then serves as the lag for
  the following date. Nothing is imputed.

The scaled forward/backward recursions are reused from hmm.gaussian_hmm; they
only need a (T, K) matrix of log emission densities plus start/transition.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from hmm.gaussian_hmm import backward, forward


@dataclass
class MSVARParams:
    """Parameters of a K-regime MSIH-VAR(1) on d features."""

    start: np.ndarray  # (K,)
    transition: np.ndarray  # (K, K) rows sum to one
    intercepts: np.ndarray  # (K, d)
    ar: np.ndarray  # (d, d) shared A
    covariances: np.ndarray  # (K, d, d)

    @property
    def n_states(self) -> int:
        return len(self.start)

    @property
    def n_features(self) -> int:
        return self.intercepts.shape[1]


PARAMETER_NAMES = ("start", "transition", "intercepts", "ar", "covariances")


def n_free_parameters(n_states: int, n_features: int) -> int:
    """Shared A, per-regime intercept and full covariance, transitions, start."""
    d = n_features
    return d * d + n_states * (d + d * (d + 1) // 2) + n_states * (n_states - 1) + (n_states - 1)


def emission_rows(X: np.ndarray) -> np.ndarray:
    """Dates that contribute an emission: observed, with an observed previous date."""
    observed = ~np.isnan(X).any(axis=1)
    valid = np.zeros(len(X), dtype=bool)
    valid[1:] = observed[1:] & observed[:-1]
    return valid


def emission_log_density(X: np.ndarray, params: MSVARParams) -> np.ndarray:
    """(T, K) log densities of y_t given y_{t-1} and regime; zero where no emission."""
    valid = emission_rows(X)
    log_b = np.zeros((len(X), params.n_states))
    if not valid.any():
        return log_b
    y = X[valid]
    lag = X[np.flatnonzero(valid) - 1]
    predicted_common = lag @ params.ar.T
    for k in range(params.n_states):
        residual = y - params.intercepts[k] - predicted_common
        log_b[valid, k] = multivariate_normal(np.zeros(params.n_features), params.covariances[k]).logpdf(residual)
    return log_b


def posteriors(X: np.ndarray, params: MSVARParams):
    """Smoothed state probabilities, summed pairwise posteriors, log-likelihood."""
    log_b = emission_log_density(X, params)
    log_alpha, log_c = forward(log_b, params)
    log_beta = backward(log_b, params, log_c)
    gamma = np.exp(log_alpha + log_beta)
    gamma /= gamma.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        log_A = np.log(params.transition)
    log_xi = (
        log_alpha[:-1, :, None]
        + log_A[None]
        + (log_b[1:] + log_beta[1:])[:, None, :]
        - log_c[1:, None, None]
    )
    xi_sum = np.exp(logsumexp(log_xi, axis=0))
    return gamma, xi_sum, float(log_c.sum())


def log_likelihood(X: np.ndarray, params: MSVARParams) -> float:
    """Conditional log-likelihood log p(y_2..y_T | y_1)."""
    _, log_c = forward(emission_log_density(X, params), params)
    return float(log_c.sum())


def stepwise_log_likelihood(X: np.ndarray, params: MSVARParams) -> np.ndarray:
    """Per-date predictive terms log p(y_t | y_1..y_{t-1}); zero where no emission."""
    _, log_c = forward(emission_log_density(X, params), params)
    return log_c


def filtered_probabilities(X: np.ndarray, params: MSVARParams) -> np.ndarray:
    """P(s_t | y_1..y_t), real time."""
    log_alpha, _ = forward(emission_log_density(X, params), params)
    return np.exp(log_alpha)


def predicted_probabilities(X: np.ndarray, params: MSVARParams) -> np.ndarray:
    """P(s_t | y_1..y_{t-1}): one-step-ahead regime probabilities."""
    filtered = filtered_probabilities(X, params)
    return np.vstack([params.start, filtered[:-1] @ params.transition])


def viterbi(X: np.ndarray, params: MSVARParams) -> np.ndarray:
    """Most likely regime path given the whole sequence (retrospective)."""
    log_b = emission_log_density(X, params)
    with np.errstate(divide="ignore"):
        log_A = np.log(params.transition)
        delta = np.log(params.start) + log_b[0]
    T, K = log_b.shape
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        scores = delta[:, None] + log_A
        back[t] = scores.argmax(axis=0)
        delta = scores.max(axis=0) + log_b[t]
    path = np.empty(T, dtype=int)
    path[-1] = int(delta.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def spectral_radius(params: MSVARParams) -> float:
    """Largest absolute eigenvalue of A; below 1 means mean-reverting dynamics."""
    return float(np.max(np.abs(np.linalg.eigvals(params.ar))))


def long_run_means(params: MSVARParams) -> np.ndarray:
    """mu_k = (I - A)^{-1} c_k, the level each regime pulls towards (NaN if non-stationary)."""
    if spectral_radius(params) >= 1:
        return np.full_like(params.intercepts, np.nan)
    identity = np.eye(params.n_features)
    return np.linalg.solve(identity - params.ar, params.intercepts.T).T


def relabel(params: MSVARParams, order: np.ndarray) -> MSVARParams:
    """New regime i is old regime order[i]; A is unchanged."""
    return MSVARParams(
        params.start[order],
        params.transition[np.ix_(order, order)],
        params.intercepts[order],
        params.ar.copy(),
        params.covariances[order],
    )


def order_states(params: MSVARParams) -> MSVARParams:
    """Order regimes by long-run log-ATM level (intercept if non-stationary)."""
    mu = long_run_means(params)
    key = params.intercepts[:, 0] if np.isnan(mu).any() else mu[:, 0]
    return relabel(params, np.argsort(key))


def save_models(path, models: dict) -> None:
    """Store parameters keyed '<candidate>__<name>' (load without pickle)."""
    arrays = {f"{cid}__{name}": getattr(p, name) for cid, p in models.items() for name in PARAMETER_NAMES}
    np.savez(path, **arrays)


def load_models(path) -> dict:
    data = np.load(path, allow_pickle=False)
    ids = sorted({key.split("__")[0] for key in data.files})
    return {cid: MSVARParams(*(data[f"{cid}__{name}"] for name in PARAMETER_NAMES)) for cid in ids}
