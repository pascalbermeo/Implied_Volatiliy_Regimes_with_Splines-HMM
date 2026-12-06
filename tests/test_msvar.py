"""Check the MSIH-VAR(1) against brute force, OLS and a simulated model."""

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal

from msvar.estimation import fit_em, initial_labels
from msvar.model import (
    MSVARParams,
    emission_rows,
    load_models,
    log_likelihood,
    long_run_means,
    n_free_parameters,
    order_states,
    posteriors,
    relabel,
    save_models,
    spectral_radius,
    viterbi,
)


def small_model():
    return MSVARParams(
        start=np.array([0.6, 0.4]),
        transition=np.array([[0.9, 0.1], [0.2, 0.8]]),
        intercepts=np.array([[0.0, 0.0], [0.6, -0.3]]),
        ar=np.array([[0.8, 0.1], [0.0, 0.7]]),
        covariances=np.array([0.1 * np.eye(2), [[0.3, 0.05], [0.05, 0.2]]]),
    )


def simulate(p, T, rng):
    states = np.empty(T, dtype=int)
    X = np.empty((T, p.n_features))
    states[0] = rng.choice(p.n_states, p=p.start)
    X[0] = long_run_means(p)[states[0]]
    for t in range(1, T):
        states[t] = rng.choice(p.n_states, p=p.transition[states[t - 1]])
        mean = p.intercepts[states[t]] + p.ar @ X[t - 1]
        X[t] = rng.multivariate_normal(mean, p.covariances[states[t]])
    return X, states


def brute_force(X, p):
    """Enumerate regime paths using the same emission convention as the model."""
    T, K = len(X), p.n_states
    valid = emission_rows(X)
    joint = {}
    for path in itertools.product(range(K), repeat=T):
        prob = p.start[path[0]]
        for t in range(1, T):
            prob *= p.transition[path[t - 1], path[t]]
        for t in range(T):
            if valid[t]:
                mean = p.intercepts[path[t]] + p.ar @ X[t - 1]
                prob *= multivariate_normal(mean, p.covariances[path[t]]).pdf(X[t])
        joint[path] = prob
    total = sum(joint.values())
    marginals = np.zeros((T, K))
    for path, prob in joint.items():
        for t, s in enumerate(path):
            marginals[t, s] += prob / total
    return np.log(total), marginals, np.array(max(joint, key=joint.get))


class TestLikelihood(unittest.TestCase):
    def setUp(self):
        self.p = small_model()
        self.X, _ = simulate(self.p, 7, np.random.default_rng(1))
        self.X[3] = np.nan

    def test_emission_rows_follow_convention(self):
        expected = np.array([False, True, True, False, False, True, True])
        np.testing.assert_array_equal(emission_rows(self.X), expected)

    def test_matches_brute_force(self):
        ll, marginals, path = brute_force(self.X, self.p)
        gamma, _, ll_fb = posteriors(self.X, self.p)
        self.assertAlmostEqual(ll, log_likelihood(self.X, self.p), places=8)
        self.assertAlmostEqual(ll, ll_fb, places=8)
        np.testing.assert_allclose(gamma, marginals, atol=1e-10)
        np.testing.assert_array_equal(viterbi(self.X, self.p), path)

    def test_value_after_missing_date_only_acts_as_lag(self):
        changed = self.X.copy()
        changed[4] += 5.0  # date after the missing one: no emission of its own
        a = posteriors(self.X, self.p)[2]
        b = posteriors(changed, self.p)[2]
        self.assertNotAlmostEqual(a, b)  # it still matters as the lag for date 5
        valid = emission_rows(changed)
        self.assertFalse(valid[4])


class TestEstimation(unittest.TestCase):
    def test_one_regime_is_ols_var(self):
        rng = np.random.default_rng(3)
        p = small_model()
        one = MSVARParams(np.array([1.0]), np.array([[1.0]]), p.intercepts[:1], p.ar, p.covariances[:1])
        X, _ = simulate(one, 800, rng)
        X[200] = np.nan
        fitted, history, converged = fit_em(X, 1)
        self.assertTrue(converged)
        valid = emission_rows(X)
        idx = np.flatnonzero(valid)
        design = np.column_stack([np.ones(len(idx)), X[idx - 1]])
        coef, *_ = np.linalg.lstsq(design, X[idx], rcond=None)
        np.testing.assert_allclose(fitted.intercepts[0], coef[0], atol=1e-8)
        np.testing.assert_allclose(fitted.ar, coef[1:].T, atol=1e-8)
        resid = X[idx] - design @ coef
        np.testing.assert_allclose(fitted.covariances[0], resid.T @ resid / len(idx) + 1e-6 * np.eye(2), atol=1e-8)

    def test_recovers_simulated_model_and_is_monotone(self):
        truth = small_model()
        X, _ = simulate(truth, 4000, np.random.default_rng(7))
        best = None
        for seed in range(3):
            fitted, history, converged = fit_em(X, 2, init_strategy="segments", seed=seed)
            self.assertTrue(np.all(np.diff(history) > -1e-6), "EM log-likelihood decreased")
            if best is None or history[-1] > best[1][-1]:
                best = (fitted, history)
        fitted = order_states(best[0])
        ordered_truth = order_states(truth)
        np.testing.assert_allclose(fitted.ar, ordered_truth.ar, atol=0.05)
        np.testing.assert_allclose(fitted.intercepts, ordered_truth.intercepts, atol=0.1)
        np.testing.assert_allclose(fitted.transition, ordered_truth.transition, atol=0.04)

    def test_warm_start_continues_and_rejects_mismatch(self):
        X, _ = simulate(small_model(), 1500, np.random.default_rng(11))
        fitted, history, _ = fit_em(X, 2, init_strategy="segments", seed=0)
        again, warm_history, converged = fit_em(X, 2, init=fitted)
        self.assertTrue(converged)
        self.assertGreaterEqual(warm_history[0], history[-1] - 1e-6)
        with self.assertRaises(ValueError):
            fit_em(X, 3, init=fitted)

    def test_initial_labels(self):
        X, _ = simulate(small_model(), 300, np.random.default_rng(5))
        X[10] = np.nan
        for strategy in ("kmeans++", "segments", "atm_quantile"):
            labels = initial_labels(X, 3, strategy, seed=1)
            self.assertEqual(labels[10], -1)
            self.assertTrue(set(labels[labels >= 0]) <= {0, 1, 2})
        with self.assertRaises(ValueError):
            initial_labels(X, 2, "nonsense", 0)


class TestUtilities(unittest.TestCase):
    def test_parameter_count(self):
        # d = 4, K = 2: 16 (A) + 2 * (4 + 10) + 2 transitions + 1 start
        self.assertEqual(n_free_parameters(2, 4), 16 + 28 + 2 + 1)

    def test_long_run_means_and_ordering(self):
        p = small_model()
        mu = long_run_means(p)
        np.testing.assert_allclose((np.eye(2) - p.ar) @ mu[1], p.intercepts[1])
        self.assertLess(spectral_radius(p), 1)
        flipped = relabel(p, np.array([1, 0]))
        np.testing.assert_allclose(order_states(flipped).intercepts, order_states(p).intercepts)

    def test_save_and_load_round_trip(self):
        p = small_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.npz"
            save_models(path, {"K2": p})
            loaded = load_models(path)["K2"]
        np.testing.assert_array_equal(loaded.ar, p.ar)
        np.testing.assert_array_equal(loaded.covariances, p.covariances)


if __name__ == "__main__":
    unittest.main()
