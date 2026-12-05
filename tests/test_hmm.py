"""Check HMM recursions against brute force and recover a simulated model."""

import itertools
import unittest

import numpy as np
from scipy.stats import multivariate_normal

from hmm.fit_hmm import initializations
from hmm.gaussian_hmm import (
    HMMParams,
    baum_welch,
    filtered_probabilities,
    log_likelihood,
    n_free_parameters,
    quantile_init,
    segment_init,
    smoothed_posteriors,
    viterbi,
)


def small_model():
    return HMMParams(
        start=np.array([0.6, 0.4]),
        transition=np.array([[0.9, 0.1], [0.2, 0.8]]),
        means=np.array([[0.0, 0.0], [2.0, -1.0]]),
        covariances=np.array([np.eye(2), [[1.0, 0.3], [0.3, 0.5]]]),
    )


def brute_force(X, p):
    """Enumerate all state paths; missing rows contribute density 1."""
    T, K = len(X), p.n_states
    joint = {}
    for path in itertools.product(range(K), repeat=T):
        prob = p.start[path[0]]
        for t in range(1, T):
            prob *= p.transition[path[t - 1], path[t]]
        for t, s in enumerate(path):
            if not np.isnan(X[t]).any():
                prob *= multivariate_normal(p.means[s], p.covariances[s]).pdf(X[t])
        joint[path] = prob
    total = sum(joint.values())
    marg = np.zeros((T, K))
    for path, prob in joint.items():
        for t, s in enumerate(path):
            marg[t, s] += prob / total
    return np.log(total), marg, np.array(max(joint, key=joint.get))


def simulate(p, T, rng):
    states = np.empty(T, dtype=int)
    states[0] = rng.choice(p.n_states, p=p.start)
    for t in range(1, T):
        states[t] = rng.choice(p.n_states, p=p.transition[states[t - 1]])
    X = np.array([rng.multivariate_normal(p.means[s], p.covariances[s]) for s in states])
    return X, states


class TestRecursions(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.p = small_model()
        self.X, _ = simulate(self.p, 6, rng)
        self.X[3] = np.nan  # a missing date inside the sequence

    def test_matches_brute_force(self):
        ll, marg, path = brute_force(self.X, self.p)
        gamma, _, ll_fb = smoothed_posteriors(self.X, self.p)
        self.assertAlmostEqual(ll, log_likelihood(self.X, self.p), places=8)
        self.assertAlmostEqual(ll, ll_fb, places=8)
        np.testing.assert_allclose(gamma, marg, atol=1e-10)
        np.testing.assert_array_equal(viterbi(self.X, self.p), path)

    def test_filtered_last_equals_smoothed_last(self):
        gamma, _, _ = smoothed_posteriors(self.X, self.p)
        filtered = filtered_probabilities(self.X, self.p)
        np.testing.assert_allclose(filtered[-1], gamma[-1], atol=1e-12)

    def test_filtered_uses_no_future(self):
        filtered_full = filtered_probabilities(self.X, self.p)
        filtered_prefix = filtered_probabilities(self.X[:4], self.p)
        np.testing.assert_allclose(filtered_full[:4], filtered_prefix, atol=1e-12)

    def test_missing_date_is_a_transition_not_skipped(self):
        # Dropping the missing row would change the likelihood.
        dropped = np.delete(self.X, 3, axis=0)
        self.assertNotAlmostEqual(
            log_likelihood(self.X, self.p), log_likelihood(dropped, self.p), places=6
        )


class TestEstimation(unittest.TestCase):
    def test_recovers_simulated_parameters(self):
        truth = small_model()
        X, _ = simulate(truth, 3000, np.random.default_rng(7))
        fitted, history, converged = baum_welch(X, 2, "full", seed=0)
        self.assertTrue(converged)
        self.assertTrue(np.all(np.diff(history) > -1e-6), "EM log-likelihood decreased")
        order = np.argsort(fitted.means[:, 0])
        np.testing.assert_allclose(fitted.means[order], truth.means, atol=0.1)
        np.testing.assert_allclose(
            fitted.transition[np.ix_(order, order)], truth.transition, atol=0.03
        )

    def test_one_state_is_gaussian_mle(self):
        X = np.random.default_rng(3).normal(size=(500, 3))
        fitted, _, _ = baum_welch(X, 1, "full")
        np.testing.assert_allclose(fitted.means[0], X.mean(axis=0), atol=1e-10)
        np.testing.assert_allclose(fitted.covariances[0], np.cov(X.T, bias=True), atol=1e-5)

    def test_warm_start_continues_from_given_parameters(self):
        truth = small_model()
        X, _ = simulate(truth, 1500, np.random.default_rng(11))
        fitted, history, _ = baum_welch(X, 2, "full", seed=0)
        refit, warm_history, converged = baum_welch(X, 2, "full", init=fitted)
        self.assertTrue(converged)
        self.assertLessEqual(len(warm_history), 5)
        self.assertGreaterEqual(warm_history[0], history[-1] - 1e-6)
        np.testing.assert_allclose(refit.means, fitted.means, atol=1e-3)

    def test_warm_start_does_not_modify_init(self):
        X, _ = simulate(small_model(), 200, np.random.default_rng(5))
        init = small_model()
        before = init.means.copy()
        baum_welch(X, 2, "full", init=init, max_iter=3)
        np.testing.assert_array_equal(init.means, before)

    def test_warm_start_rejects_wrong_state_count(self):
        X, _ = simulate(small_model(), 50, np.random.default_rng(2))
        with self.assertRaises(ValueError):
            baum_welch(X, 3, "full", init=small_model())

    def test_quantile_init_orders_states_by_first_feature(self):
        X, _ = simulate(small_model(), 400, np.random.default_rng(4))
        init = quantile_init(X, 2, "full", column=0)
        self.assertLess(init.means[0, 0], init.means[1, 0])
        np.testing.assert_allclose(init.transition.sum(axis=1), 1.0)

    def test_segment_init_is_seeded_and_tolerates_missing_rows(self):
        X, _ = simulate(small_model(), 300, np.random.default_rng(6))
        X[10] = np.nan
        a = segment_init(X, 2, "full", np.random.default_rng(1))
        b = segment_init(X, 2, "full", np.random.default_rng(1))
        np.testing.assert_array_equal(a.means, b.means)
        self.assertTrue(np.all(np.isfinite(a.covariances)))

    def test_default_strategy_is_unchanged_kmeans(self):
        X, _ = simulate(small_model(), 300, np.random.default_rng(8))
        a, ha, _ = baum_welch(X, 2, "full", seed=3)
        b, hb, _ = baum_welch(X, 2, "full", seed=3, init_strategy="kmeans++")
        np.testing.assert_array_equal(ha, hb)

    def test_unknown_strategy_rejected(self):
        X, _ = simulate(small_model(), 50, np.random.default_rng(9))
        with self.assertRaises(ValueError):
            baum_welch(X, 2, "full", init_strategy="nonsense")

    def test_initializations_list(self):
        pairs = initializations([0, 1], ["kmeans++", "segments", "atm_quantile"], 3)
        self.assertEqual(pairs, [("kmeans++", 0), ("kmeans++", 1), ("segments", 0), ("segments", 1),
                                 ("atm_quantile", -1)])
        self.assertEqual(initializations([0, 1], ["segments"], 1), [("segments", 0)])

    def test_parameter_count(self):
        # K=2, d=4 full: 1 start + 2 transition + 2*(4 + 10) emission
        self.assertEqual(n_free_parameters(2, 4, "full"), 31)
        self.assertEqual(n_free_parameters(3, 4, "diag"), 2 + 6 + 3 * 8)


if __name__ == "__main__":
    unittest.main()
