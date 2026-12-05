"""Check state alignment and the adjusted Rand index."""

import unittest

import numpy as np

from hmm.gaussian_hmm import HMMParams
from hmm.state_matching import adjusted_rand, align_to, match_states


def three_state_model(order=(0, 1, 2)):
    means = np.array([[-2.0, 0.0], [0.0, 1.0], [3.0, -1.0]])
    transition = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    order = np.array(order)
    return HMMParams(
        start=np.array([0.5, 0.3, 0.2])[order],
        transition=transition[np.ix_(order, order)],
        means=means[order],
        covariances=np.stack([np.eye(2) * (k + 1) for k in range(3)])[order],
    )


class TestMatching(unittest.TestCase):
    def test_match_recovers_permutation(self):
        reference = three_state_model()
        shuffled = three_state_model(order=(2, 0, 1))
        perm = match_states(reference.means, shuffled.means)
        np.testing.assert_array_equal(shuffled.means[perm], reference.means)

    def test_align_restores_all_parameters(self):
        reference = three_state_model()
        aligned = align_to(reference, three_state_model(order=(1, 2, 0)))
        np.testing.assert_array_equal(aligned.means, reference.means)
        np.testing.assert_array_equal(aligned.transition, reference.transition)
        np.testing.assert_array_equal(aligned.start, reference.start)
        np.testing.assert_array_equal(aligned.covariances, reference.covariances)


class TestAdjustedRand(unittest.TestCase):
    def test_identical_and_relabelled_paths_score_one(self):
        a = np.array([0, 0, 1, 1, 2, 2, 2])
        self.assertAlmostEqual(adjusted_rand(a, a), 1.0)
        self.assertAlmostEqual(adjusted_rand(a, (a + 1) % 3), 1.0)

    def test_known_value(self):
        # Contingency [[1, 1], [1, 1]]: index 0, expected 2/3, maximum 2 -> ARI = -0.5
        self.assertAlmostEqual(adjusted_rand([0, 0, 1, 1], [0, 1, 0, 1]), -0.5)

    def test_single_label_is_perfect_agreement(self):
        self.assertAlmostEqual(adjusted_rand(np.zeros(10), np.zeros(10)), 1.0)


if __name__ == "__main__":
    unittest.main()
