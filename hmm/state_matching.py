"""Compare state labelings across HMM fits.

State numbers are arbitrary within a fit. These helpers align one fit's states
to a reference fit and measure how similar two decoded paths are, regardless
of how the labels are numbered.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from hmm.gaussian_hmm import HMMParams, relabel_by


def match_states(reference_means, other_means):
    """Permutation `perm` with other state perm[i] matched to reference state i.

    Uses the Hungarian algorithm on squared Euclidean distances between state
    means (standardized feature units).
    """
    cost = ((reference_means[:, None, :] - other_means[None]) ** 2).sum(axis=2)
    _, columns = linear_sum_assignment(cost)
    return columns


def align_to(reference: HMMParams, other: HMMParams) -> HMMParams:
    """Relabel `other` so that its state i is the one matched to reference state i."""
    return relabel_by(other, match_states(reference.means, other.means))


def adjusted_rand(a, b):
    """Adjusted Rand index between two label vectors (label-permutation free)."""
    table = pd.crosstab(np.asarray(a), np.asarray(b)).to_numpy()

    def comb(n):
        return n * (n - 1) / 2

    sum_cells = comb(table).sum()
    sum_rows = comb(table.sum(axis=1)).sum()
    sum_cols = comb(table.sum(axis=0)).sum()
    expected = sum_rows * sum_cols / comb(len(a))
    maximum = (sum_rows + sum_cols) / 2
    if maximum == expected:
        return 1.0
    return float((sum_cells - expected) / (maximum - expected))
