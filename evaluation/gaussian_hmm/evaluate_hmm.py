"""Placeholder for evaluating the Gaussian HMM regime models.

Implements docs/evaluation_protocol.md for the Gaussian-emission HMM:
- 2025 predictive log-likelihood, with paired differences and Newey-West SEs;
- descriptive fit criteria;
- out-of-sample regime behaviour (filtered probabilities);
- forward realized volatility by state;
- retrospective profiles.

Reads saved outputs from results/hmm/ and the processed underlying history.
Writes tables only under results/evaluation/gaussian_hmm/<run>/. Shared
metrics come from evaluation/common/. Never refits a model.
"""


if __name__ == "__main__":
    raise NotImplementedError(
        "Gaussian HMM evaluation is not implemented. See evaluation/README.md."
    )
