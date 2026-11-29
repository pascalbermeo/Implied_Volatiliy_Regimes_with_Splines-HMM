"""Placeholder for deriving dated regimes and probabilities from a fitted HMM.

Read saved HMM parameters, fitted feature transformations, and daily features.
Save dated state assignments and probabilities under results/hmm/, identifying
whether inference is filtered, smoothed, or a decoded state path. Missing feature
dates require explicit sequence handling. See docs/pipeline.md for open choices.
"""


if __name__ == "__main__":
    raise NotImplementedError(
        "Regime inference is not implemented. See hmm/README.md."
    )
