"""Placeholder runner for the Gaussian HMM evaluation (one run per protocol).

Coordinates evaluate_hmm.py and plot_results.py into a new folder
results/evaluation/gaussian_hmm/<run>/ (eval_v1 for the first run). Records the
protocol commit, frozen-spec hash and input run IDs in run.json. Other models
have their own runner under evaluation/<model>/.
"""


if __name__ == "__main__":
    raise NotImplementedError(
        "The Gaussian HMM evaluation runner is not implemented. See evaluation/README.md."
    )
