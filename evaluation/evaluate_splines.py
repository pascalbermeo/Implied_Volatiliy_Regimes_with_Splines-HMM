"""Placeholder for evaluating surface predictions on held-out option observations.

Read saved spline diagnostics and held-out observed/predicted IV values from
results/splines/. Produce surface error summaries, including RMSE and MAE, under
results/evaluation/. Reuse saved predictions rather than refitting surfaces here.
The holdout and aggregation rules require agreement in docs/pipeline.md.
"""


if __name__ == "__main__":
    raise NotImplementedError(
        "Spline evaluation is not implemented. See evaluation/README.md."
    )
