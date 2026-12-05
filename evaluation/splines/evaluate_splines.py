"""Placeholder for evaluating spline surfaces on held-out option observations.

Reads saved diagnostics and held-out observed and predicted IV from
results/splines/full_study_v1/ (model_role = score only). Produces RMSE, MAE,
mean daily RMSE and the 7-30-day error by split and by maturity/moneyness
bucket, against the constant daily-IV baseline. Writes under
results/evaluation/splines/<run>/. Never refits surfaces.

Shared by every regime model, so it lives outside the model folders.
"""


if __name__ == "__main__":
    raise NotImplementedError(
        "Spline evaluation is not implemented. See evaluation/README.md."
    )
