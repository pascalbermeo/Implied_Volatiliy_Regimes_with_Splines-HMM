"""Placeholder for extracting comparable daily features from fitted surfaces.

Read saved surface fits and their basis specifications from results/splines/.
The proposed output is results/splines/daily_features.parquet, retaining date,
split, fit status, and features for level, skew, curvature, and term structure.
Feature definitions and the final schema require agreement in docs/pipeline.md.
"""


if __name__ == "__main__":
    raise NotImplementedError(
        "Surface-feature extraction is not implemented. See splines/README.md."
    )
