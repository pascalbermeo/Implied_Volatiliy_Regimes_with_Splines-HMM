"""Extract fixed-coordinate features only where observed data support them."""

import numpy as np
import pandas as pd

from .fit_surfaces import SplineConfig, SurfaceFit, predict_surface


FEATURE_NAMES = ("atm_level", "downside_skew", "curvature", "term_structure")
MONEYNESS_STEP = 0.05
SHORT_MATURITY = 30 / 365
LONG_MATURITY = 90 / 365
ANCHORS = {
    "downside_30d": (-MONEYNESS_STEP, SHORT_MATURITY),
    "atm_30d": (0.0, SHORT_MATURITY),
    "upside_30d": (MONEYNESS_STEP, SHORT_MATURITY),
    "atm_90d": (0.0, LONG_MATURITY),
}


def supported_points(frame: pd.DataFrame, x, maturity) -> np.ndarray:
    """Require strike support at both neighboring observed maturity levels.

    At an observed maturity, only that maturity's strike range is required.
    This rules out extrapolation across the irregular observed boundary, but
    does not guarantee dense coverage inside the bracketing rectangle.
    """
    x, maturity = np.broadcast_arrays(
        np.asarray(x, dtype=float), np.asarray(maturity, dtype=float)
    )
    supported = np.zeros(x.size, dtype=bool)
    ranges = frame.groupby("maturity_years")["log_moneyness"].agg(["min", "max"])
    if ranges.empty:
        return supported.reshape(x.shape)
    levels = ranges.index.to_numpy(dtype=float)
    lower_x = ranges["min"].to_numpy()
    upper_x = ranges["max"].to_numpy()
    for i, (point_x, point_t) in enumerate(zip(x.ravel(), maturity.ravel())):
        if not np.isfinite(point_x) or not np.isfinite(point_t):
            continue
        exact = np.flatnonzero(np.isclose(levels, point_t, rtol=0, atol=1e-12))
        if exact.size:
            neighbors = exact[:1]
        else:
            right = np.searchsorted(levels, point_t)
            if right == 0 or right == len(levels):
                continue
            neighbors = np.array([right - 1, right])
        supported[i] = np.all(
            (point_x >= lower_x[neighbors] - 1e-12)
            & (point_x <= upper_x[neighbors] + 1e-12)
        )
    return supported.reshape(x.shape)


def extract_features(
    fit: SurfaceFit, frame: pd.DataFrame, config: SplineConfig
) -> tuple[dict, dict]:
    """Return all four features, or explicit missing values if any anchor fails."""
    points = np.array(list(ANCHORS.values()))
    supported = supported_points(frame, points[:, 0], points[:, 1])
    support = dict(zip(ANCHORS, supported.tolist()))
    features = dict.fromkeys(FEATURE_NAMES, np.nan)
    if not supported.all():
        return {"fit_status": "unsupported_features", **features}, support
    values = predict_surface(fit, points[:, 0], points[:, 1], config)
    if not np.isfinite(values).all() or (values <= 0).any():
        return {"fit_status": "invalid_feature_predictions", **features}, support
    downside, atm, upside, longer = values
    features.update(
        atm_level=float(atm),
        downside_skew=float((downside - atm) / MONEYNESS_STEP),
        curvature=float((downside - 2 * atm + upside) / MONEYNESS_STEP**2),
        term_structure=float((longer - atm) / (LONG_MATURITY - SHORT_MATURITY)),
    )
    return {"fit_status": "ok", **features}, support
