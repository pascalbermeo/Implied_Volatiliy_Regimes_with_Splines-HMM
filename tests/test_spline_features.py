"""Check feature units and support against independently known surfaces."""

import unittest

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

from splines.extract_features import (
    ANCHORS,
    FEATURE_NAMES,
    SHORT_MATURITY,
    extract_features,
    supported_points,
)
from splines.fit_surfaces import SplineConfig, SurfaceFit, make_knots


def observation_bounds(slices):
    """Build observed strike endpoints for (days, minimum x, maximum x)."""
    return pd.DataFrame(
        [(days / 365, x) for days, lower, upper in slices for x in (lower, upper)],
        columns=["maturity_years", "log_moneyness"],
    )


class ObservedSupportTests(unittest.TestCase):
    def setUp(self):
        self.frame = observation_bounds(
            [(20, -0.10, 0.10), (60, 0.0, 0.10), (120, -0.10, 0.10)]
        )

    def test_irregular_boundary_rejects_global_rectangle_interpolation(self):
        x, maturity = -0.05, SHORT_MATURITY
        # This point is inside both overall coordinate ranges, but one of its
        # adjacent expiry slices has no observed downside strikes.
        self.assertTrue(self.frame.log_moneyness.min() < x < self.frame.log_moneyness.max())
        self.assertTrue(self.frame.maturity_years.min() < maturity < self.frame.maturity_years.max())
        self.assertFalse(bool(supported_points(self.frame, x, maturity)))
        self.assertTrue(bool(supported_points(self.frame, 0.05, maturity)))

    def test_exact_expiry_needs_only_its_own_strike_range(self):
        np.testing.assert_array_equal(
            supported_points(self.frame, [-0.05, -0.05, -0.05], np.array([20, 60, 120]) / 365),
            [True, False, True],
        )

    def test_support_excludes_extrapolation_and_nonfinite_coordinates(self):
        np.testing.assert_array_equal(
            supported_points(
                self.frame,
                [0, 0, 0.11, np.nan, 0],
                [10 / 365, 180 / 365, 60 / 365, SHORT_MATURITY, np.nan],
            ),
            [False, False, False, False, False],
        )


class FeatureDefinitionTests(unittest.TestCase):
    def setUp(self):
        self.config = SplineConfig()
        self.frame = observation_bounds([(10, -0.20, 0.20), (180, -0.20, 0.20)])

    def polynomial_fit(self, polynomial):
        """Represent an analytic polynomial independently via SciPy collocation.

        No production fitter is used here: feature checks should distinguish
        prediction and feature-definition mistakes from smoothing error.
        """
        knots_x, knots_t = make_knots(self.config)
        degree = self.config.degree

        def collocation(knots):
            count = len(knots) - degree - 1
            nodes = np.array([np.mean(knots[i + 1 : i + degree + 1]) for i in range(count)])
            basis = BSpline(knots, np.eye(count), degree)(nodes)
            return nodes, basis

        x, basis_x = collocation(knots_x)
        maturity, basis_t = collocation(knots_t)
        values = polynomial(x[:, None], maturity[None, :])
        coefficients = np.linalg.solve(
            basis_t, np.linalg.solve(basis_x, values).T
        ).T
        return SurfaceFit(coefficients, 1.0, 0.0, 0.0)

    def test_polynomial_has_expected_feature_signs_and_units(self):
        # IV is decimal annualized volatility; time is in years. The finite
        # downside difference contains +2*h in addition to the linear slope.
        fit = self.polynomial_fit(lambda x, t: 0.20 - 0.40 * x + 2 * x**2 + 0.15 * t)
        features, support = extract_features(fit, self.frame, self.config)
        self.assertEqual(features["fit_status"], "ok")
        self.assertEqual(support, dict.fromkeys(ANCHORS, True))
        self.assertAlmostEqual(features["atm_level"], 0.20 + 0.15 * SHORT_MATURITY, places=12)
        self.assertAlmostEqual(features["downside_skew"], 0.50, places=12)
        self.assertAlmostEqual(features["curvature"], 4.0, places=10)
        self.assertAlmostEqual(features["term_structure"], 0.15, places=12)

    def test_one_unsupported_anchor_invalidates_complete_feature_row(self):
        fit = self.polynomial_fit(lambda x, t: 0.20 + 0.0 * x + 0.10 * t)
        frame = observation_bounds(
            [(20, -0.10, 0.10), (60, 0.0, 0.10), (120, -0.10, 0.10)]
        )
        features, support = extract_features(fit, frame, self.config)
        self.assertEqual(features["fit_status"], "unsupported_features")
        self.assertEqual(
            support,
            {"downside_30d": False, "atm_30d": True, "upside_30d": True, "atm_90d": True},
        )
        self.assertTrue(all(np.isnan(features[name]) for name in FEATURE_NAMES))

    def test_nonpositive_anchor_prediction_invalidates_feature_row(self):
        for constant in (0.0, -0.1):
            with self.subTest(constant=constant):
                fit = self.polynomial_fit(lambda x, t: constant + 0.0 * x + 0.0 * t)
                features, support = extract_features(fit, self.frame, self.config)
                self.assertEqual(features["fit_status"], "invalid_feature_predictions")
                self.assertTrue(all(support.values()))
                self.assertTrue(all(np.isnan(features[name]) for name in FEATURE_NAMES))


if __name__ == "__main__":
    unittest.main()
