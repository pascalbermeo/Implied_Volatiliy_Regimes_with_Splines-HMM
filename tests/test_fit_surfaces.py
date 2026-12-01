"""Numerical and leakage checks for the daily spline baseline."""

from dataclasses import replace
import unittest

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

from splines.fit_surfaces import (
    SplineConfig,
    SurfaceFit,
    design_matrix,
    fit_surface,
    holdout_mask,
    make_knots,
    predict_surface,
)


class SplineFitTests(unittest.TestCase):
    def setUp(self):
        self.config = SplineConfig()
        x_grid, t_grid = np.meshgrid(
            np.linspace(self.config.x_min, self.config.x_max, 25),
            np.linspace(self.config.t_min, self.config.t_max, 21),
        )
        self.x = x_grid.ravel()
        self.t = t_grid.ravel()

    def test_basis_partition_and_tensor_coefficient_order(self):
        knots_x, knots_t = make_knots(self.config)
        x = np.array([-0.3, -0.11, 0.0, 0.21, 0.3])
        t = np.array([7 / 365, 0.08, 0.31, 0.71, 1.0])
        design = design_matrix(x, t, self.config)
        self.assertEqual(design.shape, (5, 63))
        np.testing.assert_allclose(design.sum(axis=1), 1.0, atol=1e-14)
        self.assertTrue(np.all(design >= 0))
        coefficients = np.arange(63, dtype=float).reshape(9, 7) / 63
        basis_x = BSpline(knots_x, np.eye(9), 3)(x)
        basis_t = BSpline(knots_t, np.eye(7), 3)(t)
        expected = np.array([
            basis_x[row] @ coefficients @ basis_t[row]
            for row in range(x.size)
        ])
        reconstructed = SurfaceFit(coefficients, 1.0, 0.0, 0.0)
        np.testing.assert_allclose(
            predict_surface(reconstructed, x, t, self.config), expected, atol=1e-14
        )
        self.assertAlmostEqual(design[0, 0], 1.0, places=14)
        self.assertAlmostEqual(design[-1, -1], 1.0, places=14)

    def test_constant_fit_and_affine_recovery_with_small_penalties(self):
        constant = fit_surface(self.x, self.t, np.full(self.x.size, 0.2), self.config)
        self.assertLess(constant.train_rmse, 1e-8)
        self.assertTrue(np.isfinite(constant.condition_number))
        config = replace(self.config, penalty_x=1e-12, penalty_t=1e-12, ridge=1e-14)
        response = 0.3 + 0.2 * self.x + 0.1 * self.t + 0.1 * self.x * self.t
        fit = fit_surface(self.x, self.t, response, config)
        x_new = np.array([-0.27, -0.04, 0.015, 0.29])
        t_new = np.array([0.035, 0.13, 0.68, 0.96])
        expected = 0.3 + 0.2 * x_new + 0.1 * t_new + 0.1 * x_new * t_new
        np.testing.assert_allclose(predict_surface(fit, x_new, t_new, config), expected, atol=1e-8)

    def test_regularized_solution_satisfies_objective_stationarity(self):
        self.config = replace(self.config, penalty_x=7e-4, penalty_t=3e-5)
        response = 0.2 + 0.1 * self.x**2 + 0.03 * np.sin(8 * self.t)
        fit = fit_surface(self.x, self.t, response, self.config)
        coefficients = fit.coefficients
        design = design_matrix(self.x, self.t, self.config)
        residual = design @ coefficients.ravel() - response
        difference_x = np.diff(np.eye(9), n=2, axis=0)
        difference_t = np.diff(np.eye(7), n=2, axis=0)
        gradient = (
            (design.T @ residual / self.x.size).reshape(9, 7)
            + self.config.penalty_x * difference_x.T @ difference_x @ coefficients
            + self.config.penalty_t * coefficients @ difference_t.T @ difference_t
            + self.config.ridge * coefficients
        )
        np.testing.assert_allclose(gradient, 0, atol=1e-13)

    def test_invalid_inputs_are_rejected_and_boundary_tolerance_is_small(self):
        response = np.full(self.x.size, 0.2)
        for name, value in [
            ("degree", 0), ("degree", 2.5), ("n_basis_x", 3),
            ("penalty_x", 0), ("penalty_t", -1), ("ridge", np.nan),
            ("t_min", 0), ("x_max", -0.4),
        ]:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                replace(self.config, **{name: value})
        for x, t, y in [
            (self.x[:62], self.t[:62], response[:62]),
            (self.x, np.full(self.t.size, 0.1), response),
            (np.full(self.x.size, np.nan), self.t, response),
            (self.x, self.t, np.full(self.x.size, -0.1)),
            (self.x, self.t, response[:-1]),
            (self.x, self.t, np.full(self.x.size, np.inf)),
        ]:
            with self.subTest(x_shape=x.shape, y_shape=y.shape), self.assertRaises(ValueError):
                fit_surface(x, t, y, self.config)
        design_matrix([-0.3 - 5e-13, 0.3 + 5e-13], [0.1, 0.2], self.config)
        with self.assertRaises(ValueError):
            design_matrix([-0.3 - 2e-12], [0.1], self.config)
        with self.assertRaises(ValueError):
            predict_surface(SurfaceFit(np.ones((7, 9)), 1, 0, 0), [0], [0.1], self.config)


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        x, t = np.meshgrid(np.linspace(-0.29, 0.29, 43), [14 / 365, 30 / 365, 90 / 365])
        self.frame = pd.DataFrame({
            "date": pd.Timestamp("2020-03-16"),
            "log_moneyness": x.ravel(),
            "maturity_years": t.ravel(),
            "implied_volatility": 0.3,
        })
        self.frame = pd.concat([self.frame, self.frame.iloc[:8]], ignore_index=True)
        self.frame["row_id"] = np.arange(len(self.frame))

    def test_split_is_order_independent_and_coordinate_disjoint(self):
        mask = holdout_mask(self.frame)
        shuffled = self.frame.sample(frac=1, random_state=5)
        shuffled_mask = holdout_mask(shuffled)
        np.testing.assert_array_equal(mask[shuffled["row_id"].to_numpy()], shuffled_mask)
        np.testing.assert_array_equal(mask, holdout_mask(self.frame))
        self.assertTrue(mask.any())
        self.assertTrue((~mask).any())
        coordinate_columns = ["log_moneyness", "maturity_years"]
        train = set(map(tuple, self.frame.loc[~mask, coordinate_columns].to_numpy()))
        heldout = set(map(tuple, self.frame.loc[mask, coordinate_columns].to_numpy()))
        self.assertFalse(train & heldout)
        self.assertEqual(train | heldout, set(map(tuple, self.frame[coordinate_columns].to_numpy())))
        for maturity in self.frame["maturity_years"].unique():
            self.assertTrue(np.any((self.frame["maturity_years"].to_numpy() == maturity) & ~mask))
        changed_response = self.frame.assign(implied_volatility=np.arange(len(self.frame)))
        np.testing.assert_array_equal(mask, holdout_mask(changed_response))
        changed_date = self.frame.assign(date=pd.Timestamp("2020-03-17"))
        self.assertFalse(np.array_equal(mask, holdout_mask(changed_date)))
        signed_zero = pd.DataFrame({
            "date": pd.Timestamp("2020-03-16"),
            "log_moneyness": [-0.02, -0.0, 0.0, 0.01, 0.02],
            "maturity_years": 30 / 365,
        })
        for seed in range(5):
            np.testing.assert_array_equal(
                holdout_mask(signed_zero, seed=seed)[::-1],
                holdout_mask(signed_zero.iloc[::-1], seed=seed),
            )

    def test_each_maturity_moneyness_stratum_retains_training_coordinates(self):
        mask = holdout_mask(self.frame)
        frame = self.frame.assign(
            heldout=mask,
            x_bin=np.searchsorted([-0.1, -0.025, 0.025, 0.1], self.frame["log_moneyness"], side="right"),
        ).drop_duplicates(["log_moneyness", "maturity_years"])
        for _, stratum in frame.groupby(["maturity_years", "x_bin"]):
            expected = min(len(stratum) - 1, max(1, int(np.floor(0.2 * len(stratum)))))
            self.assertEqual(stratum["heldout"].sum(), expected)
            self.assertTrue((~stratum["heldout"]).any())
        singleton = self.frame.iloc[:1]
        np.testing.assert_array_equal(holdout_mask(singleton), [False])

    def test_bad_split_inputs_fail(self):
        for fraction in [0, 1, -0.1, np.nan]:
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                holdout_mask(self.frame, fraction=fraction)
        with self.assertRaises(ValueError):
            holdout_mask(self.frame, seed=1.5)
        with self.assertRaises(ValueError):
            holdout_mask(self.frame.iloc[:0])
        mixed = self.frame.copy()
        mixed.loc[0, "date"] = pd.Timestamp("2020-03-17")
        with self.assertRaises(ValueError):
            holdout_mask(mixed)


if __name__ == "__main__":
    unittest.main()
