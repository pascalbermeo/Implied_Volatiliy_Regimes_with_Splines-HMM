"""Numerical, selection-isolation, freeze-policy, and end-to-end checks."""

from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

from splines.fit_surfaces import SplineConfig, SurfaceFit, design_matrix, make_knots, predict_surface
from splines.model_selection import (
    BASELINE_ID, candidate_grid, comparison_plan, feature_sensitivity,
    next_candidate, rank_candidates, validate_plan,
)
from splines.run_comparison import fit_score, frozen_specification, read_month, run_comparison


class CandidateBasisTests(unittest.TestCase):
    def test_nonuniform_basis_has_correct_partition_and_reconstruction(self):
        config = candidate_grid()["short9_x1e-04_t1e-04"]
        x = np.array([-0.3, -0.1, 0., 0.1, 0.3])
        t = np.array([7, 14, 30, 90, 365]) / 365
        knots_x, knots_t = make_knots(config)
        np.testing.assert_allclose(knots_t[4:-4] * 365, [14, 30, 60, 90, 180])
        matrix = design_matrix(x, t, config)
        np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-14)
        coefficients = np.arange(81).reshape(9, 9) / 81
        expected = np.einsum('ij,jk,ik->i', BSpline(knots_x, np.eye(9), 3)(x), coefficients, BSpline(knots_t, np.eye(9), 3)(t))
        actual = predict_surface(SurfaceFit(coefficients, 1, 0, 0), x, t, config)
        np.testing.assert_allclose(actual, expected, atol=1e-14)
        restored = SplineConfig(**json.loads(json.dumps(config.__dict__)))
        self.assertEqual(restored, config)

    def test_invalid_nonuniform_knots_rejected(self):
        for knots in ([0.1, 0.2], [0.1, 0.1, 0.2], [7/365, .2, .3], [.1, .2, 1], [.1, np.nan, .3]):
            with self.subTest(knots=knots), self.assertRaises(ValueError):
                replace(SplineConfig(), interior_knots_t=knots)


class SelectionPolicyTests(unittest.TestCase):
    def test_grid_and_phase_boundaries(self):
        plan = comparison_plan()
        self.assertEqual(len(plan['candidates']), 27)
        validate_plan(plan)
        plan['validation_months'] = ['2025-01']
        with self.assertRaises(ValueError):
            validate_plan(plan)
        with self.assertRaises(ValueError):
            read_month('2025-01', 'validation', Path('/not/a/data/folder'), {})
        with self.assertRaises(ValueError):
            rank_candidates(pd.DataFrame({'phase': ['validation']}), comparison_plan())

    def test_predeclared_tie_prefers_smaller_basis(self):
        rank = pd.DataFrame([
            {'candidate_id': 'small', 'eligible': True, 'mean_daily_rmse': .01005, 'n_coefficients': 63},
            {'candidate_id': 'large', 'eligible': True, 'mean_daily_rmse': .01000, 'n_coefficients': 81},
            {'candidate_id': 'invalid', 'eligible': False, 'mean_daily_rmse': .00001, 'n_coefficients': 63},
        ])
        self.assertEqual(next_candidate(rank, [], comparison_plan()), 'small')
        self.assertEqual(next_candidate(rank, ['small'], comparison_plan()), 'large')

    def test_feature_sensitivity_joins_dates_not_row_order(self):
        dates = pd.to_datetime(['2020-03-02', '2020-03-03'])
        names = ['atm_level', 'downside_skew', 'curvature', 'term_structure']
        full = pd.DataFrame({'date': dates, 'fit_status': 'ok', **{name: [1., 2.] for name in names}})
        training = full.copy()
        for name in names:
            training[name] += [0.1, -0.2]
        result = feature_sensitivity(training.iloc[::-1], full, dict.fromkeys(names, 2.))
        np.testing.assert_allclose(result.scaled_rms, np.sqrt(.025) / 2)
        np.testing.assert_allclose(result.scaled_p95, .195 / 2)

    def test_validation_can_only_trigger_prespecified_baseline_fallback(self):
        plan = comparison_plan()
        configs = candidate_grid()
        selected = 'short9_x1e-06_t1e-06'
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'plan.json').write_text('{}')
            (out / 'development_selection.json').write_text('{}')
            frozen = frozen_specification(plan, configs, selected,
                {'selected_pass': True, 'baseline_pass': True},
                {'selected_pass': False, 'baseline_pass': True}, out)
            self.assertEqual(frozen['candidate_id'], BASELINE_ID)
            self.assertEqual(frozen['development_selected_id'], selected)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with self.assertRaises(ValueError):
                frozen_specification(plan, configs, selected,
                    {'selected_pass': False, 'baseline_pass': False},
                    {'selected_pass': False, 'baseline_pass': False}, out)
            self.assertFalse((out / 'frozen_spec.json').exists())


class ComparisonIntegrationTests(unittest.TestCase):
    @staticmethod
    def day(date, level=0):
        x, t = np.meshgrid(np.linspace(-0.3, 0.3, 45), np.array([7, 14, 30, 60, 90, 180, 270, 365]) / 365)
        x, t = x.ravel(), t.ravel()
        return pd.DataFrame({
            'secid': 108105, 'date': pd.Timestamp(date), 'optionid': np.arange(len(x)),
            'split': 'validation' if date.startswith('2024') else 'development',
            'fit_eligible': True, 'log_moneyness': x, 'maturity_years': t,
            'implied_volatility': .2 + .03 * level - (.2 + .05 * level) * x + (1 + .3 * level) * x*x + (.05 + .04 * level) * t,
        })

    def test_changing_heldout_responses_cannot_change_fit_or_features(self):
        frame = self.day('2020-03-02')
        train, test = frame.iloc[::2], frame.iloc[1::2]
        config = candidate_grid()['short9_x1e-06_t1e-06']
        before = fit_score(train, test, config, pd.Timestamp('2020-03-02'), 'test', 'tuning')
        after = fit_score(train, test.assign(implied_volatility=test.implied_volatility + .1), config, pd.Timestamp('2020-03-02'), 'test', 'tuning')
        self.assertEqual(before[0]['fit_status'], 'ok')
        np.testing.assert_array_equal(before[2], after[2])
        np.testing.assert_array_equal(before[3], after[3])
        self.assertNotEqual(before[0]['rmse'], after[0]['rmse'])
        for name in ('atm_level', 'downside_skew', 'curvature', 'term_structure'):
            self.assertEqual(before[1][name], after[1][name])

    def test_small_end_to_end_run_preserves_selection_and_freezes(self):
        plan = comparison_plan()
        plan['tuning_months'] = ['2015-09']
        plan['confirmation_months'] = ['2023-01']
        plan['validation_months'] = ['2024-01']
        plan['candidates'] = {BASELINE_ID: plan['candidates'][BASELINE_ID]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / 'inputs'
            (inputs / 'options').mkdir(parents=True)
            (inputs / 'quality').mkdir()
            summary = []
            for month in ('2015-09', '2023-01', '2024-01'):
                days = []
                for level in range(3):
                    day = self.day(f'{month}-{level + 1:02d}', level)
                    days.append(day)
                    summary.append({'date': day.date.iloc[0], 'month': month, 'split': day.split.iloc[0], 'fit_eligible_rows': len(day)})
                pd.concat(days, ignore_index=True).to_parquet(inputs / 'options' / f'{month}.parquet', index=False)
            pd.DataFrame(summary).to_csv(inputs / 'quality/daily_summary.csv', index=False)
            with redirect_stdout(io.StringIO()):
                frozen = run_comparison(root / 'output', inputs, plan)
            self.assertEqual(frozen['candidate_id'], BASELINE_ID)
            self.assertEqual(frozen['status'], 'frozen_after_validation')
            manifest = json.loads((root / 'output/run.json').read_text())
            self.assertEqual(manifest['status'], 'complete')
            self.assertFalse(any('2025' in key for key in manifest['input_hashes']))
            self.assertEqual(len(pd.read_parquet(root / 'output/validation/daily_scores.parquet')), 6)
            with self.assertRaises(FileExistsError):
                run_comparison(root / 'output', inputs, plan)


if __name__ == '__main__':
    unittest.main()
