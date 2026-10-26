from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from carbonglobe.submission_batch import candidate_values, sample_ids


class CandidateBatchTests(unittest.TestCase):
    def test_mixes_floor_each_base_model_before_averaging(self):
        raw = {'v1': np.array([[2., -4.]]), 'direct': np.array([[-2., 4.]]), 'recursive': np.array([[6., -3.]])}
        before = {k: v.copy() for k, v in raw.items()}
        values = candidate_values(raw)
        np.testing.assert_array_equal(values['S1'], [[2., 0.]])
        np.testing.assert_array_equal(values['S2'], [[6., 0.]])
        np.testing.assert_array_equal(values['S3'], [[0., 4.]])
        np.testing.assert_array_equal(values['S4'], [[3., 2.]])
        np.testing.assert_array_equal(values['S5'], [[2.5, 1.]])
        for k in raw:
            np.testing.assert_array_equal(raw[k], before[k])

    def test_already_scaled_predictions_are_not_rescaled(self):
        raw = {key: np.array([[1., 2.], [3., 4.]]) for key in ['v1', 'direct', 'recursive']}
        for values in candidate_values(raw).values():
            np.testing.assert_array_equal(values, raw['v1'])

    def test_rejects_misalignment_and_nonfinite_forecasts(self):
        raw = {key: np.ones((3, 2)) for key in ['v1', 'direct', 'recursive']}
        raw['direct'] = np.ones((2, 2))
        with self.assertRaises(ValueError):
            candidate_values(raw)
        raw['direct'] = np.full((3, 2), np.nan)
        with self.assertRaises(ValueError):
            candidate_values(raw)

    def test_ids_keep_scenario_site_and_age_order(self):
        values = list(sample_ids(2))
        self.assertEqual(len(values), 60)
        self.assertEqual(values[:2], ['ssp126_0_1', 'ssp126_0_10'])
        self.assertEqual(values[29], 'ssp126_1_500')
        self.assertEqual(values[30], 'ssp585_0_1')
        self.assertEqual(values[-1], 'ssp585_1_500')


if __name__ == '__main__':
    unittest.main()
