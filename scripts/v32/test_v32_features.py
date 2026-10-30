"""Focused checks of the new scientific inputs and row mapping; no model training."""
import unittest
from pathlib import Path
import sys
import numpy as np
from v32_features import AGES, InitialSequence, make_features


class FeatureChecks(unittest.TestCase):
    def setUp(self):
        self.initial = np.empty((3, 15, 7), dtype='float32')
        for site in range(3):
            for channel in range(7):
                self.initial[site, :, channel] = 10*site+channel+2*np.log(AGES)
        self.base = np.arange(45*416, dtype='float32').reshape(45, 416)/1000
        self.base[:, 408:415] = self.initial.reshape(-1, 7)
        self.base[:, 415] = np.tile(np.log1p(AGES), 3)

    def test_profile_order_and_rows(self):
        rows = np.array([44, 0, 21, 16, 12])
        f1 = make_features(self.base, self.initial, rows, 'F1')
        np.testing.assert_array_equal(f1[:, :416], self.base[rows])
        for i, row in enumerate(rows):
            np.testing.assert_array_equal(f1[i, 416:521], self.initial[row//15].reshape(105))
        f0 = make_features(self.base, self.initial, rows, 'F0')
        np.testing.assert_array_equal(f0[:, 416:431], self.initial[rows//15, :, 0])
        np.testing.assert_array_equal(f0[:, 431:446], self.initial[rows//15, :, 1])

    def test_log_age_reference_has_expected_value(self):
        rows = np.array([0, 5, 17, 21, 44])
        out = make_features(self.base, self.initial, rows, 'F2')
        own = self.initial[rows//15, rows % 15]
        for j, years in enumerate([20, 40]):
            expected = 10*(rows//15)[:, None]+np.arange(7)[None]+2*np.log(np.minimum(AGES[rows % 15]+years, 500))[:, None]
            reference = out[:, 521+7*j:528+7*j]
            np.testing.assert_allclose(reference, expected, rtol=2e-7, atol=3e-6)
            np.testing.assert_allclose(out[:, 535+7*j:542+7*j], reference-own, rtol=0, atol=0)

    def test_boundary_and_signed_values(self):
        self.initial[0, 14, 4:6] = [-3., -5.]
        out = make_features(self.base, self.initial, 14, 'F2')
        np.testing.assert_array_equal(out[521:528], self.initial[0, 14])
        np.testing.assert_array_equal(out[528:535], self.initial[0, 14])
        np.testing.assert_array_equal(out[535:549], np.zeros(14))
        self.assertEqual(out[416+14*7+4], -3.)
        self.assertEqual(out[416+14*7+5], -5.)

    def test_per_age_sequence_is_same_input_as_pooled(self):
        for age in [0, 5, 14]:
            sequence = InitialSequence(self.base, self.initial, 'F3', age)
            np.testing.assert_array_equal(sequence[:], make_features(self.base, self.initial, np.arange(3)*15+age, 'F2'))
            np.testing.assert_array_equal(sequence[1], sequence[np.array([1])][0])
            np.testing.assert_array_equal(sequence[np.array([2, 0])], sequence[:][[2, 0]])

if __name__ == '__main__':
    unittest.main(verbosity=2)
