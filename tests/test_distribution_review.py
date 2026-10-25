import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from carbonglobe.submission import review_forecast_distribution


class DistributionReviewTests(unittest.TestCase):
    def test_positive_finite_predictions_can_still_collapse(self):
        reference = np.ones((100, 2))
        stats, reasons = review_forecast_distribution(np.full((200, 2), 1e-7), reference)
        self.assertEqual(len(reasons), 2)
        self.assertEqual(stats["forecast_nonnegative_near_zero_fraction"], [1, 1])

    def test_same_distribution_does_not_trigger_review(self):
        reference = np.arange(1, 201, dtype=float).reshape(100, 2) / 100
        _, reasons = review_forecast_distribution(reference.copy(), reference)
        self.assertEqual(reasons, [])


if __name__ == "__main__":
    unittest.main()
