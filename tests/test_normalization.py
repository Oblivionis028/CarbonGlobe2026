import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from carbonglobe.models import normalizer, transform


class NormalizationTests(unittest.TestCase):
    def test_driver_units_are_consistent_across_summary_blocks(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(20, 416)).astype(np.float32)
        original = x.copy()
        scales = np.linspace(1, 100, 136, dtype=np.float32)
        mean, std = normalizer(x, scales)
        before = transform(x[:1], mean, std)
        after = x[:1].copy()
        for j in [14, 150, 286]:
            after[0, j] += scales[14]
        delta = transform(after, mean, std) - before
        np.testing.assert_allclose(delta[0, [14, 150, 286]], 1, rtol=1e-5)
        np.testing.assert_array_equal(x, original)
        np.testing.assert_allclose(std[408:], x[:, 408:].std(0), rtol=1e-5)

    def test_invalid_driver_scales_rejected(self):
        x = np.ones((2, 416), np.float32)
        for scales in [np.ones(135), np.zeros(136), np.full(136, np.nan)]:
            with self.assertRaises(ValueError):
                normalizer(x, scales)


if __name__ == "__main__":
    unittest.main()
