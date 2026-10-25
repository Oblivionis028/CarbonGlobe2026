import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from carbonglobe.models import Predictor, make_mlp


class EnvironmentOnlyTests(unittest.TestCase):
    def test_initial_states_and_residual_base_cannot_change_prediction(self):
        predictor = object.__new__(Predictor)
        predictor.kind = "mlp"
        predictor.clip = None
        predictor.uses_initial_state = False
        predictor.mean = np.zeros(416, np.float32)
        predictor.std = np.ones(416, np.float32)
        predictor.device = torch.device("cpu")
        predictor.model = make_mlp([8], nonnegative_output=True).eval()
        x = np.zeros((4, 416), np.float32)
        original = x.copy()
        reference = predictor.predict(x, np.zeros((4, 2), np.float32))
        changed = x.copy()
        changed[:, 408:415] = 10000
        altered = predictor.predict(changed, np.full((4, 2), -10000, np.float32))
        np.testing.assert_array_equal(reference, altered)
        np.testing.assert_array_equal(x, original)
        self.assertTrue((altered >= 0).all())

    def test_direct_head_is_nonnegative_for_extreme_inputs(self):
        model = make_mlp([8], nonnegative_output=True)
        with torch.inference_mode():
            y = model(torch.randn(20, 416) * 1000)
        self.assertTrue(torch.isfinite(y).all().item())
        self.assertTrue((y >= 0).all().item())


if __name__ == "__main__":
    unittest.main()
