from pathlib import Path
import copy
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from carbonglobe.core import AGES, SCALE
from carbonglobe.v2 import TemporalGRU
from carbonglobe.v2_closeout import AnchorGRU, window_block


class CloseoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_anchored_arm_matches_existing_S3_with_trained_nonzero_head(self):
        torch.manual_seed(9)
        old, new = TemporalGRU(8, 16), AnchorGRU(8, 16)
        torch.nn.init.normal_(old.head[-1].weight, std=.1)
        new.load_state_dict(old.state_dict())
        args = (torch.randn(3, 40, 12, 136), torch.randn(3, 7), torch.randn(3, 2), torch.tensor([1., 70., 500.]))
        torch.testing.assert_close(new(*args, "anchored"), old(*args, "direct"), rtol=0, atol=0)

    def test_only_additive_base_changes_and_unanchored_keeps_initial_network_features(self):
        torch.manual_seed(11)
        model = AnchorGRU(8, 16)
        torch.nn.init.normal_(model.head[-1].weight, std=.2)
        x, z, base, age = torch.randn(3, 20, 12, 136), torch.randn(3, 7), torch.randn(3, 2), torch.ones(3)
        anchored = model(x, z, base, age, "anchored")
        absolute = model(x, z, base, age, "unanchored")
        torch.testing.assert_close(anchored - absolute, base[:, None].expand(-1, 20, -1), rtol=1e-6, atol=2e-7)
        torch.testing.assert_close(absolute, model(x, z, base + 100, age, "unanchored"), rtol=0, atol=0)
        self.assertGreater(float((absolute - model(x, z + 2, base, age, "unanchored")).abs().max().detach()), 1e-5)
        absolute.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_late_window_uses_true_boundary_once_and_advances_age(self):
        x = np.zeros((7, 40, 12, 136), dtype="float32")
        x[:, 20:] = 99
        y = np.arange(3 * 15 * 41 * 7, dtype="float32").reshape(3, 15, 41, 7)
        data = {"x": x, "y": y, "ids": np.array([5, 1, 6])}
        stats = {"x_mean": np.zeros(136), "x_std": np.ones(136), "y_mean": np.zeros(7), "y_std": np.ones(7)}
        early = window_block(data, [2, 0], stats, 0, 20)
        late = window_block(data, [2, 0], stats, 20, 20)
        np.testing.assert_array_equal(early["climate"], 0)
        np.testing.assert_array_equal(late["climate"], 99)
        np.testing.assert_array_equal(late["initial"], y[[2, 0], :, 20].reshape(-1, 7))
        np.testing.assert_allclose(late["truth"], y[[2, 0], :, 21:, :2].reshape(-1, 20, 2) / SCALE, rtol=1e-7)
        np.testing.assert_array_equal(late["age"], np.tile(AGES + 20, 2))
        changed = copy.deepcopy(data)
        changed["y"][:, :, 21:] += 12345
        altered = window_block(changed, [2, 0], stats, 20, 20)
        np.testing.assert_array_equal(late["initial"], altered["initial"])
        self.assertFalse(np.array_equal(late["truth"], altered["truth"]))

    def test_early_inputs_and_labels_do_not_depend_on_late_period(self):
        rng = np.random.default_rng(3)
        data = {"x": rng.normal(size=(2, 40, 12, 136)).astype("float32"),
                "y": rng.normal(size=(2, 15, 41, 7)).astype("float32"), "ids": np.array([0, 1])}
        stats = {"x_mean": np.zeros(136), "x_std": np.ones(136), "y_mean": np.zeros(7), "y_std": np.ones(7)}
        before = window_block(data, [0, 1], stats, 0, 20)
        data["x"][:, 20:] = -1e9
        data["y"][:, :, 21:] = 1e9
        after = window_block(data, [0, 1], stats, 0, 20)
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])


if __name__ == "__main__":
    unittest.main()
