from pathlib import Path
import sys
import unittest
import numpy as np
import torch
torch.set_num_threads(2)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from carbonglobe.v1_deeped import SigmoidAttentionLSTM, DeepED, cumulative_loss, apply_height_rule, age_features
from carbonglobe.v1_workflow import rollout


class DeepEDTests(unittest.TestCase):
    def test_attention_uses_sigmoid_candidate_and_cell_output(self):
        layer = SigmoidAttentionLSTM(2, 3, branches=2)
        x = torch.randn(2, 4, 12, 2)
        with torch.no_grad():
            actual = layer(x)
            for branch in range(2):
                h, c = torch.zeros(4, 3), torch.zeros(4, 3)
                outputs = []
                for t in range(12):
                    i, f, g, o = (x[branch, :, t] @ layer.wx[branch] + h @ layer.wh[branch] + layer.bias[branch]).chunk(4, -1)
                    c = f.sigmoid() * c + i.sigmoid() * g.sigmoid()
                    h = o.sigmoid() * c.sigmoid()
                    outputs.append(h)
                torch.testing.assert_close(actual[branch], torch.stack(outputs, 1))

    def test_full_model_size_and_gradients(self):
        full = DeepED(256)
        self.assertEqual(sum(p.numel() for p in full.parameters()), 12098204)
        small = DeepED(8)
        pred = small(torch.randn(3, 12, 136), torch.randn(3, 7), torch.randn(3, 15))
        self.assertEqual(pred.shape, (3, 7))
        pred.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in small.parameters()))

    def test_overlapping_cumulative_loss(self):
        pred, true = torch.ones(80, 7), torch.zeros(80, 7)
        loss, mse, cum = cumulative_loss(pred, true, 2)
        self.assertEqual(mse.item(), 1.)
        self.assertEqual(cum.item(), 25.)
        self.assertEqual(loss.item(), 16.)

    def test_official_height_rule_is_only_height_and_nonmutating(self):
        current = torch.tensor([[-.5, 3.], [.9, 4.], [1., 5.]])
        future = torch.ones(3, 2) * 7
        result = apply_height_rule(future, current)
        torch.testing.assert_close(result[:, 0], torch.tensor([0., 0., 7.]))
        torch.testing.assert_close(result[:, 1], torch.ones(3) * 7)
        self.assertTrue((future == 7).all())

    def test_rollout_feeds_predictions_and_uses_all_40_years(self):
        class PlusOne(torch.nn.Module):
            def forward(self, climate, state, age):
                return state + 1.
        stats = dict(x_mean=np.zeros(136, np.float32), x_std=np.ones(136, np.float32),
                     y_mean=np.zeros(7, np.float32), y_std=np.ones(7, np.float32),
                     age_mean=np.zeros((15, 7), np.float32), age_slope=np.zeros((15, 7), np.float32))
        climate = np.zeros((2, 40, 12, 136), np.float32)
        initial = np.ones((2, 15, 7), np.float32) * 2
        result = rollout(PlusOne(), climate, initial, stats, {'device': 'cpu', 'deeped_amp': False}, False)
        np.testing.assert_array_equal(result[:, :, 0], 3.)
        np.testing.assert_array_equal(result[:, :, -1], 42.)

if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
