from pathlib import Path
import copy
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from carbonglobe.transformer import ProfileTransformer


class TransformerSemantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(41)
        self.model = ProfileTransformer().eval()
        # A zero-initialized output would make input isolation tests vacuous.
        torch.nn.init.normal_(self.model.head[-1].weight, std=.03)
        self.x = torch.randn(3, 40, 12, 136)
        self.z = torch.randn(3, 37)
        self.base = torch.randn(3, 2)
        self.age = torch.tensor([1., 100., 500.])

    def test_future_climate_cannot_change_earlier_predictions(self):
        changed = self.x.clone()
        changed[:, 20:] += 13.
        with torch.no_grad():
            a = self.model(self.x, self.z, self.base, self.age)
            b = self.model(changed, self.z, self.base, self.age)
            prefix = self.model(self.x[:, :20], self.z, self.base, self.age)
        torch.testing.assert_close(a[:, :20], b[:, :20], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(a[:, :20], prefix, atol=2e-6, rtol=2e-6)
        self.assertGreater(float((a[:, 20:] - b[:, 20:]).abs().max()), 1e-3)

    def test_batch_rows_do_not_exchange_site_information(self):
        with torch.no_grad():
            full = self.model(self.x, self.z, self.base, self.age)
            single = self.model(self.x[:1], self.z[:1], self.base[:1], self.age[:1])
            x = self.x.clone(); z = self.z.clone()
            x[1:] += 17.; z[1:] -= 9.
            changed = self.model(x, z, self.base, self.age)
        torch.testing.assert_close(full[:1], single, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(full[:1], changed[:1], atol=2e-6, rtol=2e-6)

    def test_month_order_and_sibling_context_are_used(self):
        with torch.no_grad():
            reference = self.model(self.x, self.z, self.base, self.age)
            reordered = self.model(self.x.flip(2), self.z, self.base, self.age)
            z = self.z.clone(); z[:, 7:] += 2.
            context = self.model(self.x, z, self.base, self.age)
        self.assertGreater(float((reference - reordered).abs().max()), 1e-5)
        self.assertGreater(float((reference - context).abs().max()), 1e-3)

    def test_anchor_shapes_and_nonzero_attention_gradients(self):
        model = ProfileTransformer()
        p = model(self.x[:2], self.z[:2], self.base[:2], self.age[:2])
        self.assertEqual(p.shape, (2, 40, 2))
        torch.testing.assert_close(p, self.base[:2, None].expand(-1, 40, -1), atol=0, rtol=0)
        torch.nn.init.normal_(model.head[-1].weight, std=.03)
        p = model(self.x[:2], self.z[:2], self.base[:2], self.age[:2])
        (p - 1.).square().mean().backward()
        for name in ['monthly_blocks.0.qkv.weight', 'annual_blocks.0.qkv.weight', 'annual_blocks.1.qkv.weight']:
            grad = dict(model.named_parameters())[name].grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().max()), 0.)

    def test_bad_horizon_or_context_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(self.x[:, :0], self.z, self.base, self.age)
        with self.assertRaises(ValueError):
            self.model(self.x, self.z[:, :7], self.base, self.age)


if __name__ == '__main__':
    unittest.main()
