from pathlib import Path
import copy
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from carbonglobe.small_experiments import select_holdout, paired_model, paired_loss, state_hash

class SmallExperimentTests(unittest.TestCase):
    def test_holdout_is_fixed_and_disjoint(self):
        a = select_holdout([0, 1], [2], np.arange(3, 23), 10, 77)
        b = select_holdout([0, 1], [2], np.arange(3, 23), 10, 77)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(np.unique(a)), 10)
        self.assertTrue(np.all(a >= 3))
        with self.assertRaises(ValueError):
            select_holdout([0, 1], [2], [1, 4, 5], 2, 77)

    def test_auxiliary_labels_cannot_affect_two_target_loss_or_gradients(self):
        p = torch.randn(5, 7, requires_grad=True)
        y = torch.randn(5, 7)
        scales = torch.tensor([2., 3.])
        first = paired_loss(p, y, scales, 0.)[0]
        grad1 = torch.autograd.grad(first, p, retain_graph=True)[0]
        y2 = y.clone()
        y2[:, 2:] += 100.
        second = paired_loss(p, y2, scales, 0.)[0]
        grad2 = torch.autograd.grad(second, p, retain_graph=True)[0]
        torch.testing.assert_close(first, second)
        torch.testing.assert_close(grad1, grad2)
        torch.testing.assert_close(grad1[:, 2:], torch.zeros(5, 5))
        third = paired_loss(p, y2, scales, .2)[0]
        self.assertGreater(third.item(), second.item())
        self.assertGreater(torch.autograd.grad(third, p)[0][:, 2:].abs().sum().item(), 0.)

    def test_controlled_networks_start_identically(self):
        torch.manual_seed(42)
        a = paired_model([16, 8])
        b = copy.deepcopy(a)
        self.assertEqual(state_hash(a), state_hash(b))
        x = torch.randn(3, 416)
        torch.testing.assert_close(a(x), b(x))
