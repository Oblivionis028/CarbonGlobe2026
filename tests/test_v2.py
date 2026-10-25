from pathlib import Path
import copy
import sys
import unittest
import numpy as np
import torch
torch.set_num_threads(2)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from carbonglobe.v2 import TemporalGRU,matched_loss,normalize_initial

class V2Tests(unittest.TestCase):
    def test_matched_initial_models_reproduce_persistence(self):
        torch.manual_seed(66)
        a=TemporalGRU(8,16);b=copy.deepcopy(a)
        climate=torch.randn(3,40,12,136);state=torch.randn(3,7)
        initial=torch.randn(3,2);ages=torch.tensor([1.,70.,500.])
        pa=a(climate,state,initial,ages,'direct');pb=b(climate,state,initial,ages,'recursive')
        expected=initial[:,None,:].expand(-1,40,-1)
        torch.testing.assert_close(pa,expected);torch.testing.assert_close(pb,expected)
    def test_recursive_feedback_and_direct_prediction_are_distinct(self):
        model=TemporalGRU(8,16)
        with torch.no_grad():model.head[-1].bias.fill_(.1)
        x=torch.zeros(2,40,12,136);state=torch.zeros(2,7);base=torch.ones(2,2);age=torch.ones(2)
        direct=model(x,state,base,age,'direct');recursive=model(x,state,base,age,'recursive')
        torch.testing.assert_close(direct[:,-1],torch.ones(2,2)*1.1)
        torch.testing.assert_close(recursive[:,-1],torch.ones(2,2)*5,rtol=1e-5,atol=1e-5)
    def test_no_future_state_argument_and_monthly_order_matters(self):
        model=TemporalGRU(8,16)
        torch.nn.init.normal_(model.head[-1].weight,std=.1)
        x=torch.randn(2,40,12,136);state=torch.zeros(2,7);base=torch.ones(2,2);age=torch.ones(2)
        a=model(x,state,base,age,'direct');b=model(x.flip(2),state,base,age,'direct')
        self.assertGreater(float((a-b).abs().max().detach()),1e-5)
        loss=matched_loss(a,torch.zeros_like(a));loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
    def test_loss_uses_endpoint_and_annual_targets_in_same_scale(self):
        pred=torch.zeros(1,40,2);truth=torch.zeros_like(pred);pred[:,-1]=2
        self.assertAlmostEqual(matched_loss(pred,truth).item(),2.05,places=5)
        raw=np.array([[1.,2.,3.,4.,5.,6.,7.]],dtype='float32')
        z,base=normalize_initial(raw,{'y_mean':np.zeros(7),'y_std':np.ones(7)})
        np.testing.assert_allclose(z,raw)
        np.testing.assert_allclose(base,raw[:,:2]/[10.90645,3.39567])
