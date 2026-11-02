"""Disposable real-data CUDA checks, not a scientific training run."""
from pathlib import Path
import importlib.util
import json
import torch
import numpy as np

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('jst',ROOT/'joint_state_transition.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
stats,ids,ys,raw=m.sources()
resources=m.resources()
torch.set_num_threads(2);torch.manual_seed(m.SEED)
net=m.Transition(stats).cuda()
physical=torch.tensor(np.array(ys['train'][:2]),device='cuda').transpose(1,2)
cl=torch.tensor(np.array(raw[ids['train'][:2]]),device='cuda')
cl_before=cl.clone();cl=(cl-net.x_mean)/(net.x_std+1e-10)
y=net.encode_y(physical)
receipts=[]
for horizon,origin in ((1,0),(5,0),(5,35)):
    net=m.Transition(stats).cuda();opt=torch.optim.AdamW(net.parameters(),lr=3e-4)
    before=net.net[-1].weight.detach().clone();state=y[:,origin];loss=torch.zeros((),device='cuda')
    for k in range(horizon):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            state=net(state,cl[:,origin+k],torch.full((2,),float(origin+k),device='cuda'))
        error=state-y[:,origin+k+1]
        loss=loss+.1*error.square().mean()/horizon+.9*(error[...,:2]*net.y_std[:2]/net.scale).square().mean()/horizon
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    assert not torch.equal(before,net.net[-1].weight)
    receipts.append({'horizon':horizon,'origin':origin,'loss':float(loss.detach().cpu()),
                     'all_gradients_finite':True,'parameters_updated':True})
np.testing.assert_array_equal(cl_before.cpu().numpy(),raw[ids['train'][:2]])
result={'created_at':m.now(),'disposable_engineering_only':True,'worker_sha256':m.sha(ROOT/'joint_state_transition.py'),
        'GPU_checks':receipts,'physical_input_unchanged':True,'resources':resources,
        'max_allocated_GPU_MiB':torch.cuda.max_memory_allocated()/2**20,
        'does_not_estimate_model_accuracy':True}
m.write(ROOT/'JST1_GPU_engineering.json',result)
print(json.dumps(result,ensure_ascii=True))
