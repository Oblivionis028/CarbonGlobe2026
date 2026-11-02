"""One disposable512-site full40-step GPU update; original weights unchanged."""
from pathlib import Path
import importlib.util
import json
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
FILE=ROOT/'independent_recovery_plan/jst40_closed_loop_finetune.py'
spec=importlib.util.spec_from_file_location('jst40',FILE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert m.sha(FILE)=='addf5fdc2bd80b2aa8eb8fea4a2c46ddff1e83ab159176dd42ae6adeca0d181c'
parent,checkpoint,old,weight_sha=m.parent_module();stats,ids,ys,raw=parent.sources()
resources=parent.resources();torch.set_num_threads(2);torch.manual_seed(m.SEED)
model=parent.Transition(stats).cuda();model.load_state_dict(checkpoint['state_dict'],strict=True)
optimizer=torch.optim.AdamW(model.parameters(),lr=m.LEARNING_RATE,weight_decay=m.WEIGHT_DECAY)
physical=torch.tensor(np.array(ys['train'][:512],dtype='float32').transpose(0,2,1,3),device='cuda')
forcing=torch.tensor(np.array(raw[ids['train'][:512]],dtype='float32'),device='cuda')
target=model.encode_y(physical);climate=(forcing-model.x_mean)/(model.x_std+1e-10)
torch.cuda.synchronize();started=time.monotonic()
before=model.net[-1].weight.detach().clone()
loss,terms,_=m.closed_loop_loss(model,target,climate,amp=True)
loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
optimizer.step();torch.cuda.synchronize()
assert not torch.equal(before,model.net[-1].weight)
assert m.sha(m.PARENT/'best.pt')==weight_sha
record={'checked_at':m.now(),'source_sha256':m.sha(FILE),'parent_weight_sha256':weight_sha,
        'disposable_engineering_only':True,'batch_sites':512,'ages':15,'free_rollout_steps':40,
        'actual_loss':float(loss.detach().cpu()),'all_gradients_finite_and_update_succeeded':True,
        'original_weight_file_unchanged':True,'resources':resources,
        'GPU_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,
        'forward_backward_update_seconds':time.monotonic()-started,'not_an_accuracy_estimate':True}
m.write(ROOT/'JST40_GPU_engineering.json',record)
print(json.dumps(record,ensure_ascii=True))
