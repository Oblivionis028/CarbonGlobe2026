"""Independently replay saved model predictions and audit training coverage."""
from pathlib import Path
import json,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/LastModel_annual_rollout_20261115'
sys.path.insert(0,str(ROOT/'work'))
import last_model_train_20261115 as lm
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def main():
    run=read(OUT/'training_complete.json');log=read(OUT/'training_log.json')
    assert run['complete'] and run['epochs_completed']==len(log)
    assert all(x['training_sites']==52814 and x['training_trajectories']==792210 for x in log)
    assert lm.sha(OUT/'best.pt')==run['model_sha256']
    stats,bounds,data=lm.load_data();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True
    net=lm.AnnualTransition(stats,bounds).cuda().eval()
    checkpoint=torch.load(OUT/'best.pt',map_location='cuda',weights_only=True)
    net.load_state_dict(checkpoint['model']);assert checkpoint['epoch']==run['best_epoch']
    difference={}
    for split in ('val','holdout'):
        x,y=data[split];replay=lm.predict_history(net,x,y,torch.device('cuda'))
        saved=np.load(OUT/f'{split}_prediction.npy');d=np.abs(replay-saved)
        assert np.allclose(replay,saved,rtol=3e-5,atol=3e-6)
        difference[split]={'rows':int(saved.shape[0]*15),'max_absolute_difference':float(d.max())}
    for sc in ('ssp126','ssp585'):
        x=np.load(OUT/f'{sc}_annual.npy',mmap_mode='r')
        y=lm.zip_memmap(lm.TEST/f'test_{sc}.npz','test_y0.npy')
        inputs=torch.from_numpy(np.array(x[:lm.BATCH])).cuda()
        init=torch.from_numpy(lm.restore_future(y[:lm.BATCH])).cuda()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):p=net.forecast(inputs,init)
        pred=np.maximum(p.cpu().numpy(),0.);saved=np.load(OUT/f'{sc}_prediction.npy',mmap_mode='r')[:lm.BATCH]
        d=np.abs(pred-saved);assert np.allclose(pred,saved,rtol=3e-5,atol=3e-6)
        difference[sc]={'rows_checked':lm.BATCH*15,'max_absolute_difference':float(d.max())}
    audit={'coverage_verified_every_epoch':True,'epochs_completed':len(log),'best_epoch':checkpoint['epoch'],
           'best_model_sha256':run['model_sha256'],'replayed_with_saved_weights':difference,
           'tolerance':{'absolute':3e-6,'relative':3e-5},'automatic_submission':False}
    (OUT/'replay_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(audit,indent=2),flush=True)
if __name__=='__main__':main()
