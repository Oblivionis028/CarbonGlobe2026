"""Independently reload the saved model and check historical/future predictions."""
from pathlib import Path
import json

import lightgbm as lgb
import numpy as np

import train_ecophysnet_safe_agb_20261114 as b
from carbonglobe.profile_data import age_profile,restore_future
from carbonglobe.data import climate_summary,zip_memmap

OUT=b.ROOT/'outputs/EcoPhysNet安全特征AGB续训3000_20261114'
AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500])


def main():
    result=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    assert result['complete'] and b.sha(OUT/'model.txt')==result['model_sha256']
    assert b.sha(OUT/'future_AGB_scaled.npy')==result['future_prediction_sha256']
    assert b.sha(b.ROOT/'work/extend_ecophysnet_safe_agb_20261114.py')==protocol['source_sha256']
    model=lgb.Booster(model_str=(OUT/'model.txt').read_text(encoding='utf-8'))
    assert model.num_trees()==result['total_trees'] and model.num_feature()==449
    evidence={'model_trees':model.num_trees(),'model_features':model.num_feature(),
              'historical':{},'future':{},'future_labels_used':False}
    for split,n in (('val',338),('holdout',1000)):
        x=b.mmap(b.CACHE/f'{split}_features.npy')
        prof=b.mmap(b.PROFILE/f'{split}_profile.npy')
        ext=b.mmap(b.EXTRA/f'{split}_features.npy')
        y=b.mmap(b.CACHE/f'{split}_target.npy')[:,1]
        pred=b.mmap(OUT/f'{split}_AGB_scaled.npy')
        assert len(pred)==n*15
        sq=0.;maxerr=0.
        for lo in range(0,len(pred),4096):
            hi=min(lo+4096,len(pred));rows=b.Rows(x,prof,ext)[lo:hi]
            new=np.maximum(model.predict(rows,num_threads=2)+np.asarray(x[lo:hi,409])/b.SCALE[1],0)
            maxerr=max(maxerr,float(np.max(np.abs(new-pred[lo:hi]))))
            sq+=float(np.sum((new-y[lo:hi])**2))
        assert maxerr<2e-6
        np.testing.assert_allclose(sq/len(pred),result['history'][split]['new_AGB_MSE'],rtol=2e-6,atol=1e-9)
        evidence['historical'][split]={'rows':len(pred),'replay_max_abs_error':maxerr,'AGB_MSE':sq/len(pred)}
    cfg=json.loads((b.PROJECT/'configs/profile_full.json').read_text(encoding='utf-8'))
    stored=b.mmap(OUT/'future_AGB_scaled.npy')
    assert stored.shape==(185130,) and np.isfinite(stored).all() and (stored>=0).all()
    for si,scenario in enumerate(('ssp126','ssp585')):
        path=Path(cfg['test_dir'])/f'test_{scenario}.npz'
        x=zip_memmap(path,'test_x.npy');y=zip_memmap(path,'test_y0.npy')
        errors=[]
        for first in (0,6169):
            initial=restore_future(y[first:first+2])
            weather=climate_summary(x[first:first+2])
            f=np.empty((2,15,416),dtype=np.float32)
            f[:,:,:408]=weather[:,None];f[:,:,408:415]=initial;f[:,:,415]=np.log1p(AGES)[None]
            profile=age_profile(initial)
            # Rebuild rather than reading the saved three-feature cache.
            extra=b.feature_block(initial[:,:,:2])
            rows=b.Rows(f.reshape(-1,416),profile,extra)[:]
            p=np.maximum(model.predict(rows,num_threads=2)+initial[:,:,1].reshape(-1)/b.SCALE[1],0)
            offset=si*92565+first*15
            errors.append(float(np.max(np.abs(p-stored[offset:offset+len(p)]))))
        assert max(errors)<2e-5
        evidence['future'][scenario]={'sites_rebuilt':[0,1,6169,6170],
                                      'replay_max_abs_error':max(errors)}
    pointer=json.loads((b.ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json').read_text(encoding='utf-8'))
    assert b.sha(pointer['CSV_path'])==pointer['CSV_sha256']==protocol['P8_sha256']
    evidence['P8_sha256']=pointer['CSV_sha256']
    b.write(OUT/'independent_verification.json',evidence)
    print(evidence,flush=True)


if __name__=='__main__':main()
