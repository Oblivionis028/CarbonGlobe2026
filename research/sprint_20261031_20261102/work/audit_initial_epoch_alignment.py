"""Read-only replay of the initial-state epoch check, never applies a transform."""
from pathlib import Path
import json,numpy as np

ROOT=Path(__file__).resolve().parents[1]
CACHE=Path(r'D:\KAGGLE\CarbonGlobe2026\artifacts\cache\cg_expanded_31ca48c962b56939')
OUT=ROOT/'outputs/initial_epoch_alignment_20261102_replay'
ids=np.load(CACHE/'train_ids.npy',mmap_mode='r',allow_pickle=False)
inverse=np.full(54152,-1,dtype='int64');inverse[ids]=np.arange(len(ids))
mapping=np.load(ROOT/'work/cg_k_investigation/tentative_site_mapping.npy',mmap_mode='r',allow_pickle=False)
confident=np.load(ROOT/'work/cg_k_investigation/ssp126_static_confident.npy',mmap_mode='r',allow_pickle=False).astype(bool)
mask=confident&(mapping>=0)&(inverse[np.maximum(mapping,0)]>=0)
positions=np.flatnonzero(mask);local=inverse[mapping[positions]]
with np.load(Path(r'D:\KAGGLE\CarbonGlobe2026\data\competition\public\test_ssp126.npz'),allow_pickle=False) as archive:
    target=archive['test_y0'][positions,:,:2].astype('float64')
y=np.load(CACHE/'train_y.npy',mmap_mode='r',allow_pickle=False)
order=np.random.default_rng(20261102).permutation(len(positions));cut=len(order)//2
fit,hold=order[:cut],order[cut:];results=[]
for t in range(41):
    current=np.asarray(y[local,:,t,:2],dtype='float64');row={'year':t,'vars':[]}
    for v in range(2):
        x=current[fit,:,v].reshape(-1);z=target[fit,:,v].reshape(-1)
        cov=np.cov(x,z,bias=True);a=float(cov[0,1]/cov[0,0]);b=float(z.mean()-a*x.mean())
        residual=a*current[hold,:,v]+b-target[hold,:,v]
        anchored=np.array([.876341,.876])[v]*current[hold,:,v]+np.array([-.900947,-.401412])[v]-target[hold,:,v]
        row['vars'].append({'a':a,'b':b,'holdout_RMSE':float(np.sqrt(np.mean(residual*residual))),
            'anchor_RMSE':float(np.sqrt(np.mean(anchored*anchored))),'max_abs_residual':float(np.max(abs(residual)))})
    results.append(row)
report={'matched_training_sites':len(positions),'split_unit':'site','fit_sites':cut,'holdout_sites':len(positions)-cut,
    'input_alignment_only_no_hidden_future_labels':True,'all41_years':results,
    'top5_H':sorted(results,key=lambda r:r['vars'][0]['holdout_RMSE'])[:5],
    'top5_AGB':sorted(results,key=lambda r:r['vars'][1]['holdout_RMSE'])[:5],'no_transform_applied':True}
OUT.mkdir(exist_ok=False)
(OUT/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
original=json.loads((ROOT/'outputs/initial_epoch_alignment_20261102/analysis.json').read_text(encoding='utf-8'))
assert report==original
print(json.dumps({'replay_matches_original':True,'no_transform_applied':True}))
