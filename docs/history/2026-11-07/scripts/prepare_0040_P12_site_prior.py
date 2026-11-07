"""Prepare one manual leaderboard probe of matched historical AGB growth."""
import csv,shutil
import numpy as np
from carbonglobe_feedback import ROOT,PROJECT,load_csv,read,write,sha,manifest

OUT=ROOT/'outputs/P0040_P12_site_prior_prepared_20261107'
CACHE=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
SCALE=np.array([10.90645,3.39567])
THRESHOLD=.2
WEIGHT=.5

def build():
    mapping=np.load(ROOT/'work/cg_k_investigation/tentative_site_mapping.npy',mmap_mode='r')
    confident=np.load(ROOT/'work/cg_k_investigation/ssp126_static_confident.npy',mmap_mode='r').astype(bool)
    assert len(mapping)==6171 and int(confident.sum())==5994
    y0=np.full((54152,15,2),np.nan,dtype='float64');y40=np.full_like(y0,np.nan)
    counts={}
    for split,n in [('train',52814),('val',338),('holdout',1000)]:
        ids=np.load(CACHE/f'{split}_ids.npy',mmap_mode='r')
        y=np.load(CACHE/f'{split}_y.npy',mmap_mode='r')
        assert len(ids)==n and y.shape==(n,15,41,7)
        y0[ids]=np.asarray(y[:,:,0,:2],dtype='float64')/SCALE
        y40[ids]=np.asarray(y[:,:,40,:2],dtype='float64')/SCALE
        counts[split]=int(np.isin(ids,mapping[confident]).sum())
    assert not np.isnan(y0).any() and not np.isnan(y40).any()
    future=np.load(ROOT/'outputs/P0040_T5_full_20261102/derived/future_state.npy',mmap_mode='r')
    assert future.shape==(12342,15,2)
    best=read(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json')
    assert best['public_score']==.056 and sha(best['CSV_path'])==best['CSV_sha256']
    rows,base=load_csv(best['CSV_path'])
    base3=base.reshape(12342,15,2)
    direction=np.zeros_like(base3)
    report={}
    for scenario,off in (('ssp126',0),('ssp585',6171)):
        eligible=np.zeros(6171,dtype=bool)
        selected=np.where(confident)[0]
        cg0=y0[mapping[selected]];cg40=y40[mapping[selected]]
        k0=np.asarray(future[off+selected],dtype='float64')
        distance=np.sqrt(np.mean(np.square(k0-cg0),axis=(1,2)))
        accepted=distance<THRESHOLD
        site=selected[accepted]
        eligible[site]=True
        prior=np.maximum(cg40[accepted,:,1]+k0[accepted,:,1]-cg0[accepted,:,1],0)
        old=base3[off+site,:,1]
        delta=WEIGHT*(prior-old)
        delta[old==0]=0
        direction[off+site,:,1]=delta
        report[scenario]=dict(matched_sites=int(confident.sum()),eligible_sites=int(eligible.sum()),
            affected_AGB_rows=int(np.sum(delta!=0)),initial_distance_median_of_accepted=float(np.median(distance[accepted])),
            AGB_direction_rms=float(np.sqrt(np.mean(np.square(direction[off:off+6171,:,1])))),
            AGB_direction_mean=float(np.mean(direction[off:off+6171,:,1])))
    new=base3+direction
    assert np.array_equal(new[:,:,0],base3[:,:,0])
    assert np.array_equal(new[:,:,1]==0,base3[:,:,1]==0)
    assert np.isfinite(new).all() and new.min()>=0
    return rows,base,direction.reshape(-1,2),new.reshape(-1,2),best,counts,report

def main():
    OUT.mkdir(exist_ok=False)
    rows,base,direction,new,best,counts,report=build()
    folder=PROJECT/'artifacts/submissions/20261107_P0040';folder.mkdir(exist_ok=True)
    candidate=folder/'CarbonGlobe_P0040_P12_matched_site_AGB_growth_probe_nonnegative.csv'
    assert not candidate.exists()
    with candidate.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['id','height','agb'])
        for old,row in zip(rows,new):writer.writerow([old['id'],format(row[0],'.17g'),format(row[1],'.17g')])
    checked,pred=load_csv(candidate)
    assert all(a['id']==b['id'] for a,b in zip(rows,checked))
    np.testing.assert_array_equal(pred,new)
    np.testing.assert_array_equal(pred[:,0],base[:,0])
    np.save(OUT/'direction_scaled.npy',direction,allow_pickle=False)
    write(OUT/'protocol.json',dict(hypothesis='historical site growth helps future AGB where empirical R2 initial profile is similar',
        CG_site_match='static only; 5994 exact matches per scenario; 177 unmatched left P8',
        initial_distance_max=THRESHOLD,AGB_prior_weight=WEIGHT,tree_height_exactly_P8=True,
        P8_AGB_zeros_preserved=True,CG_historical_year40_labels_used=True,K_future_labels_used=False,
        CG_historical_validation_labels_included=True,public_score_prediction=None,
        not_an_independent_validation=True,automatic_submission=False))
    write(OUT/'analysis.json',dict(split_counts=counts,scenarios=report,
        overall_direction_RMS=float(np.sqrt(np.mean(direction**2))),
        max_absolute_AGB_change=float(np.max(abs(direction[:,1]))),
        rows_changed=int(np.sum(direction[:,1]!=0))))
    delivery=dict(key='P12',candidate=str(candidate),filename=candidate.name,CSV_sha256=sha(candidate),
        parent_P8_CSV=best['CSV_path'],parent_P8_sha256=best['CSV_sha256'],
        direction_path=str(OUT/'direction_scaled.npy'),direction_sha256=sha(OUT/'direction_scaled.npy'),
        rows=185130,public_score=None,automatic_submission=False,
        formula='P8 H exact; eligible matched AGB = half P8 plus half adjusted CG historical growth; P8 zero stays zero')
    write(OUT/'delivery.json',delivery)
    shutil.copy2(__file__,OUT/'source.py');shutil.copy2(ROOT/'work/carbonglobe_feedback.py',OUT/'helpers.py')
    manifest(OUT)
    old0064=PROJECT/'artifacts/releases/LB3_public0064_20261101_202532/candidates/CarbonGlobe_LB3_RoundingAware32_nonnegative.csv'
    assert sha(old0064)=='7a73c2ee23cb1c9ff1be1e7ef3216070812aede3ab40f7ae3b3d470618968be8'
    assert sha(best['CSV_path'])==best['CSV_sha256']
    print(dict(candidate=str(candidate),sha256=delivery['CSV_sha256'],analysis=read(OUT/'analysis.json')))
if __name__=='__main__':main()
