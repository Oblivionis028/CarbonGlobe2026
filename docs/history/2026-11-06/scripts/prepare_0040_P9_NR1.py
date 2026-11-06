"""One fixed new-model experiment: retain P8 height and its AGB calibration."""
from pathlib import Path
import csv
import shutil
import numpy as np
from carbonglobe_feedback import ROOT,PROJECT,read,write,sha,manifest,load_csv


def transform(a, coeff, mu):
    a=np.asarray(a,dtype='float64')
    return a*(1+coeff[2:4,None]+coeff[4]*(a/(a+1)-mu[:,None]))


def main():
    out=ROOT/'outputs/P0040_P9_prepared_20261106';out.mkdir(exist_ok=False)
    best=read(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json')
    assert best['public_score']==.056 and sha(best['CSV_path'])==best['CSV_sha256']
    p8=Path(best['archive'])/'calibration'
    nr=PROJECT/'artifacts/releases/P0040_NR1_reliable_GRU_full_20261102'
    for directory in (p8,nr):
        for name,expected in read(directory/'manifest.json')['files'].items():
            assert sha(directory/name)==expected,name
    config=read(p8/'calibration.json');coeff=np.array(config['coefficients'])
    mu=np.array(read(ROOT/'outputs/P0040_P5R_feedback_20261103/P6_delivery.json')['mu_by_SSP'])
    alpha=.25
    write(out/'protocol.json',dict(fixed_weight_NR1=alpha,weight_grid_search=False,
        purpose='Add previously unscored reliable-input GRU AGB, preserving P8 height and calibration',
        formula='F(0.75*P1_AGB+0.25*NR1_AGB), with F fixed exactly to P8',
        NR1_archive=str(nr),NR1_full_sites=52814,ages=15,years=40,
        NR1_policy='retain climate except CO2; mask five uncertain ecological initial fields',
        actual_public_score=None,estimated_public_score=None,automatic_submission=False))
    rows,base=load_csv(best['CSV_path'])
    p1=np.load(p8/'baseline_scaled.npy',mmap_mode='r')
    pred=np.load(nr/'future_scaled.npy',mmap_mode='r').reshape(-1,2)
    original=np.asarray(p1[:,1]).reshape(2,-1)
    np.testing.assert_allclose(transform(original,coeff,mu).reshape(-1),base[:,1],rtol=0,atol=1e-14)
    new=base.copy();new[:,1]=transform(.75*original+.25*pred[:,1].reshape(2,-1),coeff,mu).reshape(-1)
    assert np.isfinite(new).all() and new.min()>=0
    np.testing.assert_array_equal(new[:,0],base[:,0])
    filename='CarbonGlobe_P0040_P9_NR1_AGB25_keepP8height_nonnegative.csv'
    with (out/filename).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['id','height','agb'])
        for row,a in zip(rows,new[:,1]):w.writerow([row['id'],row['height'],format(a,'.17g')])
    check_rows,check=load_csv(out/filename);np.testing.assert_array_equal(check,new)
    assert all(a['height']==b['height'] for a,b in zip(rows,check_rows))
    recipe={'alpha':alpha,'coefficients':coeff.tolist(),'mu_by_SSP':mu.tolist(),
        'expected_CSV_sha256':sha(out/filename),'filename':filename}
    shutil.copy2(best['CSV_path'],out/'P8.csv')
    shutil.copy2(p8/'baseline_scaled.npy',out/'P1_scaled.npy')
    shutil.copy2(nr/'future_scaled.npy',out/'NR1_scaled.npy')
    recipe['inputs_sha256']={n:sha(out/n) for n in ('P8.csv','P1_scaled.npy','NR1_scaled.npy')}
    write(out/'recipe.json',recipe)
    shutil.copy2(ROOT/'work/replay_0040_P9.py',out/'replay.py')
    shutil.copy2(__file__,out/'source.py')
    from replay_0040_P9 import replay
    replay(out,out/'replayed.csv')
    assert sha(out/'replayed.csv')==sha(out/filename)
    dest=PROJECT/'artifacts/submissions/20261106_P0040';dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/filename).exists();shutil.copy2(out/filename,dest/filename)
    delivery=dict(key='P9',filename=filename,candidate=str(dest/filename),CSV_sha256=sha(dest/filename),
        rows=185130,all_IDs_validated=True,scaled_targets_already=True,nonnegative_finite=True,
        height_exactly_P8=True,AGB_calibration_unchanged=True,NR1_weight=.25,
        allrow_squared_departure=float(((new-base)**2).mean()),
        max_physical=(new.max(0)*np.array([10.90645,3.39567])).tolist(),
        base_actual_score=.056,actual_public_score=None,public_score_estimate=None,
        standalone_exact_CSV_replay_passed=True,manual_submission_only=True,
        prepared_archive=str(PROJECT/'artifacts/prepared/P0040_P9_NR1_AGB25_20261106'))
    write(out/'delivery.json',delivery);manifest(out)
    shutil.copytree(out,delivery['prepared_archive'])
    assert sha(best['CSV_path'])==best['CSV_sha256']
    state_path=ROOT/'outputs/24小时冲刺_当前任务.json';state=read(state_path)
    state.update(next_manual_submission=str(dest/filename),next_submission_unscored=True,
        waiting_for_P9_actual_public_score=True,P9_delivery=str(out/'delivery.json'))
    write(state_path,state)
    print(delivery)


if __name__=='__main__':main()
