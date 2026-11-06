"""Local bookkeeping for manually submitted, officially verified predictions."""
from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json
import os
import shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
AGES=[1,10,20,30,50,70,100,150,200,250,300,350,400,450,500]


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);assert reader.fieldnames==['id','height','agb'];rows=list(reader)
    assert len(rows)==185130
    for i,row in enumerate(rows):
        scenario=['ssp126','ssp585'][i//92565];local=i%92565
        assert row['id']==f'{scenario}_{local//15}_{AGES[local%15]}'
    values=np.array([[float(r['height']),float(r['agb'])] for r in rows],dtype='float64')
    assert np.isfinite(values).all() and values.min()>=0
    return rows,values


def manifest(folder):
    folder=Path(folder)
    write(folder/'manifest.json',{'created_at':datetime.now().astimezone().isoformat(timespec='seconds'),
       'files':{p.relative_to(folder).as_posix():sha(p) for p in folder.rglob('*') if p.is_file() and p.name!='manifest.json'}})
    for relative,expected in read(folder/'manifest.json')['files'].items():assert sha(folder/relative)==expected


def record_feedback(delivery_path,score,registry_path,out,caller,archive_date='20261103'):
    out=Path(out);out.mkdir(exist_ok=False)
    delivery=read(delivery_path);assert sha(delivery['candidate'])==delivery['CSV_sha256']
    snapshot=read(ROOT/'outputs/P0040_next_evidence_20261102/snapshot_last_attempt.json')
    hits=[r for r in snapshot['latest_submissions'] if r['filename']==delivery['filename'] and 'COMPLETE' in r['status'] and float(r['public_score'])==score]
    assert hits,'Official completed submission matching the reported score is required'
    now=datetime.now().astimezone().isoformat(timespec='seconds')
    official={'checked_at':snapshot['checked_at'],'official':hits[0],'allowance':snapshot['allowance'],
              'allowance_error':snapshot.get('allowance_query_error'),'read_only':True,'submitted_by_agent':False}
    write(out/'official_receipt.json',official)
    best_path=ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json';old=read(best_path)
    assert sha(old['CSV_path'])==old['CSV_sha256']
    old0064=PROJECT/'artifacts/releases/LB3_public0064_20261101_202532/candidates/CarbonGlobe_LB3_RoundingAware32_nonnegative.csv'
    assert sha(old0064)=='7a73c2ee23cb1c9ff1be1e7ef3216070812aede3ab40f7ae3b3d470618968be8'
    assert len(archive_date)==8 and archive_date.isdigit()
    key=delivery['key'];archive=PROJECT/'artifacts/releases'/f'P0040_{key}_public{int(round(score*1000)):04d}_{archive_date}'
    (archive/'candidates').mkdir(parents=True,exist_ok=False)
    shutil.copy2(delivery['candidate'],archive/'candidates'/delivery['filename'])
    shutil.copy2(delivery_path,archive/'original_delivery.json')
    shutil.copy2(out/'official_receipt.json',archive/'official_receipt.json')
    shutil.copy2(__file__,archive/'feedback_helpers.py');shutil.copy2(caller,archive/'source.py')
    if delivery.get('direction_path'):
        assert sha(delivery['direction_path'])==delivery['direction_sha256']
        shutil.copy2(delivery['direction_path'],archive/'direction_scaled.npy')
    write(archive/'previous_best_pointer.json',old)
    write(archive/'scored_delivery.json',{**delivery,'actual_public_score':score,'official_reference':hits[0]['reference']})
    manifest(archive)
    current=old
    if score<old['public_score']:
        current={'updated_at':now,'archive':str(archive),'public_score':score,
           'CSV_path':str(archive/'candidates'/delivery['filename']),'CSV_sha256':delivery['CSV_sha256'],
           'official_submission_reference':hits[0]['reference'],'previous_public_score':old['public_score'],
           'previous_archive':old['archive'],'original0064_archive':old.get('original0064_archive',str(old0064.parents[1])),
           'calibration_P1_pointer':old.get('calibration_P1_pointer'),
           'method':delivery.get('shape_formula',key),'scaled_targets_already':True,
           'manually_submitted':True,'official_receipt':str(archive/'official_receipt.json')}
        write(best_path,current)
    rows,values=load_csv(delivery['candidate']);parent=read(registry_path)
    assert sha(parent['prediction_matrix'])==parent['prediction_matrix_sha256']
    entries=parent['entries'];n=len(entries)
    assert not any(e['reference']==hits[0]['reference'] for e in entries)
    matrix=np.load(parent['prediction_matrix'],mmap_mode='r',allow_pickle=False);assert matrix.shape==(n,370260)
    new=np.lib.format.open_memmap(out/'scaled_predictions.npy',mode='w+',dtype='float64',shape=(n+1,370260))
    for i in range(0,n,4):new[i:min(n,i+4)]=matrix[i:min(n,i+4)]
    new[n]=values.reshape(-1);new.flush();del new
    entry={'matrix_index':n,'filename':delivery['filename'],'reference':hits[0]['reference'],'public_score':score,
       'public_score_string':hits[0]['public_score'],'status':hits[0]['status'],
       'local_file':str(archive/'candidates'/delivery['filename']),'CSV_sha256':delivery['CSV_sha256'],
       'rows':185130,'columns':2,'actual_scored_submission':True,'CSV_values_used_directly_no_second_normalization':True}
    registry={**parent,'created_at':now,'entries':entries+[entry],'matrix_shape':[n+1,370260],
       'prediction_matrix':str(out/'scaled_predictions.npy'),'prediction_matrix_sha256':sha(out/'scaled_predictions.npy'),
       'baseline_matrix_index':n if score<old['public_score'] else parent['baseline_matrix_index'],
       'calibration_reference_P1_index':36,
       'num_allowed_now':None if snapshot['allowance'] is None else snapshot['allowance']['num_allowed_now']}
    write(out/'submission_registry.json',registry)
    assert sha(current['CSV_path'])==current['CSV_sha256'] and sha(old['CSV_path'])==old['CSV_sha256']
    return {'official':official,'archive':str(archive),'current_best':current,
            'registry':registry,'rows':rows,'values':values,'delivery':delivery}
