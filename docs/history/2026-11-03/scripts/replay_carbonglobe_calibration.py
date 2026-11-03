"""Recreate a frozen calibrated prediction CSV without network or model training."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    config=json.loads((a.archive/'calibration.json').read_text(encoding='utf-8'))
    for name,expected in config['replay_input_sha256'].items():
        with (a.archive/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
    b=np.load(a.archive/'baseline_scaled.npy',mmap_mode='r',allow_pickle=False)
    basis=np.load(a.archive/'basis_scaled.npy',mmap_mode='r',allow_pickle=False)
    x=np.array(config['coefficients'],dtype='float64')
    pred=b+np.einsum('i,ijk->jk',x,basis,optimize=False)
    assert pred.shape==(185130,2) and np.isfinite(pred).all() and pred.min()>=0
    ids=(a.archive/'ids.txt').read_text(encoding='utf-8').splitlines();assert len(ids)==len(pred)
    assert not a.output.exists()
    with a.output.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['id','height','agb'])
        for name,row in zip(ids,pred):writer.writerow([name,format(row[0],'.17g'),format(row[1],'.17g')])
    with a.output.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    assert actual==config['expected_CSV_sha256']
    print(json.dumps({'exact_CSV_replay':True,'CSV_sha256':actual}))

if __name__=='__main__':main()
