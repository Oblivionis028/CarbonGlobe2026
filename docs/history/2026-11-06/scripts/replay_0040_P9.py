"""Standalone P9 CSV reconstruction from three frozen prediction files."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def replay(archive,output):
    archive=Path(archive);output=Path(output);assert not output.exists()
    r=json.loads((archive/'recipe.json').read_text(encoding='utf-8'))
    for name,expected in r['inputs_sha256'].items():assert sha(archive/name)==expected
    p=np.load(archive/'P1_scaled.npy',mmap_mode='r')[:,1].reshape(2,-1)
    n=np.load(archive/'NR1_scaled.npy',mmap_mode='r').reshape(-1,2)[:,1].reshape(2,-1)
    c=np.array(r['coefficients']);mu=np.array(r['mu_by_SSP'])
    a=(1-r['alpha'])*p+r['alpha']*n
    result=(a*(1+c[2:4,None]+c[4]*(a/(a+1)-mu[:,None]))).reshape(-1)
    assert np.isfinite(result).all() and result.min()>=0
    with (archive/'P8.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==len(result)==185130
    with output.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['id','height','agb'])
        for row,a in zip(rows,result):writer.writerow([row['id'],row['height'],format(a,'.17g')])
    assert sha(output)==r['expected_CSV_sha256']
    print({'exact_CSV_replay':True,'sha256':sha(output)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();replay(a.archive,a.output)
