"""Rebuild the 0.055 submission from the P8 CSV and original test_y0.

Example: python github_release_anchor15_replay.py --p8 P8.csv --test-dir public --output rebuilt.csv
Only the small test_y0 member of each NPZ is read; no raw test_x is loaded.
"""
from pathlib import Path
import argparse,csv,hashlib
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument('--p8',type=Path,required=True)
parser.add_argument('--test-dir',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
ages=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500],dtype=float)
scales=np.array([10.90645,3.39567]);grid=np.log(ages);query=np.log(ages+40.)
hi=np.clip(np.searchsorted(grid,query),1,14);lo=hi-1
w=np.clip((query-grid[lo])/(grid[hi]-grid[lo]),0,1)
anchors=[]
for sc in ('ssp126','ssp585'):
    with np.load(args.test_dir/f'test_{sc}.npz',allow_pickle=False) as z:
        y=np.asarray(z['test_y0'],dtype='float64')
    assert y.shape==(6171,15,7) and np.isfinite(y).all()
    anchors.append(np.maximum((y[:,lo,:2]*(1-w)[None,:,None]+y[:,hi,:2]*w[None,:,None])/scales,0).reshape(-1,2))
anchor=np.concatenate(anchors)
with args.p8.open(encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f);assert reader.fieldnames==['id','height','agb'];rows=list(reader)
assert len(rows)==len(anchor)==185130
base=np.array([[float(r['height']),float(r['agb'])] for r in rows],dtype='float64')
assert np.isfinite(base).all() and (base>=0).all()
values=.85*base+.15*anchor
assert np.isfinite(values).all() and (values>=0).all() and not args.output.exists()
with args.output.open('w',encoding='utf8',newline='') as f:
    writer=csv.writer(f,lineterminator='\n');writer.writerow(['id','height','agb'])
    writer.writerows((row['id'],format(h,'.10f'),format(a,'.10f')) for row,(h,a) in zip(rows,values))
with args.output.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
print(f'rows={len(rows)} sha256={digest}')
