"""Independent value and byte replay of P12 from P8 and sealed direction."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
from carbonglobe_feedback import ROOT,read,load_csv,sha,write

def main():
    out=ROOT/'outputs/P0040_P12_site_prior_prepared_20261107'
    d=read(out/'delivery.json');assert sha(d['parent_P8_CSV'])==d['parent_P8_sha256']
    assert sha(d['direction_path'])==d['direction_sha256']
    rows,base=load_csv(d['parent_P8_CSV']);direction=np.load(d['direction_path'],mmap_mode='r')
    assert direction.shape==(185130,2) and np.all(direction[:,0]==0)
    p=base+direction
    candidate=Path(d['candidate'])
    actual_rows,actual=load_csv(candidate)
    np.testing.assert_array_equal(actual,p)
    assert all(a['id']==b['id'] for a,b in zip(rows,actual_rows))
    assert np.array_equal(p[:,0],base[:,0]) and np.array_equal(p[:,1]==0,base[:,1]==0)
    assert p.min()>=0 and np.isfinite(p).all()
    scratch=out/'independent_replay.csv';assert not scratch.exists()
    with scratch.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['id','height','agb'])
        for original,row in zip(rows,p):w.writerow([original['id'],format(row[0],'.17g'),format(row[1],'.17g')])
    digest=sha(scratch);assert digest==sha(candidate)==d['CSV_sha256']
    write(out/'independent_replay.json',dict(exact_values=True,exact_bytes=True,sha256=digest,
        rows=185130,tree_height_exact=True,parent_AGB_zero_preserved=True,
        official_public_score=None,automatic_submission=False))
    print(read(out/'independent_replay.json'))
if __name__=='__main__':main()
