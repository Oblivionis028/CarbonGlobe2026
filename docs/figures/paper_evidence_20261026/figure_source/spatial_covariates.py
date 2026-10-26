"""Align independent public context maps for descriptive stratification only."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import netCDF4
from PIL import Image

ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--sources',type=Path,required=True)
a=ap.parse_args();root=a.project.resolve();out=a.output.resolve();sources=a.sources.resolve();out.mkdir(parents=True,exist_ok=True)
cg=root/'data/carbonglobe';mask=np.load(cg/'data_stats/mask2d.npy',mmap_mode='r');rc=np.argwhere(mask>0)
assert len(rc)==54152
for tag,value in [('train',1),('val',2),('test',3)]:
    ids=np.loadtxt(cg/(tag+'.csv'),dtype='int64');assert np.all(mask[rc[ids,0],rc[ids,1]]==value)
lat=89.75-.5*rc[:,0];lon=-179.75+.5*rc[:,1]
p=sources/'GFAD_V1-1/GFAD_V1-1.nc';d=netCDF4.Dataset(p)
np.testing.assert_allclose(d['lat'][:],89.75-.5*np.arange(360));np.testing.assert_allclose(d['lon'][:],-179.75+.5*np.arange(720))
fraction=np.zeros((4,360,720),dtype='float64')
for yearclass in range(15):fraction+=np.ma.filled(d['age'][yearclass],0.)
fraction=np.maximum(fraction,0.)
total=fraction.sum(0);dominant=fraction.argmax(0);dominance=np.divide(fraction.max(0),total,out=np.zeros_like(total),where=total>0)
# NetCDF global attributes enumerate NEEV, NEDC, BRDC, BREV. Geographic checks below
# separately check that the two broadleaf slots were not accidentally swapped.
labels=['Evergreen needleleaf','Deciduous needleleaf','Deciduous broadleaf','Evergreen broadleaf'];short=['ENF','DNF','DBF','EBF']
sanity={}
for tag,la,lo,expected in [('Amazon',-5,-60,4),('Congo',0,25,4),('Siberian_larch',62,125,2),('Canada',57,-110,1),('Eastern_US',40,-80,3)]:
    row=int((90-la)/.5);col=int((lo+180)/.5);v=fraction[:,row,col]
    sanity[tag]=dict(fractions=v.tolist(),dominant_pft=int(np.argmax(v)+1),expected=expected)
    assert np.argmax(v)+1==expected
d.close()
im=Image.open(sources/'wc2.1_10m_elev.tif');pixel=np.asarray(im,dtype='float64')
assert pixel.shape==(1080,2160)
np.testing.assert_allclose(im.tag_v2[33550][:2],[1/6,1/6]);np.testing.assert_allclose(im.tag_v2[33922][3:5],[-180,90])
valid=pixel!=-32768
weights=np.cos(np.deg2rad(90-(np.arange(1080)+.5)/6))[:,None]
w=valid*weights
num=(np.where(valid,pixel,0)*weights).reshape(360,3,720,3).sum((1,3))
den=w.reshape(360,3,720,3).sum((1,3))
elev=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
eligible=(total>=.1)&(dominance>=.6)&np.isfinite(elev)
site_eligible=eligible[rc[:,0],rc[:,1]]
expanded=root/'artifacts/cache/cg_expanded_31ca48c962b56939'
split=np.full(54152,-1,dtype='int64')
for i,name in enumerate(['train','val','holdout']):split[np.load(expanded/(name+'_ids.npy'),mmap_mode='r')]=i
assert (split>=0).all()
data=dict(rc=rc,lat=lat,lon=lon,pft=dominant[rc[:,0],rc[:,1]],pft_fraction=fraction[:,rc[:,0],rc[:,1]].T,
    total_forest_fraction=total[rc[:,0],rc[:,1]],dominant_share=dominance[rc[:,0],rc[:,1]],
    elevation_m=elev[rc[:,0],rc[:,1]],eligible=site_eligible,split=split,
    pft_map=np.where(eligible,dominant+1,np.nan),elevation_map=elev)
np.savez_compressed(out/'spatial_arrays.npz',**data)
files=[sources/'GFAD_V1-1.zip',p,sources/'wc2.1_10m_elev.zip',sources/'wc2.1_10m_elev.tif']
report=dict(pft_labels=labels,pft_abbreviations=short,original_simulator_pft_unknown=True,
    auxiliary_covariates_used_in_model_training=False,grid_alignment='0.5-degree WGS84; row 0 latitude 89.75; column 0 longitude -179.75. CG nonzero mask in C order; all three split codes agree with official ids.',
    pft_method='Sum 15 GFAD age-class fractions per PFT; use largest fraction where total mapped forest >=0.10 and dominant share >=0.60.',
    pft_order_basis='NetCDF global attribute enumeration and five independent geographic distribution checks; model-internal vegetation type is not provided.',
    elevation_method='Area-weighted mean of valid 3x3 WorldClim 10-arc-minute elevation cells; no-data excluded, sub-sea-level land retained.',
    context_year='GFAD represents 2000-2010; a contextual map, not a simulated forest-type label or future observation.',
    gfad_url='https://doi.pangaea.de/10.1594/PANGAEA.897392',gfad_download='https://hs.pangaea.de/model/Poulter-etal_2018/GFAD_V1-1.zip',
    worldclim_url='https://www.worldclim.org/data/worldclim21.html',worldclim_download='https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_elev.zip',
    grid_source='https://github.com/zhwang0/carbon-globe-website/blob/c2fb5b1fde4c0828ee962c3022ef3f7dff9c8051/js/explorer.js',
    pft_sanity_checks=sanity,files={f.name:dict(bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files},
    all_cg_sites=54152,eligible_sites=int(site_eligible.sum()),counts={})
for i,label in enumerate(short):
    report['counts'][label]={s:int(np.sum(site_eligible&(data['pft']==i)&(split==j))) for j,s in enumerate(['train','val','holdout'])}
(out/'spatial_provenance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
with (out/'spatial_site_metadata.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.writer(f);writer.writerow(['cg_site_id','latitude','longitude','context_pft','dominant_share','forest_fraction','mean_elevation_m','eligible','split'])
    for i in range(54152):writer.writerow([i,lat[i],lon[i],short[data['pft'][i]] if site_eligible[i] else 'unclassified/mixed',data['dominant_share'][i],data['total_forest_fraction'][i],data['elevation_m'][i],int(site_eligible[i]),['train','val','holdout'][split[i]]])
print(json.dumps({'eligible_sites':report['eligible_sites'],'counts':report['counts'],'geographic_checks':'passed'},ensure_ascii=False),flush=True)
