"""Download public covariate rasters to a separate analysis folder (no uploads)."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import ssl
import urllib.request
import zipfile

ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
tasks={
    'GFAD_V1-1.zip':('https://hs.pangaea.de/model/Poulter-etal_2018/GFAD_V1-1.zip',60*1024*1024),
    'wc2.1_10m_elev.zip':('https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_elev.zip',15*1024*1024),
    'ne_110m_land.geojson':('https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson',1024*1024),
}
manifest={}
for filename,(url,limit) in tasks.items():
    target=out/filename
    if not target.exists():
        print('Downloading '+filename,flush=True)
        req=urllib.request.Request(url,headers={'User-Agent':'CarbonGlobe-local-research/1.0'})
        with urllib.request.urlopen(req,timeout=55) as response,target.with_suffix(target.suffix+'.partial').open('wb') as f:
            size=0
            while block:=response.read(1024*1024):
                size+=len(block)
                if size>limit:raise ValueError('Download exceeds expected size')
                f.write(block)
        target.with_suffix(target.suffix+'.partial').replace(target)
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    manifest[filename]=dict(url=url,bytes=target.stat().st_size,sha256=digest,retrieved_or_verified_utc=datetime.now(timezone.utc).isoformat(),upload=False)
    print('Saved '+filename+': '+str(target.stat().st_size)+' bytes',flush=True)
    if filename.endswith('.zip'):
        with zipfile.ZipFile(target) as archive:
            assert archive.testzip() is None
            manifest[filename]['members']=archive.namelist()
            for member in archive.infolist():
                if member.filename.lower().endswith(('.nc','.txt','.pdf','.md','.tif')):
                    resolved=(out/member.filename).resolve()
                    if not resolved.is_relative_to(out):raise ValueError('Unsafe archive member')
                    if member.file_size>350*1024*1024:raise ValueError('Unexpectedly large member')
                    resolved.parent.mkdir(parents=True,exist_ok=True)
                    if not resolved.exists():
                        with archive.open(member) as src,resolved.open('wb') as dst:
                            while block:=src.read(1024*1024):dst.write(block)
(out/'download_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest),flush=True)
