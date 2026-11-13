"""Compare public NASA climate series with the provided K input, without target data."""

import calendar
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

from audit_0040_shared_weather_scaler import K, STATS
from carbonglobe_feedback import PROJECT, ROOT, read, sha, write
from train_0040_reference_weather import VERIFY
from carbonglobe.data import zip_memmap


OUT = ROOT/'outputs/P0040_public_climate_sources_20261113_exact_grid'
SOURCE = 'https://power.larc.nasa.gov/api/projection/monthly/point'
MODELS = ('gfdl_esm4','giss_e2_1_g','ec_earth3','mpi_esm1_2_hr','ensemble')
POINTS = ((-104.25,39.75),(-90.75,35.25),(-62.25,-8.25),(29.25,-.75),
          (102.75,30.75),(12.75,51.75),(147.75,-35.25),(-122.25,50.25),
          (63.75,60.75),(23.25,-24.75),(74.25,20.25),(41.25,59.25))
PREVIOUS_REQUESTS = ROOT/'outputs/P0040_public_climate_sources_20261113/source_receipts.json'
PARAMETERS = ('T2M','PRECTOTCORR','ALLSKY_SFC_SW_DWN')
YEARS = np.arange(2021,2061)


def retrieve(query):
    longitude,latitude,model = query
    args = dict(parameters=','.join(PARAMETERS),community='AG',longitude=longitude,latitude=latitude,
                start='202101',end='206012',format='JSON',scenario='ssp126',model=model)
    args['time-standard'] = 'UTC'
    url = f'{SOURCE}?{urlencode(args)}'
    for timeout in (12,20):
        try:
            with urlopen(url,timeout=timeout) as response:
                value = json.load(response)
            return query,dict(url=url,header=value['header'],parameters=value['properties']['parameter'],
                              coordinates=value['geometry']['coordinates'])
        except (URLError,TimeoutError,KeyError,ValueError) as exc:
            error = type(exc).__name__
    return query,dict(url=url,error=error)


def seasonal_anomaly(values):
    return values-values.mean(axis=-2,keepdims=True)


def summarize(physical, observed):
    split = len(physical)//2
    anomalies = seasonal_anomaly(physical)
    target = seasonal_anomaly(observed)
    fit_a,fit_b = np.polyfit(physical[:split].ravel(),observed[:split].ravel(),1)
    error = observed[split:]-(fit_a*physical[split:]+fit_b)
    by_site = [float(np.corrcoef(a.ravel(),b.ravel())[0,1]) for a,b in zip(anomalies[split:],target[split:])]
    return dict(train_sites=split,holdout_sites=len(physical)-split,affine_a=float(fit_a),affine_b=float(fit_b),
                holdout_RMSE=float(np.sqrt(np.mean(error**2))),holdout_std=float(observed[split:].std()),
                held_out_site_month_anomaly_corr=by_site,mean_anomaly_corr=float(np.mean(by_site)))


def main():
    OUT.mkdir(exist_ok=False)
    best = read(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json')
    assert sha(best['CSV_path'])==best['CSV_sha256']
    matching = ROOT/'work/cg_k_investigation'
    mapping = np.load(matching/'tentative_site_mapping.npy',mmap_mode='r',allow_pickle=False)
    confident = np.load(matching/'ssp126_static_confident.npy',mmap_mode='r',allow_pickle=False).astype(bool)
    land = np.argwhere(np.load(PROJECT/'data/carbonglobe/data_stats/mask2d.npy',mmap_mode='r',allow_pickle=False)>0)
    table = {tuple(item):index for index,item in enumerate(land.tolist())}
    inverse = {int(cg):int(k) for k,cg in zip(np.flatnonzero(confident),mapping[confident],strict=True)}
    # Request public coordinates from the archive, with all data matching done locally.
    queries = [(lon,lat,name) for lon,lat in POINTS for name in MODELS]
    cached = {tuple(entry['query']):{k:v for k,v in entry.items() if k!='query'}
              for entry in read(PREVIOUS_REQUESTS) if 'error' not in entry}
    with ThreadPoolExecutor(max_workers=5) as pool:
        raw = dict(pool.map(retrieve,[key for key in queries if key not in cached]))
    raw.update({key:cached[key] for key in queries if key in cached})
    write(OUT/'source_receipts.json',[{'query':key,**item} for key,item in raw.items()])
    valid = {}
    for lon,lat in POINTS:
        grid = (int(round((89.75-lat)*2)),int(round((lon+179.75)*2)))
        if grid in table and table[grid] in inverse:
            valid[(lon,lat)] = inverse[table[grid]]
    assert len(valid)==len(POINTS)
    source = zip_memmap(K/'test_ssp126.npz','test_x.npy')
    solar = read(VERIFY)['scenarios']['ssp126']
    b,a = (np.array(solar[key]) for key in ('solar_zero_offsets','solar_hour_relative_scales'))
    keys = [f'{year}{month:02}' for year in YEARS for month in range(1,13)]
    days = np.array([calendar.monthrange(int(year),month)[1] for year in YEARS for month in range(1,13)]).reshape(-1,12)
    report = {}
    for model in MODELS:
        fit, check, sites = [],[],[]
        for (lon,lat),site in valid.items():
            ref = raw[(lon,lat,model)]
            if 'error' in ref:
                continue
            met = np.array([[ref['parameters'][name]['ssp126'][key] for key in keys] for name in PARAMETERS]).reshape(3,40,12)
            if not np.isfinite(met).all() or (met==-999.).any():
                continue
            met[0] += 273.15
            met[1] *= days
            x = source[site]
            k_solar = ((x[...,35:129:4].astype(np.float64)-b)/a).mean(-1)
            check.append(np.stack([x[...,0],x[...,1],k_solar]))
            fit.append(met)
            sites.append((lon,lat))
        if len(sites)>=4:
            physical,observed = np.stack(fit),np.stack(check)
            report[model] = dict(sites=len(sites),source_points=sites,
                 fields={name:summarize(physical[:,j],observed[:,j]) for j,name in enumerate(PARAMETERS)})
            print(model,len(sites),{k:round(v['mean_anomaly_corr'],5) for k,v in report[model]['fields'].items()},flush=True)
    write(OUT/'results.json',dict(fixed_points=len(POINTS),matched_points=len(valid),public_queries=len(queries),
          successful_queries=sum('error' not in r for r in raw.values()),years=YEARS.tolist(),models=report,
          note='Tests candidate climate inputs only; no ecosystem outcome or hidden competition label used.',
          official_stat_file_sha256=sha(STATS),read_only=True,automatic_submission=False))
    print('matched',len(valid),'successful requests',sum('error' not in r for r in raw.values()),flush=True)


if __name__=='__main__':
    main()
