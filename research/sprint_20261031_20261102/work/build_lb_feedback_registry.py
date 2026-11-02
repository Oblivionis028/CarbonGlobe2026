"""Read official scores and map exact local submitted CSVs. Never submit/train."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import defaultdict
import contextlib,csv,hashlib,io,json,os,socket,subprocess,urllib.request
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
OUT=CHAT/'outputs/LB_feedback_20261101';OUT.mkdir(exist_ok=True)
REF='lucasbruzzone/carbonglobe-from-0-142-to-0-060'
COMP='ieee-bigdata-cup-2026-ai-emulation-challenge'
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(o,*keys):
    for k in keys:
        v=getattr(o,k,None)
        if v is not None:return v
    return None
now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
socket.setdefaulttimeout(25)
for key,val in urllib.request.getproxies().items():
    if key in ('http','https'):os.environ.setdefault(key+'_proxy',val)
with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
    from kaggle import api
    api.authenticate()
    rows=api.competition_submissions(COMP,page_size=100)
    quota=api.competition_get_submission_limits(COMP)
official=[]
for r in rows or []:
    filename=get(r,'file_name','fileName') or ''
    s=get(r,'public_score','publicScore')
    official.append({'filename':filename,'reference':get(r,'ref'),'status':str(get(r,'status')),
        'public_score_string':str(s),'date_UTC':str(get(r,'date'))})
write(OUT/'official_scores_receipt.json',{'checked_at':now,'submissions':official,
    'allowance':{k:get(quota,k) for k in ('num_today','num_total','num_allowed_now')},
    'read_only':True,'uploaded_or_submitted':False})
notebook=OUT/'notebook_source';notebook.mkdir(exist_ok=True)
try:
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        api.kernels_pull(REF,path=str(notebook),metadata=True,quiet=True)
    nb_record={'current_download_success':True,'executed':False,
        'files':{p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in notebook.iterdir() if p.is_file()}}
except Exception as e:nb_record={'current_download_success':False,'error_type':type(e).__name__,'executed':False}
write(OUT/'notebook_receipt.json',nb_record)
paths=subprocess.run(['rg','--files',str(PROJECT/'artifacts'),str(CHAT/'outputs'),'-g','CarbonGlobe*.csv'],
    capture_output=True,text=True,encoding='utf-8',check=True).stdout.splitlines()
index=defaultdict(list)
for name in paths:index[Path(name).name.lower()].append(Path(name))
sample=PROJECT/'data/competition/public/sample_submission.csv'
with sample.open(encoding='utf-8-sig',newline='') as stream:ids=[r['id'] for r in csv.DictReader(stream)]
assert len(ids)==185130 and len(set(ids))==len(ids)
entries=[];missing=[];ambiguous=[];matrices=[]
for record in official:
    if 'COMPLETE' not in record['status']:continue
    try:score=float(record['public_score_string'])
    except (ValueError,TypeError):continue
    matches=index.get(record['filename'].lower(),[])
    if not matches:missing.append(record);continue
    hashes={str(p):sha(p) for p in matches}
    if len(set(hashes.values()))!=1:
        ambiguous.append({**record,'conflicting_local_files':hashes});continue
    matches.sort(key=lambda p:(0 if 'releases' in p.parts else 1,len(str(p))))
    selected=matches[0];values=np.empty((185130,2),dtype='float64')
    with selected.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.reader(stream);assert next(reader)==['id','height','agb']
        count=0
        for count,row in enumerate(reader,1):
            assert count<=len(ids) and row[0]==ids[count-1]
            values[count-1]=[float(row[1]),float(row[2])]
        assert count==len(ids)
    assert np.isfinite(values).all()
    precision=len(record['public_score_string'].split('.')[-1]) if '.' in record['public_score_string'] else 0
    half=.5*10**(-precision)
    entry={**record,'matrix_index':len(entries),'public_score':score,'local_file':str(selected),
        'CSV_sha256':hashes[str(selected)],'identical_local_copies':list(hashes),
        'remote_bytes_independently_verified':False,'local_filename_and_archived_copies_match':True,
        'prediction_values_sha256':hashlib.sha256(values.tobytes()).hexdigest(),
        'rows':185130,'columns':2,'CSV_values_used_directly_no_second_normalization':True,
        'negative_values':int((values<0).sum()),'display_decimal_places':precision,
        'modeled_nearest_rounding_interval':[max(0.,score-half),score+half],
        'rounding_interval_is_an_assumption_not_extra_score_precision':True}
    entries.append(entry);matrices.append(values.reshape(-1))
    print(json.dumps({'matched':record['filename'],'score':score,'matrix_index':entry['matrix_index']},ensure_ascii=True),flush=True)
assert len(entries)>=3
matrix=np.stack(matrices);np.save(OUT/'scaled_predictions.npy',matrix,allow_pickle=False)
base=next((e['matrix_index'] for e in entries if e['reference']==57857279),min(entries,key=lambda e:e['public_score'])['matrix_index'])
duplicates=[]
for i,a in enumerate(entries):
    for b in entries[:i]:
        if a['prediction_values_sha256']==b['prediction_values_sha256']:
            duplicates.append({'indices':[b['matrix_index'],a['matrix_index']],
                               'score_difference':a['public_score']-b['public_score']})
            assert abs(a['public_score']-b['public_score'])<=.001,'Identical submitted predictions have inconsistent scores'
registry={'created_at':now,'score_type':'MSE of submitted scaled height/agb fields; not sqrt',
    'prediction_matrix':str(OUT/'scaled_predictions.npy'),'matrix_shape':list(matrix.shape),
    'prediction_matrix_sha256':sha(OUT/'scaled_predictions.npy'),'baseline_matrix_index':base,
    'id_order_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'entries':entries,
    'missing_local_files':missing,'ambiguous_local_filenames_excluded':ambiguous,'identical_predictions':duplicates,
    'public_row_mask_unknown':True,'all_rows_Gram_is_only_proxy_for_public_subset':True,
    'num_allowed_now':get(quota,'num_allowed_now'),'automatic_submission':False,'new_training':False}
write(OUT/'submission_registry.json',registry)
print(json.dumps({'registry':str(OUT/'submission_registry.json'),'matched_scored_files':len(entries),
    'missing':len(missing),'ambiguous':len(ambiguous),'matrix_shape':list(matrix.shape),
    'remaining':registry['num_allowed_now'],'notebook_download':nb_record['current_download_success']},ensure_ascii=True))
