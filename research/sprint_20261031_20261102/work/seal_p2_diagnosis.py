"""Save derived diagnostics to project docs and a new verified release."""
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
OUTPUT = CHAT/'outputs/P2_AGB与树高诊断_20261031'
read = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block:=handle.read(8*1024*1024):h.update(block)
    return h.hexdigest()
def write(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

before = read(OUTPUT/'数据与尺度检查.json')
for path, expected in before['checked_files'].items():
    if sha(path) != expected:raise ValueError('Frozen source changed: '+path)
for item in OUTPUT.rglob('*.csv'):
    raise ValueError('No new CSV is expected in this diagnostic')
for file in (OUTPUT/'figures').glob('*_unlabelled.svg'):
    if '<text' in file.read_text(encoding='utf-8'):raise ValueError('Unexpected text in unlabelled figure')
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
release=PROJECT/'artifacts/releases'/('P2_diagnosis_'+stamp)
report_path=PROJECT/'docs/p2_agb_height_diagnosis_2026-10-31.md'
figure_path=PROJECT/'docs/figures/p2_diagnosis_20261031'
source_path=PROJECT/'scripts/p2_diagnosis_20261031'
for path in (release,report_path,figure_path,source_path):
    if path.exists():raise RuntimeError('Preserve existing diagnostics; choose a new version: '+str(path))
shutil.copy2(Path(__file__).resolve(),OUTPUT/'source'/Path(__file__).name)
status={'finished_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        'status':'complete','suite':str(OUTPUT),'report':str(OUTPUT/'AGB恶化与树高分支_诊断报告.md'),
        'project_report':str(report_path),'archive':str(release),'new_training':False,
        'new_submissions':False,'best_public_score_retained':.085,
        'frozen_hashes_rechecked':len(before['checked_files'])}
write(OUTPUT/'progress.json',status)
write(OUTPUT/'封存记录.json',status)
manifest={p.relative_to(OUTPUT).as_posix():sha(p) for p in sorted(OUTPUT.rglob('*')) if p.is_file() and p.name!='manifest.json'}
write(OUTPUT/'manifest.json',{'created_at':status['finished_at'],'files':manifest,'uploaded':False})
shutil.copytree(OUTPUT,release)
for relative, expected in manifest.items():
    if sha(release/relative)!=expected:raise ValueError('Archive copy differs: '+relative)
shutil.copy2(OUTPUT/'AGB恶化与树高分支_诊断报告.md',report_path)
shutil.copytree(OUTPUT/'figures',figure_path)
shutil.copytree(OUTPUT/'source',source_path)
write(CHAT/'outputs/P2_诊断当前结果.json',status)
print(json.dumps(status,ensure_ascii=True,indent=2))
