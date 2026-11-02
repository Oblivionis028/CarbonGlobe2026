"""Version preflight corrections. Never alter source after a formal worker starts."""
import ast,hashlib,json,shutil
from datetime import datetime,timezone,timedelta
from pathlib import Path
CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
pointer=json.loads((CHAT/'outputs/V34_当前任务.json').read_text(encoding='utf-8'))
suite=Path(pointer['suite']);src=suite/'source'
if (suite/'models').exists() and any((suite/'models').iterdir()):raise RuntimeError('Formal model directory exists; do not rewrite running source')
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
rev=suite/'source_revisions'/stamp;rev.mkdir(parents=True)
shutil.copy2(suite/'source_sha256.json',rev/'source_sha256_before.json')
for p in (CHAT/'work/v34_runtime').glob('*.py'):
 ast.parse(p.read_text(encoding='utf-8'))
 if (src/p.name).read_bytes()!=p.read_bytes():
  shutil.copy2(src/p.name,rev/p.name)
  shutil.copy2(p,src/p.name);shutil.copy2(p,PROJECT/'scripts/v34'/p.name)
index={p.relative_to(src).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in src.rglob('*') if p.is_file()}
(suite/'source_sha256.json').write_text(json.dumps(index,indent=2,ensure_ascii=False),encoding='utf-8')
record={'updated_at':stamp,'formal_training_started':False,'purpose':'pre-training correctness correction','source_files':len(index)}
(rev/'revision.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps(record))
