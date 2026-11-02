"""Read public Kaggle sources and our official receipts; never submit or select."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import contextlib
import inspect
import io
import json
import os
import socket
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/score_priority_0051_20261101'
OUT.mkdir(exist_ok=True)
COMP = 'ieee-bigdata-cup-2026-ai-emulation-challenge'
socket.setdefaulttimeout(25)
for key, value in urllib.request.getproxies().items():
    if key in ('http', 'https'):
        os.environ.setdefault(key + '_proxy', value)

def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

def field(obj, *keys):
    for key in keys:
        value = getattr(obj, key, None)
        if value is not None:
            return value
    return None

record = {'checked_at': datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
          'read_only': True, 'submitted_or_selection_changed': False}
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    from kaggle import api
    api.authenticate()
    submissions = api.competition_submissions(COMP, page_size=100)
    quota = api.competition_get_submission_limits(COMP)
record['allowance'] = {k: field(quota, k) for k in ('num_today', 'num_total', 'num_allowed_now')}
record['submissions'] = [{'reference': field(x, 'ref'), 'filename': field(x, 'file_name', 'fileName'),
                          'score': str(field(x, 'public_score', 'publicScore')),
                          'status': str(field(x, 'status'))} for x in submissions]
write('official_current_receipt.json', record)
print(json.dumps({'checked_at': record['checked_at'], 'allowance': record['allowance'],
                  'latest': record['submissions'][:5]}, ensure_ascii=True), flush=True)

signature = inspect.signature(api.kernels_list)
write('kernels_list_signature.json', {'signature': str(signature)})
kwargs = {'page_size': 50, 'sort_by': 'voteCount'}
if 'competition' in signature.parameters:
    kwargs['competition'] = COMP
else:
    kwargs['search'] = 'carbonglobe'
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        kernels = api.kernels_list(**kwargs)
    results = [{'ref': field(k, 'ref'), 'title': field(k, 'title'),
                'last_run_time': str(field(k, 'last_run_time', 'lastRunTime')),
                'total_votes': field(k, 'total_votes', 'totalVotes')} for k in kernels]
    write('public_notebooks.json', {'query': kwargs, 'notebooks': results})
    print(json.dumps({'public_notebooks': results}, ensure_ascii=True), flush=True)
except Exception as error:
    write('public_notebooks.json', {'query': kwargs, 'error_type': type(error).__name__})
    print(json.dumps({'notebook_listing_error': type(error).__name__}), flush=True)

pulls = []
for reference in ('amirhosseinkarimiee/notebook04039c2d24',
                  'kalidenaiarys/carbonglobe-cross-age-lightgbm-baseline',
                  'giswlh/forestcast-climate-fingerprints-lightgbm',
                  'robinamirbahar/ecophys-crossage-net-chronosequence-operator'):
    target = OUT / 'public_sources' / reference.replace('/', '__')
    target.mkdir(parents=True, exist_ok=True)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            api.kernels_pull(reference, path=str(target), metadata=True, quiet=True)
        files = []
        for file in target.glob('*.ipynb'):
            nb = json.loads(file.read_text(encoding='utf-8'))
            sections = []
            for index, cell in enumerate(nb.get('cells', [])):
                source = cell.get('source', [])
                source = source if isinstance(source, str) else ''.join(source)
                sections.append(f'\n# CELL {index} [{cell.get("cell_type")}]\n' + source)
            (target / (file.stem + '_cells.txt')).write_text('\n'.join(sections), encoding='utf-8')
            files.append({'file': str(file), 'cells': len(nb.get('cells', [])), 'bytes': file.stat().st_size})
        pulls.append({'ref': reference, 'read_success': True, 'executed': False, 'files': files})
    except Exception as error:
        pulls.append({'ref': reference, 'read_success': False, 'error_type': type(error).__name__})
    print(json.dumps(pulls[-1], ensure_ascii=True), flush=True)
write('public_source_receipts.json', pulls)
