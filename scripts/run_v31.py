"""Entry point for frozen V3.1 preparation/checks/training/report steps."""
from pathlib import Path
import argparse
import sys
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts/resilient_v2'))
from io_support import read_json, write_json
from carbonglobe.core import now, sha256
import v31_runtime as runtime

parser = argparse.ArgumentParser()
parser.add_argument('step', choices=['checks', 'early20', 'history40', 'report'])
parser.add_argument('--suite', required=True, type=Path)
args = parser.parse_args()
cfg = read_json(args.suite/'config.json')
if args.step == 'checks':
    runtime.prepare(args.suite, cfg)
    runtime.data_checks(args.suite, cfg)
    runtime.gpu_checks(args.suite, cfg)
    write_json(args.suite/'checks_complete.json', {
        'completed_at': now(), 'source_manifest_sha256': sha256(args.suite/'source_sha256.json'),
        'all_checks_passed': True, 'execute_all_four': True, 'ablation_figures': False})
    runtime.progress(args.suite, 'checks', 'complete', scientific_training=False)
elif args.step in ['early20', 'history40']:
    runtime.run(args.suite, cfg, 20 if args.step == 'early20' else 40)
    if args.step == 'early20':
        runtime.paired_gate(args.suite)
else:
    runtime.report(args.suite, cfg)
