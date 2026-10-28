"""Separate preparation/preflight from an explicit full-training invocation."""
from pathlib import Path
import argparse
import json
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/resilient_v2'))
from io_support import read_json


def main():
    parser = argparse.ArgumentParser(description='V3 preparation and paired full-site training, no upload.')
    parser.add_argument('step', choices=['prepare', 'preflight', 'train', 'report'])
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--window', choices=['history40', 'early20'], default='history40')
    args = parser.parse_args()
    cfg = read_json(args.config if args.config else args.suite / 'config.json')
    if args.step == 'prepare':
        from carbonglobe.transformer_train import prepare
        result = prepare(cfg, args.suite)
    elif args.step == 'preflight':
        from carbonglobe.transformer_preflight import preflight
        result = preflight(cfg, args.suite)
    elif args.step == 'train':
        from carbonglobe.transformer_train import run_pair
        result = run_pair(cfg, args.suite, args.seed, args.window)
    else:
        from carbonglobe.transformer_report import report
        result = report(cfg, args.suite)
    print(json.dumps(result, ensure_ascii=True, default=str))


if __name__ == '__main__':
    main()
