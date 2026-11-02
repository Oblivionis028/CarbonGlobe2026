"""One process per operation to release GPU and mapped CPU pages between jobs."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode = True
from v34_common import read_json

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--suite', required=True); p.add_argument('--operation', required=True)
    p.add_argument('--seed', type=int); p.add_argument('--kind')
    args = p.parse_args(); suite = Path(args.suite); cfg = read_json(suite/'config.json')
    if args.operation == 'prepare':
        from v34_common import prepare
        prepare(cfg, suite)
    elif args.operation == 'preflight':
        from v34_preflight import run
        run(cfg, suite)
    elif args.operation == 'tree':
        from v34_tree import run
        run(cfg, suite, args.seed)
    elif args.operation == 'neural':
        from v34_neural import run
        run(cfg, suite, args.kind, args.seed)
    elif args.operation == 'finalize':
        from v34_finalize import run
        run(cfg, suite)
    else: raise ValueError('Unknown operation')

if __name__ == '__main__': main()
