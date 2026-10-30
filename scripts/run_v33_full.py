"""Run the immutable source snapshot specified by the saved experiment config."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    suite = Path(cfg['output'])
    raise SystemExit(subprocess.call([sys.executable, '-B', str(suite/'source_snapshot/v33_queue.py'), '--suite', str(suite)]))
