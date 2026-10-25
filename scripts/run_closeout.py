from pathlib import Path
import os
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import argparse
from carbonglobe.core import load_config
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['freeze', 'experiments'])
    parser.add_argument('--outputs', required=True)
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'configs/v1_closeout.json'))
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == 'freeze':
        from carbonglobe.release import freeze
        freeze(config, args.outputs)
    else:
        from carbonglobe.small_experiments import run_experiments
        run_experiments(config, args.outputs)
