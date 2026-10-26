from pathlib import Path
import argparse
import os
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from carbonglobe.submission_batch import prepare

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--outputs', required=True)
    args = parser.parse_args()
    receipt = prepare(args.outputs)
    print('Five candidate files ready:', receipt['delivery'])
