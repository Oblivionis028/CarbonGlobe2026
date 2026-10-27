from pathlib import Path
import argparse
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts/resilient_v2'))
from io_support import read_json

parser=argparse.ArgumentParser(description='Full-site paired age-profile experiments; no upload.')
parser.add_argument('step',choices=['prepare','lgb','gru','smoke','report'])
parser.add_argument('--suite',required=True,type=Path)
parser.add_argument('--config',type=Path)
parser.add_argument('--seed',type=int)
parser.add_argument('--window',default='history40',choices=['history40','early20'])
args=parser.parse_args()
cfg=read_json(args.config if args.config else args.suite/'config.json')
if args.step=='prepare':
    from carbonglobe.profile_data import prepare
    prepare(cfg,args.suite)
elif args.step=='lgb':
    from carbonglobe.profile_lgb import run
    run(cfg,args.suite,args.seed)
elif args.step in ['gru','smoke']:
    from carbonglobe.profile_gru import run,smoke
    if args.step=='smoke':print(smoke(cfg,args.suite))
    else:run(cfg,args.suite,args.seed,args.window)
else:
    from carbonglobe.profile_report import report
    report(cfg,args.suite)
