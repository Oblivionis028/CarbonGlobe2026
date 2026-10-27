from pathlib import Path
import argparse
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts/resilient_v2'))
from io_support import read_json
parser=argparse.ArgumentParser()
parser.add_argument('step',choices=['early_lgb'])
parser.add_argument('--suite',type=Path,required=True)
parser.add_argument('--seed',type=int,required=True)
args=parser.parse_args()
from carbonglobe.profile_early_lgb import run
run(read_json(args.suite/'config.json'),args.suite,args.seed)
