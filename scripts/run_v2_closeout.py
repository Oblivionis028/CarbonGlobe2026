from __future__ import annotations
import argparse
from datetime import datetime, timezone, timedelta
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from carbonglobe.core import now, read_json, write_json
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "supervise", "worker"])
    parser.add_argument("--outputs", required=True)
    parser.add_argument("--suite")
    parser.add_argument("--job")
    args = parser.parse_args()
    if args.stage == "prepare":
        cfg = read_json(ROOT / "configs/v2_closeout_full.json")
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
        suite = Path(cfg["artifact_dir"]) / "runs" / (stamp + "_v2_closeout_full")
        suite.mkdir(parents=True, exist_ok=False)
        write_json(suite / "config.json", cfg)
        jobs = [{"name": f"{protocol}_seed{seed}", "protocol": protocol, "seed": seed, "status": "queued"}
                for seed in cfg["seeds"] for protocol in ["history40", "early20"]]
        plan = {"created_at": now(), "suite": str(suite), "outputs": str(Path(args.outputs).resolve()), "jobs": jobs,
                "status": "prepared", "model_count": 12, "training_sites": 52814, "validation_sites": 338,
                "historical_check_sites": 1000, "uploaded": False, "user_authorized_full_site_experiments": True}
        write_json(suite / "plan.json", plan)
        write_json(Path(args.outputs) / "启动记录.json", plan)
        print(str(suite), flush=True)
        return
    if not args.suite:
        parser.error("--suite is required")
    suite = Path(args.suite)
    cfg = read_json(suite / "config.json")
    from carbonglobe.v2_closeout import supervise, worker
    if args.stage == "supervise":
        supervise(cfg, suite, Path(args.outputs).resolve())
    else:
        job = next((j for j in read_json(suite / "plan.json")["jobs"] if j["name"] == args.job), None)
        if job is None:
            parser.error("Unknown --job")
        worker(cfg, suite, job)


if __name__ == "__main__":
    main()
