from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

AGES = np.array([1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500], dtype=np.int64)
SCALE = np.array([10.90645, 3.39567], dtype=np.float64)
SCENARIOS = ["ssp126", "ssp585"]
FEATURE_VERSION = "mean136_trend136_seasonalstd136_y0seven_logage_v1"
N_FEATURES = 416
PROJECT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_config(path=None):
    path = Path(path or PROJECT / "configs/baseline.json").resolve()
    config = read_json(path)
    local = PROJECT / "paths.local.json"
    if local.is_file():
        overrides = read_json(local)
        if set(overrides) - {"data_dir", "test_dir", "artifact_dir"}:
            raise ValueError("paths.local.json may override paths only")
        config.update(overrides)
    for key in ["data_dir", "test_dir", "artifact_dir"]:
        p = Path(config[key])
        config[key] = str((PROJECT / p).resolve() if not p.is_absolute() else p.resolve())
    output = Path(config["artifact_dir"])
    for source_key in ["data_dir", "test_dir"]:
        source = Path(config[source_key])
        if output == source or output.is_relative_to(source):
            raise ValueError("Artifacts must not be inside an original-data directory")
    if config["test_initial_state_policy"] != "as_provided":
        raise ValueError("Only explicitly unmodified test initial states are implemented")
    return config


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def source_fingerprint(config):
    root = Path(config["data_dir"])
    paths = [root / "data_global/glob_X_fea.npy"]
    paths += [root / f"data_global/glob_Y{age:03d}.npy" for age in AGES]
    paths += [root / f"{split}.csv" for split in ["train", "val"]]
    records = []
    for path in paths:
        stat = path.stat()
        row = {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if path.suffix == ".csv":
            row["sha256"] = sha256(path)
        records.append(row)
    payload = {"feature_version": FEATURE_VERSION, "files": records}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), payload


def check_splits(train, val, n_sites):
    for name, ids in [("train", train), ("val", val)]:
        if ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"Invalid {name} indices")
        if len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= n_sites:
            raise ValueError(f"Duplicate or out-of-bounds {name} indices")
    if np.intersect1d(train, val).size:
        raise ValueError("Train/validation site overlap")


def metric(pred_scaled, true_scaled, ages=None):
    pred = np.asarray(pred_scaled, dtype=np.float64)
    true = np.asarray(true_scaled, dtype=np.float64)
    if pred.shape != true.shape or pred.ndim != 2 or pred.shape[1] != 2 or not len(pred):
        raise ValueError("Expected equally shaped nonempty (N, 2) predictions and targets")
    if not np.isfinite(pred).all() or not np.isfinite(true).all():
        raise ValueError("Nonfinite predictions or targets")
    sq = np.square(pred - true)
    columns = sq.mean(axis=0)
    result = {"rows": len(pred), "score": float(columns.mean()),
              "height_mse": float(columns[0]), "agb_mse": float(columns[1])}
    if ages is not None:
        ages = np.asarray(ages)
        if ages.shape != (len(pred),):
            raise ValueError("Age row alignment mismatch")
        result["by_age"] = {str(int(age)): float(sq[ages == age].mean()) for age in np.unique(ages)}
    return result


def new_run(config, kind):
    root = Path(config["artifact_dir"]) / "runs"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    run = root / f"{stamp}_{kind}"
    run.mkdir()
    write_json(run / "config.json", config)
    (run / "run.md").write_text(f"# CarbonGlobe {kind} 运行日志\n\n开始：{now()}\n\n", encoding="utf-8")
    return run


def log(run, text):
    print(text, flush=True)
    with (Path(run) / "run.md").open("a", encoding="utf-8") as f:
        if text.startswith("|"):
            f.write(text + "\n")
        else:
            f.write("\n" + text + "\n\n")
