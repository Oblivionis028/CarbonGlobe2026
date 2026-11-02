from __future__ import annotations

import math
from pathlib import Path
import struct
import time
import zipfile

import numpy as np

from .core import AGES, FEATURE_VERSION, N_FEATURES, SCALE, check_splits, now, read_json, sha256, source_fingerprint, write_json


def zip_memmap(path, name):
    """Read-only mapping for validated, uncompressed numeric NPY ZIP members."""
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(name)
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Compressed NPZ member: make a separate bounded cache first; do not load it whole")
        with archive.open(info) as member:
            version = np.lib.format.read_magic(member)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(member)
            else:
                raise ValueError(f"Unsupported NPY version {version}")
            header_bytes = member.tell()
        if dtype.hasobject or not np.issubdtype(dtype, np.number):
            raise ValueError("Only numeric arrays are accepted")
        if info.file_size != header_bytes + math.prod(shape) * dtype.itemsize:
            raise ValueError("NPY member size mismatch")
        with path.open("rb") as f:
            f.seek(info.header_offset)
            header = struct.unpack("<4s5H3I2H", f.read(30))
        if header[0] != b"PK\x03\x04":
            raise ValueError("Invalid local ZIP header")
        offset = info.header_offset + 30 + header[-2] + header[-1] + header_bytes
        if offset + math.prod(shape) * dtype.itemsize > path.stat().st_size:
            raise ValueError("Mapped array would exceed file bounds")
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")


def climate_summary(batch):
    batch = np.asarray(batch, dtype=np.float32)
    if batch.ndim != 4 or batch.shape[1:] != (40, 12, 136):
        raise ValueError(f"Unexpected climate shape {batch.shape}")
    if not np.isfinite(batch).all():
        raise ValueError("Nonfinite climate inputs")
    mean = batch.mean(axis=(1, 2), dtype=np.float64)
    trend = batch[:, -5:].mean(axis=(1, 2), dtype=np.float64) - batch[:, :5].mean(axis=(1, 2), dtype=np.float64)
    season = batch.std(axis=2, dtype=np.float64).mean(axis=1)
    return np.concatenate([mean, trend, season], axis=1).astype(np.float32)


def combine_features(climate, initial, ages=AGES):
    if climate.shape[1:] != (408,) or initial.shape != (len(climate), len(ages), 7):
        raise ValueError("Climate/initial-state alignment mismatch")
    out = np.empty((len(climate), len(ages), N_FEATURES), dtype=np.float32)
    out[:, :, :408] = climate[:, None, :]
    out[:, :, 408:415] = initial
    out[:, :, 415] = np.log1p(ages).astype(np.float32)[None, :]
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite features")
    return out.reshape(-1, N_FEATURES)


def build_split(root, ids, chunk):
    root = Path(root)
    x = np.load(root / "data_global/glob_X_fea.npy", mmap_mode="r", allow_pickle=False)
    if x.shape[1:] != (40, 12, 136) or x.dtype != np.float32 or x.flags.writeable:
        raise ValueError("Unexpected training input format")
    summary = np.empty((len(ids), 408), np.float32)
    for start in range(0, len(ids), chunk):
        summary[start:start + chunk] = climate_summary(x[ids[start:start + chunk]])
    del x
    initial = np.empty((len(ids), len(AGES), 7), np.float32)
    target = np.empty((len(ids), len(AGES), 2), np.float32)
    for j, age in enumerate(AGES):
        y = np.load(root / f"data_global/glob_Y{age:03d}.npy", mmap_mode="r", allow_pickle=False)
        if y.shape[1:] != (41, 12, 7) or y.dtype != np.float32 or y.flags.writeable:
            raise ValueError("Unexpected target format")
        initial[:, j] = y[ids, 0, 11, :]
        target[:, j] = y[ids, 40, 11, :2]
        del y
    return {"features": combine_features(summary, initial),
            "target": (target.reshape(-1, 2) / SCALE).astype(np.float32),
            "base": (initial[:, :, :2].reshape(-1, 2) / SCALE).astype(np.float32),
            "site": np.repeat(ids, len(AGES)), "age": np.tile(AGES, len(ids))}


def prepare(config):
    fingerprint, sources = source_fingerprint(config)
    cache = Path(config["artifact_dir"]) / "cache" / fingerprint[:16]
    if (cache / "metadata.json").is_file():
        metadata = read_json(cache / "metadata.json")
        if metadata["fingerprint"] != fingerprint:
            raise ValueError("Cache fingerprint mismatch")
        for split in ["train", "val"]:
            for key in ["features", "target", "base", "site", "age"]:
                if not (cache / f"{split}_{key}.npy").is_file():
                    raise ValueError("Incomplete cache; use a fresh artifact directory")
        for name, expected in metadata["cache_sha256"].items():
            if sha256(cache / name) != expected:
                raise ValueError(f"Cache content changed: {name}")
        print(f"Using validated cache: {cache}", flush=True)
        return cache
    started = time.perf_counter()
    root = Path(config["data_dir"])
    train = np.loadtxt(root / "train.csv", dtype=np.int64, ndmin=1)
    val = np.loadtxt(root / "val.csv", dtype=np.int64, ndmin=1)
    x = np.load(root / "data_global/glob_X_fea.npy", mmap_mode="r", allow_pickle=False)
    check_splits(train, val, len(x))
    del x
    cache.mkdir(parents=True, exist_ok=True)
    for name, ids in [("train", train), ("val", val)]:
        values = build_split(root, ids, int(config["site_chunk"]))
        for key, value in values.items():
            np.save(cache / f"{name}_{key}.npy", value, allow_pickle=False)
        print(f"Prepared {name}: sites={len(ids)}, sequences={len(values['features'])}", flush=True)
        del values
    metadata = {"created_at": now(), "feature_version": FEATURE_VERSION, "fingerprint": fingerprint,
                "source_check": "file size/mtime and split SHA256; original full audit is separate",
                "sources": sources, "train_sites": len(train), "val_sites": len(val),
                "features": N_FEATURES, "ages": AGES.tolist(), "scale": SCALE.tolist(),
                "cache_sha256": {p.name: sha256(p) for p in sorted(cache.glob("*.npy"))},
                "seconds": time.perf_counter() - started}
    write_json(cache / "metadata.json", metadata)
    (cache / "prepare.md").write_text(
        f"# 特征缓存记录\n\n时间：{metadata['created_at']}\n\n训练站点 {len(train)}；验证站点 {len(val)}。\n\n"
        f"特征版本：{FEATURE_VERSION}；维数 {N_FEATURES}。\n\n原始数据只读；缓存是衍生数据，不纳入 Git。\n\n"
        f"处理耗时：{metadata['seconds']:.2f} 秒。\n", encoding="utf-8")
    return cache


def load_split(cache, split):
    return {key: np.load(Path(cache) / f"{split}_{key}.npy", mmap_mode="r", allow_pickle=False)
            for key in ["features", "target", "base", "site", "age"]}
