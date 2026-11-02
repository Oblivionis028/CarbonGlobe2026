"""Full-site, paired initial-anchor and chronological V2 experiments.

Original data and previously frozen releases are read-only. All fitted statistics,
checkpoints and reports belong to a new experiment directory.
"""
from __future__ import annotations

import copy
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from .core import AGES, PROJECT, SCALE, SCENARIOS, metric, now, read_json, sha256, source_fingerprint, write_json
from .data import zip_memmap
from .fullcg_data import Moments, open_stream, site_blocks
from .v2 import TemporalGRU, matched_loss, normalize_initial
from .v2_workflow import atomic_save

ARMS = ("anchored", "unanchored")
PROTOCOLS = {"history40": (0, 40), "early20": (0, 20)}
LABELS = {"anchored": "保留初态相加", "unanchored": "取消初态相加"}


class AnchorGRU(TemporalGRU):
    """Same parameters and inputs as S3; only the additive output base varies."""

    def forward(self, climate, initial_z, initial_scaled, initial_age, arm="anchored"):
        if arm not in ARMS:
            raise ValueError("Unknown initial-anchor arm")
        b, years, months, features = climate.shape
        if months != 12 or features != 136 or not 1 <= years <= 40:
            raise ValueError("Expected 1-40 years of actual monthly forcing")
        monthly, _ = self.monthly(climate.reshape(b * years, months, features))
        annual = monthly[:, -1].reshape(b, years, -1)
        h = torch.tanh(self.initial(torch.cat([
            initial_z, torch.log1p(initial_age)[:, None] / np.log(501.)], -1)))
        outputs = []
        for year in range(years):
            age = ((initial_age + year) / 500.)[:, None]
            fraction = torch.full_like(age, (year + 1.) / 40.)
            feedback = torch.zeros_like(initial_scaled)
            inputs = torch.cat([annual[:, year], initial_z, age, fraction, feedback], -1)
            h = self.annual(inputs, h)
            estimate = self.head(h).float()
            outputs.append(initial_scaled.float() + estimate if arm == "anchored" else estimate)
        return torch.stack(outputs, 1)


def window_block(data, positions, stats, start, years):
    """State year `start` is allowed input; later states are supervision only."""
    if start < 0 or years < 1 or start + years > 40:
        raise ValueError("Invalid chronological window")
    positions = np.asarray(positions, dtype=np.int64)
    ids = data["ids"][positions]
    climate = np.array(data["x"][ids, start:start + years], dtype="float32")
    climate -= stats["x_mean"]
    climate /= stats["x_std"] + 1e-10
    annual = np.array(data["y"][positions, :, start:start + years + 1], dtype="float32")
    initial, base = normalize_initial(annual[:, :, 0].reshape(-1, 7), stats)
    return {
        "climate": climate, "initial": initial, "base": base,
        "truth": (annual[:, :, 1:, :2].reshape(-1, years, 2) / SCALE).astype("float32"),
        "age": np.tile(AGES + start, len(positions)).astype("float32"),
    }


def tensor_block(data, positions, stats, start, years, device):
    return {k: torch.as_tensor(v, device=device) for k, v in window_block(data, positions, stats, start, years).items()}


def endpoint(pred, truth, ages):
    projected = np.maximum(pred, 0.)
    d = (projected.astype("float64") - truth) * SCALE
    return {
        "raw": metric(pred, truth, ages), "nonnegative": metric(projected, truth, ages),
        "rmse_physical": np.sqrt((d * d).mean(0)).tolist(),
        "mae_physical": np.abs(d).mean(0).tolist(),
        "raw_negative_fraction": (pred < 0).mean(0).tolist(),
        "final_zero_fraction": (projected == 0).mean(0).tolist(),
    }


@torch.inference_mode()
def evaluate(model, arm, data, stats, cfg, start, years):
    model.eval()
    n = len(data["ids"])
    prediction = np.empty((n * 15, years, 2), dtype="float32")
    truth = np.empty_like(prediction)
    for offset in range(0, n, cfg["evaluation_site_block"]):
        positions = np.arange(offset, min(n, offset + cfg["evaluation_site_block"]))
        block = tensor_block(data, positions, stats, start, years, cfg["device"])
        for row in range(0, len(block["base"]), cfg["validation_batch_size"]):
            rows = torch.arange(row, min(len(block["base"]), row + cfg["validation_batch_size"]), device=cfg["device"])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp_bfloat16"]):
                values = model(block["climate"][rows // 15], block["initial"][rows], block["base"][rows], block["age"][rows], arm)
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite evaluation prediction")
            prediction[offset * 15 + row:offset * 15 + row + len(rows)] = values.float().cpu().numpy()
        truth[offset * 15:(offset + len(positions)) * 15] = block["truth"].cpu().numpy()
        del block, values, rows
    ages = np.tile(AGES + start, n)
    horizons = sorted({1, 10, years, *([20, 30] if years == 40 else [])})
    scores = {str(t): endpoint(prediction[:, t - 1], truth[:, t - 1], ages) for t in horizons if t <= years}
    return prediction, {"endpoint": scores[str(years)], "year_scores": scores, "start_state_year": start, "horizon_years": years}


def log(run, message):
    message = f"[{now()}] {message}"
    print(message, flush=True)
    with (run / "run.md").open("a", encoding="utf-8") as f:
        f.write(message + "\n\n")


def progress(run, state, **values):
    write_json(run / "progress.json", {"updated_at": now(), "pid": os.getpid(), "status": state, **values})


def preservation(cfg):
    root = Path(cfg["artifact_dir"])
    paths = []
    for name in ["V1.0.1_LightGBM_nonnegative_20261025", "CG52814_five_candidates_20261026_142645"]:
        release = root / "releases" / name
        manifest = read_json(release / "manifest.json")
        for relative, expected in manifest["files"].items():
            path = release / relative
            actual = sha256(path)
            if actual != expected:
                raise ValueError("Existing release manifest mismatch: " + str(path))
            paths.append((str(path), actual))
    for directory in ["20261026_004542_469474_v2_paired_gru_full", "20261026_101258_559556_v2_cg_52814"]:
        for name in ["best_direct.pt", "best_recursive.pt", "normalization.npz", "metrics.json"]:
            path = root / "runs" / directory / name
            paths.append((str(path), sha256(path)))
    return dict(paths)


def source_metadata(cfg):
    fp, records = source_fingerprint(cfg)
    extras = {}
    for path in [Path(cfg["data_dir"]) / "test.csv", *sorted(Path(cfg["test_dir"]).glob("*"))]:
        if not path.is_file():
            continue
        s = path.stat()
        extras[str(path)] = {"size": s.st_size, "mtime_ns": s.st_mtime_ns}
        if path.suffix in {".csv", ".md"}:
            extras[str(path)]["sha256"] = sha256(path)
    return {"historical_fingerprint": fp, "historical_records": records, "extra_sources": extras}


def prepare_stats(cfg, suite, cache):
    metadata = read_json(cache / "metadata.json")
    expected_counts = {"train": 52814, "val": 338, "holdout": 1000}
    ids = {}
    for split, n in expected_counts.items():
        path = cache / f"{split}_ids.npy"
        if sha256(path) != metadata["sha256"][path.name]:
            raise ValueError("Cached site IDs have changed")
        ids[split] = np.load(path, mmap_mode="r")
        if len(ids[split]) != n or len(np.unique(ids[split])) != n:
            raise ValueError("Unexpected site counts")
    if len(np.unique(np.concatenate(list(ids.values())))) != 54152:
        raise ValueError("Site partition overlap or missing sites")
    for name in ["train_y.npy", "val_y.npy", "holdout_y.npy", "stats.npz"]:
        if sha256(cache / name) != metadata["sha256"][name]:
            raise ValueError("Existing derived cache changed: " + name)
    stats_dir = suite / "normalization"
    stats_dir.mkdir(exist_ok=True)
    full = stats_dir / "history40.npz"
    if not full.exists():
        shutil.copy2(cache / "stats.npz", full)
    elif sha256(full) != sha256(cache / "stats.npz"):
        raise ValueError("Full-history normalization differs")
    early = stats_dir / "early20.npz"
    details = {"cache_identity_hash": metadata["identity_hash"], "training_sites": 52814,
               "historical_check_previously_inspected": True, "full_stats": "Existing train-only 40-year statistics",
               "early_stats": "Train sites only; forcing indices [0,20), label state indices [0,21). No late labels or forcing used.",
               "early_forcing_values_per_channel": 52814 * 20 * 12,
               "early_state_values_per_target": 52814 * 15 * 21}
    marker = stats_dir / "protocol.json"
    if early.exists() and marker.exists():
        old = read_json(marker)
        if old["cache_identity_hash"] != metadata["identity_hash"] or sha256(early) != old["early_sha256"]:
            raise ValueError("Chronological statistics identity differs")
        return
    data = open_stream(cfg, cache, "train")
    xm, ym = Moments(136), Moments(7)
    then = time.perf_counter()
    for start in range(0, len(data["ids"]), cfg["normalization_site_block"]):
        positions = slice(start, min(len(data["ids"]), start + cfg["normalization_site_block"]))
        xm.add(data["x"][data["ids"][positions], :20])
        ym.add(data["y"][positions, :, :21])
        if time.perf_counter() - then >= 20:
            progress(suite, "preparing_statistics", seen_sites=positions.stop, total_sites=52814)
            print(f"Early-only normalization: {positions.stop:,}/52,814 sites", flush=True)
            then = time.perf_counter()
    if xm.n != details["early_forcing_values_per_channel"] or ym.n != details["early_state_values_per_target"]:
        raise ValueError("Chronological statistics counted unexpected years")
    xmean, xstd = xm.arrays()
    ymean, ystd = ym.arrays()
    np.savez(early, x_mean=xmean, x_std=xstd, y_mean=ymean, y_std=ystd)
    details.update(early_sha256=sha256(early), full_sha256=sha256(full), created_at=now())
    write_json(marker, details)


def save_checkpoint(run, models, optimizers, best, stale, history, epoch, block_index, offset, sums, seen, identity):
    atomic_save(run / "last.pt", {
        "models": {k: v.state_dict() for k, v in models.items()},
        "optimizers": {k: v.state_dict() for k, v in optimizers.items()},
        "best": best, "stale": stale, "history": history, "epoch": epoch,
        "block_index": block_index, "offset": offset, "sums": sums, "seen": seen,
        "identity": identity, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
    })


@torch.inference_mode()
def future_predict(models, stats, cfg, run):
    summaries = {arm: {} for arm in ARMS}
    for model in models.values():
        model.eval()
    predictions = {arm: np.lib.format.open_memmap(run / f"{arm}_future_raw_scaled.npy", mode="w+", dtype="float32", shape=(185130, 2)) for arm in ARMS}
    for scenario_index, scenario in enumerate(SCENARIOS):
        path = Path(cfg["test_dir"]) / f"test_{scenario}.npz"
        forcing, initial = zip_memmap(path, "test_x.npy"), zip_memmap(path, "test_y0.npy")
        if forcing.shape != (6171, 40, 12, 136) or initial.shape != (6171, 15, 7):
            raise ValueError("Unexpected future input shape")
        for start in range(0, 6171, cfg["evaluation_site_block"]):
            stop = min(6171, start + cfg["evaluation_site_block"])
            climate = np.array(forcing[start:stop], dtype="float32")
            climate -= stats["x_mean"]
            climate /= stats["x_std"] + 1e-10
            z, base = normalize_initial(np.array(initial[start:stop]).reshape(-1, 7), stats)
            values = {"climate": torch.as_tensor(climate, device=cfg["device"]),
                      "initial": torch.as_tensor(z, device=cfg["device"]),
                      "base": torch.as_tensor(base, device=cfg["device"]),
                      "age": torch.as_tensor(np.tile(AGES, stop - start).astype("float32"), device=cfg["device"])}
            for offset in range(0, len(z), cfg["validation_batch_size"]):
                rows = torch.arange(offset, min(len(z), offset + cfg["validation_batch_size"]), device=cfg["device"])
                for arm, model in models.items():
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp_bfloat16"]):
                        p = model(values["climate"][rows // 15], values["initial"][rows], values["base"][rows], values["age"][rows], arm)[:, -1]
                    if not torch.isfinite(p).all():
                        raise ValueError("Nonfinite full future prediction")
                    first = scenario_index * 92565 + start * 15 + offset
                    predictions[arm][first:first + len(rows)] = p.float().cpu().numpy()
            del values, p, rows
        for arm in ARMS:
            p = np.asarray(predictions[arm][scenario_index * 92565:(scenario_index + 1) * 92565])
            negative_initial = np.asarray(initial[:, :, 1]).reshape(-1) < 0
            zero = p[:, 1] <= 0
            summaries[arm][scenario] = {
                "records": 92565, "sites": 6171, "raw_negative_fraction": (p < 0).mean(0).tolist(),
                "final_zero_fraction": (p <= 0).mean(0).tolist(), "projected_mean_scaled": np.maximum(p, 0).mean(0).tolist(),
                "AGB_P_zero_given_negative_initial": float(zero[negative_initial].mean()),
                "AGB_P_zero_given_nonnegative_initial": float(zero[~negative_initial].mean()),
                "AGB_P_negative_initial_given_zero": float(negative_initial[zero].mean()) if zero.any() else None,
                "distribution_check_only": True, "hidden_labels_used": False,
            }
    for p in predictions.values():
        p.flush()
    return summaries


def worker(cfg, suite, job):
    run = suite / "runs" / job["name"]
    run.mkdir(parents=True, exist_ok=True)
    if (run / "metrics.json").exists():
        print("Job already complete: " + job["name"], flush=True)
        return
    started = time.perf_counter()
    cache = Path(cfg["cache"])
    torch.set_num_threads(cfg["cpu_threads"])
    torch.manual_seed(job["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
    torch.cuda.manual_seed_all(job["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    stats_path = suite / "normalization" / (job["protocol"] + ".npz")
    stats = dict(np.load(stats_path, allow_pickle=False))
    shutil.copy2(stats_path, run / "normalization.npz")
    start, years = PROTOCOLS[job["protocol"]]
    details = {
        "created_at": now(), **job, "train_sites": 52814, "validation_sites": 338, "historical_check_sites": 1000,
        "training_trajectories_per_epoch": 792210, "training_start_state_year": start, "horizon_years": years,
        "paired_arms": list(ARMS), "same_initial_weights": True, "same_minibatch_order": True,
        "loss": "0.5 endpoint + 0.5 mean over all supervised years; raw predictions; same competition scales",
        "selection": "Training-window endpoint MSE on 338 validation sites, after endpoint projection only",
        "stop": "Both arms stale 8 epochs, or maximum 60; both continue training until shared stop",
        "late_window_used_for_checkpoint_selection": False, "test_initial_state_policy": "as_provided",
        "initial_state_semantics_confirmed": False, "initial_network_features_retained_in_both_arms": True,
        "year_fraction": "(relative year+1)/40 unchanged; 20-year runs use identical fractions in early and late windows",
        "late_initial_state": "Observed state year 20 supplied once; ages incremented by 20; no later true state used as input",
        "chronological_limitation": "20-year chronological diagnostic, not a new blind test or a 40-year future replica",
        "normalization_sha256": sha256(stats_path), "parameters_per_arm": 442498,
    }
    write_json(run / "protocol.json", details)
    identity = {"config_sha256": sha256(suite / "config.json"),
                "job": {k: job[k] for k in ["name", "protocol", "seed"]},
                "stats_sha256": sha256(stats_path)}
    base = AnchorGRU(cfg["monthly_hidden"], cfg["annual_hidden"]).to(cfg["device"])
    models = {"anchored": base, "unanchored": copy.deepcopy(base)}
    if sum(p.numel() for p in base.parameters()) != details["parameters_per_arm"]:
        raise ValueError("Unexpected parameter count")
    optimizers = {arm: torch.optim.AdamW(m.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]) for arm, m in models.items()}
    data, validation = open_stream(cfg, cache, "train"), open_stream(cfg, cache, "val")
    history, best, stale = [], {}, {arm: 0 for arm in ARMS}
    first_epoch, first_block, first_offset, seen = 1, 0, 0, 0
    sums = {arm: 0. for arm in ARMS}
    if (run / "last.pt").exists():
        previous = torch.load(run / "last.pt", map_location=cfg["device"], weights_only=True)
        if previous["identity"] != identity:
            raise ValueError("Resume identity changed")
        for arm in ARMS:
            models[arm].load_state_dict(previous["models"][arm])
            optimizers[arm].load_state_dict(previous["optimizers"][arm])
        history, best, stale = previous["history"], previous["best"], previous["stale"]
        first_epoch, first_block, first_offset, seen = (previous[k] for k in ["epoch", "block_index", "offset", "seen"])
        sums = previous["sums"]
        torch.set_rng_state(previous["torch_rng"].cpu())
        torch.cuda.set_rng_state(previous["cuda_rng"].cpu())
        if all(v >= cfg["patience"] for v in stale.values()):
            first_epoch = cfg["epochs"] + 1
        log(run, f"Resuming epoch {first_epoch}, block {first_block}, minibatch offset {first_offset}")
    torch.cuda.reset_peak_memory_stats()
    count = len(data["ids"]) * 15
    if count != 792210:
        raise ValueError("Training scope reduced unexpectedly")
    log(run, f"Full-site pair: {job['protocol']}, seed={job['seed']}, 52,814 sites, 792,210 trajectories/epoch, {years} years")
    try:
        for epoch in range(first_epoch, cfg["epochs"] + 1):
            epoch_start = time.perf_counter()
            report_at, save_at = epoch_start, epoch_start
            resumed_epoch = epoch == first_epoch and (first_block > 0 or first_offset > 0)
            if not resumed_epoch:
                sums, seen = {arm: 0. for arm in ARMS}, 0
            starting_seen = seen
            for model in models.values():
                model.train()
            for block_index, positions in enumerate(site_blocks(len(data["ids"]), cfg["training_site_block"], job["seed"], epoch)):
                if resumed_epoch and block_index < first_block:
                    continue
                block = tensor_block(data, positions, stats, start, years, cfg["device"])
                order = np.random.default_rng(np.random.SeedSequence([job["seed"], epoch, block_index])).permutation(len(positions) * 15)
                begin = first_offset if resumed_epoch and block_index == first_block else 0
                for offset in range(begin, len(order), cfg["batch_size"]):
                    rows = torch.as_tensor(order[offset:offset + cfg["batch_size"]], device=cfg["device"])
                    climate = block["climate"][rows // 15]
                    for arm, model in models.items():
                        optimizers[arm].zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp_bfloat16"]):
                            p = model(climate, block["initial"][rows], block["base"][rows], block["age"][rows], arm)
                            loss = matched_loss(p, block["truth"][rows], cfg["endpoint_loss_weight"])
                        if not torch.isfinite(loss):
                            raise ValueError("Nonfinite loss")
                        loss.backward()
                        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        if not torch.isfinite(norm):
                            raise ValueError("Nonfinite gradient")
                        optimizers[arm].step()
                        sums[arm] += float(loss.detach()) * len(rows)
                    seen += len(rows)
                    if time.perf_counter() - report_at >= 25:
                        estimate = (time.perf_counter() - epoch_start) * count / max(seen - starting_seen, 1)
                        progress(run, "training", epoch=epoch, seen=seen, total=count, best=best, estimated_epoch_seconds=estimate)
                        log(run, f"Epoch {epoch}: {seen:,}/{count:,}; estimated epoch {estimate / 60:.1f} min")
                        report_at = time.perf_counter()
                    if time.perf_counter() - save_at >= cfg["checkpoint_interval_seconds"]:
                        next_block, next_offset = block_index, offset + len(rows)
                        if next_offset >= len(order):
                            next_block, next_offset = block_index + 1, 0
                        save_checkpoint(run, models, optimizers, best, stale, history, epoch, next_block, next_offset, sums, seen, identity)
                        save_at = time.perf_counter()
                del block, rows, climate, p, loss
            if seen != count:
                raise ValueError(f"Incomplete full-site epoch: {seen} / {count}")
            row = {"epoch": epoch, "training_loss": {k: v / count for k, v in sums.items()}}
            for arm, model in models.items():
                prediction, scores = evaluate(model, arm, validation, stats, cfg, start, years)
                score = scores["endpoint"]["nonnegative"]["score"]
                row[arm] = scores
                if arm not in best or score < best[arm]["score"] - cfg["min_delta"]:
                    best[arm], stale[arm] = {"score": score, "epoch": epoch}, 0
                    atomic_save(run / f"best_{arm}.pt", {"state_dict": model.state_dict(), "arm": arm,
                        "monthly_hidden": cfg["monthly_hidden"], "annual_hidden": cfg["annual_hidden"],
                        "horizon_years": years, "seed": job["seed"], "initial_network_features_retained": True})
                    np.save(run / f"{arm}_validation_trajectory.npy", prediction, allow_pickle=False)
                else:
                    stale[arm] += 1
                for group in optimizers[arm].param_groups:
                    group["lr"] *= cfg["lr_decay"]
            row["seconds"] = time.perf_counter() - epoch_start
            history.append(row)
            write_json(run / "history.json", history)
            log(run, f"Epoch {epoch} complete ({row['seconds'] / 60:.1f} min): " + "; ".join(f"{arm}={row[arm]['endpoint']['nonnegative']['score']:.8f}" for arm in ARMS))
            save_checkpoint(run, models, optimizers, best, stale, history, epoch + 1, 0, 0, {k: 0. for k in ARMS}, 0, identity)
            progress(run, "training", epoch=epoch, seen=count, total=count, best=best)
            if all(v >= cfg["patience"] for v in stale.values()):
                log(run, "Both arms reached shared early stopping.")
                break
        progress(run, "final_evaluation", best=best)
        held = open_stream(cfg, cache, "holdout")
        results = {}
        for arm, model in models.items():
            model.load_state_dict(torch.load(run / f"best_{arm}.pt", map_location=cfg["device"], weights_only=True)["state_dict"])
            prediction, scores = evaluate(model, arm, validation, stats, cfg, start, years)
            np.testing.assert_allclose(prediction, np.load(run / f"{arm}_validation_trajectory.npy", mmap_mode="r"), rtol=1e-5, atol=1e-6)
            hold_prediction, hold_scores = evaluate(model, arm, held, stats, cfg, start, years)
            np.save(run / f"{arm}_historical_check_trajectory.npy", hold_prediction, allow_pickle=False)
            item = {"validation": scores, "historical_check": hold_scores, "best_epoch": best[arm]["epoch"], "reload_verified": True,
                    "model_sha256": sha256(run / f"best_{arm}.pt")}
            if job["protocol"] == "early20":
                late_val, late_scores = evaluate(model, arm, validation, stats, cfg, 20, 20)
                late_hold, late_hold_scores = evaluate(model, arm, held, stats, cfg, 20, 20)
                np.save(run / f"{arm}_late_validation_trajectory.npy", late_val, allow_pickle=False)
                np.save(run / f"{arm}_late_historical_check_trajectory.npy", late_hold, allow_pickle=False)
                item.update(late_validation=late_scores, late_historical_check=late_hold_scores)
            results[arm] = item
        if job["protocol"] == "history40":
            future = future_predict(models, stats, cfg, run)
            for arm in ARMS:
                results[arm]["future"] = future[arm]
        value = {"finished_at": now(), "job": job, "epochs_run": len(history), "results": results,
                 "elapsed_seconds_this_process": time.perf_counter() - started,
                 "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
                 "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
                 "source_initial_semantics_confirmed": False, "uploaded": False}
        write_json(run / "metrics.json", value)
        progress(run, "complete", best=best, epochs_run=len(history))
        log(run, "Pair complete: best models reloaded, all evaluation windows saved.")
    except Exception as e:
        (run / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        progress(run, "failed", error=str(e), best=best)
        raise


def snapshot(cfg, suite):
    root = suite / "source_snapshot"
    paths = [*sorted((PROJECT / "src/carbonglobe").glob("*.py")),
             PROJECT / "scripts/run_v2_closeout.py", PROJECT / "configs/v2_closeout_full.json",
             PROJECT / "tests/test_v2_closeout.py", PROJECT / "docs/v2_closeout_protocol_2026-10-27.md",
             PROJECT / "pyproject.toml", PROJECT / "uv.lock"]
    hashes = {}
    for path in paths:
        relative = path.relative_to(PROJECT)
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256(path)
    write_json(suite / "source_sha256.json", hashes)
    try:
        process = subprocess.run(["git", "-C", str(PROJECT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        commit = process.stdout.strip() if process.returncode == 0 else None
    except OSError:
        commit = None
    write_json(suite / "source_version.json", {"git_head_at_launch": commit, "source_sha256": hashes,
        "snapshot_is_authoritative_for_this_run": True, "new_code_may_not_yet_be_committed": True})


def publish(suite, output, journal):
    current = journal.get("current_job")
    detail = {}
    if current and (suite / "runs" / current / "progress.json").exists():
        detail = read_json(suite / "runs" / current / "progress.json")
    public = {**journal, "updated_at": now(), "current_progress": detail}
    write_json(output / "任务状态.json", public)
    lines = ["# V2全量收尾实验进度", "", f"更新时间：{now()}。", "",
             f"状态：{journal['status']}。训练范围固定为52,814站点，每轮792,210条轨迹；另保留338验证站点和1,000历史检查站点。", "",
             "共6组配对训练、12个模型：初态相加/取消相加 × 40年/20年 × 3个随机起点。训练顺序运行，可从断点恢复。", "",
             "| 任务 | 时间范围 | 随机起点 | 状态 |", "|---|---|---:|---|"]
    for job in journal["jobs"]:
        lines.append(f"| {job['name']} | {'完整40年' if job['protocol'] == 'history40' else '前20年训练，后20年另检验'} | {job['seed']} | {job['status']} |")
    if detail:
        lines += ["", f"当前任务：{current}。第{detail.get('epoch', '—')}轮，本轮已完成{detail.get('seen', 0):,}/792,210条轨迹。", ""]
        for arm, best in detail.get("best", {}).items():
            lines += [f"{LABELS[arm]}：最佳训练窗口验证MSE {best['score']:.8f}，第{best['epoch']}轮。", ""]
        if detail.get("estimated_epoch_seconds"):
            lines += [f"按本轮已处理数据估计，每轮约{detail['estimated_epoch_seconds'] / 60:.1f}分钟；实际停止轮次待定。", ""]
    if journal.get("error"):
        lines += ["异常：" + journal["error"], ""]
    lines += [f"实验目录：{suite}。", "", "测试初态仍按提供原值输入，其含义尚未确认。未来输出分布不是未来准确率。本任务不上传数据或自动提交Kaggle。", ""]
    target = output / "训练进度.md"
    temp = target.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(target)


def aggregate(suite, journal):
    rows, stability = [], {}
    for job in journal["jobs"]:
        result = read_json(suite / "runs" / job["name"] / "metrics.json")
        for arm, r in result["results"].items():
            row = {"job": job["name"], "protocol": job["protocol"], "seed": job["seed"], "arm": arm,
                   "best_epoch": r["best_epoch"], "epochs_run": result["epochs_run"],
                   "validation_MSE": r["validation"]["endpoint"]["nonnegative"]["score"],
                   "historical_check_MSE": r["historical_check"]["endpoint"]["nonnegative"]["score"],
                   "validation_RMSE_physical": r["validation"]["endpoint"]["rmse_physical"],
                   "historical_check_RMSE_physical": r["historical_check"]["endpoint"]["rmse_physical"]}
            if "late_historical_check" in r:
                row.update(late_validation_MSE=r["late_validation"]["endpoint"]["nonnegative"]["score"],
                           late_historical_check_MSE=r["late_historical_check"]["endpoint"]["nonnegative"]["score"])
            if "future" in r:
                row["future"] = r["future"]
            rows.append(row)
    for protocol in PROTOCOLS:
        selected = [r for r in rows if r["protocol"] == protocol]
        group = {}
        for arm in ARMS:
            part = sorted([r for r in selected if r["arm"] == arm], key=lambda r: r["seed"])
            if len(part) != 3:
                raise ValueError("Expected three full-site repetitions per arm/protocol")
            fields = ["validation_MSE", "historical_check_MSE"] + (["late_validation_MSE", "late_historical_check_MSE"] if protocol == "early20" else [])
            group[arm] = {field: {"mean": float(np.mean([r[field] for r in part])),
                                   "sample_std": float(np.std([r[field] for r in part], ddof=1)),
                                   "values": [r[field] for r in part]} for field in fields}
        a = sorted([r for r in selected if r["arm"] == "anchored"], key=lambda r: r["seed"])
        b = sorted([r for r in selected if r["arm"] == "unanchored"], key=lambda r: r["seed"])
        fields = ["validation_MSE", "historical_check_MSE"] + (["late_validation_MSE", "late_historical_check_MSE"] if protocol == "early20" else [])
        group["paired_unanchored_minus_anchored"] = {field: {"values": [v[field] - u[field] for u, v in zip(a, b)],
            "mean": float(np.mean([v[field] - u[field] for u, v in zip(a, b)]))} for field in fields}
        stability[protocol] = group
    return {"finished_at": now(), "rows": rows, "stability": stability,
            "score_definition": "MSE, two competition scales, final nonnegative projection; lower is better",
            "public_scores": {"old_V1": .275, "S1": .277, "S2": .186, "S3": .171, "S4": .172, "S5": .184},
            "new_models_submitted": False, "hidden_labels_used": False,
            "initial_semantics_confirmed": False, "historical_check_previously_inspected": True}


def final_report(suite, output, journal, archive):
    result = aggregate(suite, journal)
    write_json(output / "完整实验结果.json", result)
    lines = ["# V2全量收尾实验报告", "", f"完成时间：{now()}。", "",
             "全部训练均使用52,814个站点、15个初始林龄。338验证站点用于训练窗口内选模型；1,000历史检查站点没有进入本轮训练，但此前已经查看。", "",
             "12个模型来自两种初态相加方式、两种训练时间长度和3个随机起点。两组均保留相同的七项初态网络输入，只改变初态是否直接加到输出；取消相加不等于已解决初态编码疑问。", "",
             "## 完整40年实验", "", "| 随机起点 | 方案 | 最佳轮次 | 历史验证MSE | 历史检查MSE |", "|---:|---|---:|---:|---:|"]
    for r in result["rows"]:
        if r["protocol"] == "history40":
            lines.append(f"| {r['seed']} | {LABELS[r['arm']]} | {r['best_epoch']} | {r['validation_MSE']:.8f} | {r['historical_check_MSE']:.8f} |")
    lines += ["", "## 跨时期检验", "", "只用前20年环境和第0-20年标签训练、拟合统计。最佳轮次由前20年的338站点验证决定；训练完成后才评价后20年。后20年只提供第20年真实状态一次作为初态，之后不输入真实生态状态。年龄相应加20。", "",
              "| 随机起点 | 方案 | 前期历史检查MSE | 后期历史检查MSE |", "|---:|---|---:|---:|"]
    for r in result["rows"]:
        if r["protocol"] == "early20":
            lines.append(f"| {r['seed']} | {LABELS[r['arm']]} | {r['historical_check_MSE']:.8f} | {r['late_historical_check_MSE']:.8f} |")
    lines += ["", "这是相同预测长度下的跨时期诊断，也包含初态与林龄变化，不等同于比赛40年未来任务，更不能单独归因于气候。此前全历史实验已经查看后期数据，因此本轮不是全新未见数据的研究盲测；但本轮半段模型及其统计量没有拟合后期数据。", "",
              "## 三次重复是否一致", "", "| 设置 | 方案 | 验证MSE均值 ± 样本标准差 | 历史检查MSE均值 ± 样本标准差 |", "|---|---|---:|---:|"]
    for protocol in PROTOCOLS:
        for arm in ARMS:
            g = result["stability"][protocol][arm]
            v, h = g["validation_MSE"], g["historical_check_MSE"]
            lines.append(f"| {protocol} | {LABELS[arm]} | {v['mean']:.8f} ± {v['sample_std']:.8f} | {h['mean']:.8f} ± {h['sample_std']:.8f} |")
    chosen = min(ARMS, key=lambda a: result["stability"]["history40"][a]["validation_MSE"]["mean"])
    differences = result["stability"]["history40"]["paired_unanchored_minus_anchored"]["validation_MSE"]["values"]
    consistent = all(v < 0 for v in differences) or all(v > 0 for v in differences)
    lines += ["", f"按预先约定的历史验证均值，较低方案为“{LABELS[chosen]}”。三次配对的差值方向{'一致' if consistent else '不完全一致'}。只有3次训练，不据此宣称具有普遍统计优势。", "",
              "这项本地选择不替代比赛评分；已提交模型中S3仍是当前公开榜最佳对照（显示0.171），新模型没有自动提交。", "",
              "## 未来输出检查", "", "完整40年模型分别对两种情景全部6,171站点×15林龄推理，保存原始比赛尺度预测，并记录最终截负比例及其与负初始生物量的关系。这些是输出分布检查，不是未来误差或排行榜成绩。20年训练模型不作为40年竞赛候选生成未来文件。", "",
              "## V2收尾与V3判断", "", "初态相加对照、严格重新训练的跨时期检验、3次重复及本地归档均已执行。测试初态的官方转换含义仍未确认，属于外部资料限制，不能写成已经解决。可以据本报告决定V3的具体问题，但不能把更换架构视为自动修复数值表示。", "",
              "本轮没有实现七变量V2、LSTM或Transformer，也没有开展额外参数搜索。这些不是本次收尾实验的必要内容。", "",
              "## 保存位置", "", f"实验：{suite}", "", f"本地归档：{archive}", "", "每组有配置、最佳模型、归一化统计、逐年预测、训练历史、断点与重载校验。原始数据及旧封存文件在前后核验。源代码快照与SHA-256保留，未上传数据或执行Kaggle提交。", ""]
    (output / "完整实验报告.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def archive_suite(cfg, suite, output, journal):
    archive = Path(cfg["artifact_dir"]) / "releases" / (suite.name + "_archive")
    archive.mkdir(parents=True, exist_ok=True)
    source = archive / "source_snapshot"
    shutil.copytree(suite / "source_snapshot", source, dirs_exist_ok=True)
    for path in [suite / "config.json", suite / "plan.json", suite / "source_sha256.json", suite / "source_version.json", suite / "originals_before.json", suite / "originals_after.json"]:
        shutil.copy2(path, archive / path.name)
    shutil.copytree(suite / "normalization", archive / "normalization", dirs_exist_ok=True)
    for job in journal["jobs"]:
        run = suite / "runs" / job["name"]
        target = archive / "models" / job["name"]
        target.mkdir(parents=True, exist_ok=True)
        for path in run.iterdir():
            if path.is_file() and (path.suffix in {".json", ".md", ".npz"} or path.name.startswith("best_")):
                shutil.copy2(path, target / path.name)
    result = final_report(suite, output, journal, archive)
    for name in ["完整实验结果.json", "完整实验报告.md"]:
        shutil.copy2(output / name, archive / name)
    write_json(archive / "manifest.json", {"created_at": now(), "scope": "12 new full-site models, source/config/statistics/reports. Large raw sources and old models referenced, not copied.",
        "files": {p.relative_to(archive).as_posix(): sha256(p) for p in sorted(archive.rglob("*")) if p.is_file() and p.name != "manifest.json"},
        "raw_prediction_location": str(suite / "runs"), "uploaded": False})
    write_json(output / "版本保存记录.json", {"archive": str(archive), "manifest_sha256": sha256(archive / "manifest.json"),
        "source_snapshot": str(suite / "source_snapshot"), "new_model_count": 12, "old_releases_unchanged": True, "uploaded": False})
    doc = PROJECT / "docs" / "v2_closeout_results_2026-10-27.md"
    shutil.copy2(output / "完整实验报告.md", doc)
    return result


def notify(text):
    """User previously requested a training-completion reminder; no external messages."""
    if os.name == "nt":
        try:
            command = ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command",
                "Add-Type -AssemblyName PresentationFramework; [System.Windows.MessageBox]::Show('" + text.replace("'", "''") + "','CarbonGlobe V2训练通知') | Out-Null"]
            subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


def supervise(cfg, suite, output):
    suite, output = Path(suite), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    journal = read_json(suite / "plan.json")
    journal.update(status="preparing", supervisor_pid=os.getpid(), started_at=journal.get("started_at", now()))
    awake = False
    lock = suite / "supervisor.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError("Supervisor lock exists. Check the recorded PID before removing a stale lock or starting another trainer.")
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        if os.name == "nt":
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        if not (suite / "source_sha256.json").exists():
            snapshot(cfg, suite)
        if not (suite / "originals_before.json").exists():
            write_json(suite / "originals_before.json", {"sources": source_metadata(cfg), "preserved": preservation(cfg), "checked_at": now()})
        publish(suite, output, journal)
        prepare_stats(cfg, suite, Path(cfg["cache"]))
        for job in journal["jobs"]:
            run = suite / "runs" / job["name"]
            if (run / "metrics.json").exists():
                job["status"] = "complete"
                continue
            for relative, digest in read_json(suite / "source_sha256.json").items():
                if sha256(PROJECT / relative) != digest:
                    raise ValueError("Training source changed since snapshot: " + relative)
            journal["current_job"], journal["status"] = job["name"], "training"
            job.update(status="running", started_at=now())
            log_path = output / (job["name"] + "_console.log")
            command = [sys.executable, "-u", str(PROJECT / "scripts/run_v2_closeout.py"), "worker", "--suite", str(suite), "--job", job["name"], "--outputs", str(output)]
            with log_path.open("a", encoding="utf-8") as f:
                child = subprocess.Popen(command, cwd=PROJECT, stdout=f, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                job["pid"] = child.pid
                write_json(suite / "plan.json", journal)
                while child.poll() is None:
                    publish(suite, output, journal)
                    time.sleep(5)
            job.update(status="complete" if child.returncode == 0 else "failed", returncode=child.returncode, finished_at=now())
            write_json(suite / "plan.json", journal)
            if child.returncode != 0:
                raise RuntimeError(f"Job {job['name']} failed; see {log_path}")
            gc.collect()
        journal["status"] = "archiving"
        publish(suite, output, journal)
        before = read_json(suite / "originals_before.json")
        after_sources = source_metadata(cfg)
        if before["sources"] != after_sources:
            raise ValueError("Original source metadata changed during experiments")
        for path, digest in before["preserved"].items():
            if sha256(path) != digest:
                raise ValueError("Existing frozen model changed: " + path)
        write_json(suite / "originals_after.json", {"sources": after_sources, "preserved_sha256_verified": True, "source_metadata_unchanged": True, "checked_at": now()})
        archive_suite(cfg, suite, output, journal)
        journal.update(status="complete", finished_at=now(), current_job=None)
        write_json(suite / "plan.json", journal)
        publish(suite, output, journal)
        notify("V2全量收尾实验已完成：12个模型、跨时期检验和版本归档。请查看完整实验报告。")
    except Exception as e:
        journal.update(status="failed", error=str(e), updated_at=now())
        write_json(suite / "plan.json", journal)
        (output / "任务异常.txt").write_text(traceback.format_exc(), encoding="utf-8")
        publish(suite, output, journal)
        notify("V2全量收尾实验出现异常，已保存日志和已有断点，请检查任务状态。")
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.unlink(missing_ok=True)
