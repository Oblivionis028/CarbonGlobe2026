from __future__ import annotations

from pathlib import Path
import random
import time

import numpy as np

from .core import FEATURE_VERSION, N_FEATURES, SCALE, log, metric, new_run, now, read_json, sha256, write_json
from .data import load_split, prepare


def normalizer(x, climate_std=None):
    mean = np.mean(x, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(x, axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-8] = 1.0
    if climate_std is not None:
        climate_std = np.asarray(climate_std, dtype=np.float32)
        if climate_std.shape != (136,) or not np.isfinite(climate_std).all() or np.any(climate_std <= 0):
            raise ValueError("Expected 136 positive finite training driver scales")
        std[:408] = np.tile(climate_std, 3)
    return mean, std


def training_monthly_driver_std(config):
    """Pool monthly variation on official training sites; never fit on future/validation sites."""
    root = Path(config["data_dir"])
    ids = np.loadtxt(root / "train.csv", dtype=np.int64, ndmin=1)
    x = np.load(root / "data_global/glob_X_fea.npy", mmap_mode="r", allow_pickle=False)
    count, mean, m2 = 0, np.zeros(136, np.float64), np.zeros(136, np.float64)
    for start in range(0, len(ids), int(config["site_chunk"])):
        batch = np.asarray(x[ids[start:start + int(config["site_chunk"])]], dtype=np.float64).reshape(-1, 136)
        if not np.isfinite(batch).all():
            raise ValueError("Nonfinite training drivers")
        n = len(batch)
        current_mean = batch.mean(0)
        current_m2 = np.square(batch - current_mean).sum(0)
        delta = current_mean - mean
        total = count + n
        m2 += current_m2 + delta * delta * (count * n / total)
        mean += delta * (n / total)
        count = total
    std = np.sqrt(m2 / count).astype(np.float32)
    std[std < 1e-8] = 1.0
    return std


def transform(x, mean, std, clip=None):
    values = ((np.asarray(x, dtype=np.float32) - mean) / std).astype(np.float32)
    if clip is not None:
        if float(clip) <= 0:
            raise ValueError("Feature clipping threshold must be positive")
        np.clip(values, -float(clip), float(clip), out=values)
    return values


def make_mlp(hidden, nonnegative_output=False):
    import torch
    dimensions = [N_FEATURES, *hidden, 2]
    layers = []
    for i in range(len(dimensions) - 1):
        layers.append(torch.nn.Linear(dimensions[i], dimensions[i + 1]))
        if i < len(dimensions) - 2:
            layers.append(torch.nn.SiLU())
    if nonnegative_output:
        layers.append(torch.nn.Softplus())
    return torch.nn.Sequential(*layers)


class Predictor:
    def __init__(self, run, device="cpu"):
        self.run = Path(run)
        self.meta = read_json(self.run / "model.json")
        if self.meta["feature_version"] != FEATURE_VERSION or self.meta["scale"] != SCALE.tolist():
            raise ValueError("Model feature/scaling version mismatch")
        if sha256(self.run / "normalization.npz") != self.meta["normalization_sha256"]:
            raise ValueError("Normalization content changed")
        if (self.run / "metrics.json").is_file():
            saved = read_json(self.run / "metrics.json")
            filename = "model.pt" if self.meta["kind"] == "mlp" else "model.npz"
            if sha256(self.run / filename) != saved["model_sha256"]:
                raise ValueError("Model checkpoint content changed")
        with np.load(self.run / "normalization.npz", allow_pickle=False) as z:
            self.mean, self.std = z["mean"], z["std"]
        self.kind = self.meta["kind"]
        self.clip = self.meta.get("feature_clip")
        self.uses_initial_state = self.meta.get("use_initial_state", True)
        if self.kind == "ridge":
            with np.load(self.run / "model.npz", allow_pickle=False) as z:
                self.coef, self.intercept = z["coef"], z["intercept"]
        elif self.kind == "mlp":
            import torch
            self.device = torch.device(device)
            self.model = make_mlp(self.meta["hidden_dims"], self.meta.get("nonnegative_output", False)).to(self.device)
            self.model.load_state_dict(torch.load(self.run / "model.pt", map_location=self.device, weights_only=True))
            self.model.eval()
        else:
            raise ValueError("Unknown model kind")

    def feature_values(self, features):
        if self.uses_initial_state:
            return features
        values = np.array(features, dtype=np.float32, copy=True)
        values[:, 408:415] = 0
        return values

    def predict(self, features, base, batch_size=1024):
        if features.shape != (len(base), N_FEATURES) or base.shape[1:] != (2,):
            raise ValueError("Prediction row alignment mismatch")
        features = self.feature_values(features)
        if not self.uses_initial_state:
            base = np.zeros_like(base)
        result = np.empty((len(features), 2), dtype=np.float32)
        if self.kind == "ridge":
            for start in range(0, len(features), batch_size):
                end = start + batch_size
                x = transform(features[start:end], self.mean, self.std, self.clip)
                result[start:end] = x @ self.coef + self.intercept + base[start:end]
        else:
            import torch
            with torch.inference_mode():
                for start in range(0, len(features), batch_size):
                    end = start + batch_size
                    x = transform(features[start:end], self.mean, self.std, self.clip)
                    residual = self.model(torch.from_numpy(x).to(self.device)).cpu().numpy()
                    result[start:end] = residual + base[start:end]
        if not np.isfinite(result).all():
            raise ValueError("Model produced nonfinite predictions")
        return result


def train(config, kind):
    started = time.perf_counter()
    cache = prepare(config)
    train_data, val = load_split(cache, "train"), load_split(cache, "val")
    reference_base = np.array(val["base"], copy=True)
    use_initial = config.get("use_initial_state", True)
    nonnegative = config.get("nonnegative_output", False)
    if nonnegative and (use_initial or kind != "mlp"):
        raise ValueError("Nonnegative direct outputs require an MLP with use_initial_state=false")
    if not use_initial:
        for values in [train_data, val]:
            values["features"] = np.array(values["features"], copy=True)
            values["features"][:, 408:415] = 0
            values["base"] = np.zeros_like(values["base"])
    run = new_run(config, kind)
    normalization_method = config.get("normalization_method", "summary_std")
    if normalization_method not in {"summary_std", "monthly_driver_std"}:
        raise ValueError("Unknown normalization_method")
    climate_std = training_monthly_driver_std(config) if normalization_method == "monthly_driver_std" else None
    mean, std = normalizer(train_data["features"], climate_std)
    np.savez(run / "normalization.npz", mean=mean, std=std)
    cache_meta = read_json(cache / "metadata.json")
    metadata = {"kind": kind, "feature_version": FEATURE_VERSION, "scale": SCALE.tolist(),
                "cache": str(cache), "fingerprint": cache_meta["fingerprint"], "created_at": now(),
                "train_sites": cache_meta["train_sites"], "val_sites": cache_meta["val_sites"],
                "seed": config["seed"], "normalization_fit": "training rows only",
                "normalization_method": normalization_method,
                "use_initial_state": use_initial, "nonnegative_output": nonnegative,
                "normalization_sha256": sha256(run / "normalization.npz"),
                "feature_clip": config.get("feature_clip"),
                "hidden_dims": config["hidden_dims"] if kind == "mlp" else None}
    write_json(run / "model.json", metadata)
    reference = metric(reference_base, val["target"], val["age"])
    log(run, f"训练 {len(train_data['features'])} 行；验证 {len(val['features'])} 行；站点不重叠。")
    log(run, f"输入归一化方式：{normalization_method}。")
    log(run, f"使用初始生态状态：{use_initial}；直接输出非负约束：{nonnegative}。")
    log(run, f"初始状态保持不变的本地验证分数：{reference['score']:.9f}。")
    if kind == "ridge":
        best = train_ridge(config, run, train_data, val, mean, std)
    elif kind == "mlp":
        best = train_mlp(config, run, train_data, val, mean, std)
    else:
        raise ValueError("kind must be ridge or mlp")
    # Independent reload evaluation is authoritative, not the training loop's displayed score.
    predictor = Predictor(run, device=config["device"] if kind == "mlp" else "cpu")
    prediction = predictor.predict(val["features"], val["base"])
    evaluated = metric(prediction, val["target"], val["age"])
    if not np.isclose(evaluated["score"], best, rtol=1e-4, atol=1e-7):
        raise RuntimeError(f"Reload mismatch: {best} vs {evaluated['score']}")
    model_file = run / ("model.pt" if kind == "mlp" else "model.npz")
    result = {"validation": evaluated, "persistence": reference,
              "improvement_vs_persistence": reference["score"] - evaluated["score"],
              "relative_improvement": 1 - evaluated["score"] / reference["score"],
              "model_sha256": sha256(model_file), "reload_verified": True,
              "full_official_split": metadata["train_sites"] == 3035 and metadata["val_sites"] == 338,
              "elapsed_seconds": time.perf_counter() - started, "finished_at": now()}
    write_json(run / "metrics.json", result)
    np.save(run / "validation_predictions_scaled.npy", prediction, allow_pickle=False)
    log(run, f"重载验证通过。最终本地 MSE：{evaluated['score']:.9f}；相对参照改善 {result['relative_improvement']:.2%}。")
    log(run, f"height MSE={evaluated['height_mse']:.9f}；agb MSE={evaluated['agb_mse']:.9f}。")
    log(run, "| 林龄 | 终点 MSE |\n|---|---:|\n" + "\n".join(f"| {age} | {score:.9f} |" for age, score in evaluated["by_age"].items()))
    log(run, f"模型 SHA-256：`{result['model_sha256']}`。\n\n总耗时：{result['elapsed_seconds']:.2f} 秒。此分数不是 Kaggle 分数。")
    print(f"RUN_DIR={run}", flush=True)
    return run


def train_ridge(config, run, data, val, mean, std):
    size = N_FEATURES + 1
    gram = np.zeros((size, size), np.float64)
    rhs = np.zeros((size, 2), np.float64)
    for start in range(0, len(data["features"]), 2048):
        x = transform(data["features"][start:start + 2048], mean, std, config.get("feature_clip")).astype(np.float64)
        x = np.column_stack([x, np.ones(len(x))])
        target = data["target"][start:start + 2048].astype(np.float64) - data["base"][start:start + 2048]
        gram += x.T @ x
        rhs += x.T @ target
    xv = transform(val["features"], mean, std, config.get("feature_clip"))
    best = float("inf")
    for alpha in config["ridge_alphas"]:
        penalty = np.eye(size) * float(alpha)
        penalty[-1, -1] = 0
        weights = np.linalg.solve(gram + penalty, rhs)
        pred = xv @ weights[:-1] + weights[-1] + val["base"]
        score = metric(pred, val["target"])["score"]
        log(run, f"Ridge alpha={alpha:g}，本地验证 MSE={score:.9f}。")
        if score < best:
            best = score
            np.savez(run / "model.npz", coef=weights[:-1], intercept=weights[-1], alpha=float(alpha))
    return best


def train_mlp(config, run, data, val, mean, std):
    import torch
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(int(config["cpu_threads"]))
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; run doctor first")
    device = torch.device(config["device"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
        torch.cuda.reset_peak_memory_stats()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = make_mlp(config["hidden_dims"], config.get("nonnegative_output", False)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    x = torch.from_numpy(transform(data["features"], mean, std, config.get("feature_clip")))
    residual = torch.from_numpy(np.asarray(data["target"] - data["base"], dtype=np.float32))
    xv = torch.from_numpy(transform(val["features"], mean, std, config.get("feature_clip")))
    history, best, stale = [], float("inf"), 0
    generator = torch.Generator().manual_seed(config["seed"])
    log(run, f"PyTorch {torch.__version__}；device={device}；参数量={sum(p.numel() for p in model.parameters()):,}。")
    log(run, "| Epoch | 训练残差 MSE | 验证终点 MSE | 秒 |\n|---:|---:|---:|---:|")
    for epoch in range(1, int(config["epochs"]) + 1):
        begin = time.perf_counter()
        model.train()
        permutation = torch.randperm(len(x), generator=generator)
        total = 0.0
        for indices in permutation.split(int(config["batch_size"])):
            batch, target = x[indices].to(device), residual[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(batch), target)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        model.eval()
        with torch.inference_mode():
            prediction = np.concatenate([model(part.to(device)).cpu().numpy() for part in xv.split(1024)]) + val["base"]
        score = metric(prediction, val["target"])["score"]
        elapsed = time.perf_counter() - begin
        history.append({"epoch": epoch, "train_mse": total / len(x), "val_score": score, "seconds": elapsed})
        log(run, f"| {epoch} | {total / len(x):.9f} | {score:.9f} | {elapsed:.2f} |")
        improved = score < best - float(config["min_delta"])
        if score < best:
            best = score
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, run / "model.pt")
        stale = 0 if improved else stale + 1
        write_json(run / "history.json", history)
        if stale >= int(config["patience"]):
            log(run, f"提前停止：连续 {stale} 个 epoch 未取得指定幅度改进。")
            break
    if device.type == "cuda":
        log(run, f"PyTorch 峰值已分配显存：{torch.cuda.max_memory_allocated() / 2**20:.1f} MiB；峰值保留显存：{torch.cuda.max_memory_reserved() / 2**20:.1f} MiB。不含驱动与桌面占用。")
    return best


def evaluate(config, run):
    cache = prepare(config)
    meta = read_json(Path(run) / "model.json")
    if read_json(cache / "metadata.json")["fingerprint"] != meta["fingerprint"]:
        raise ValueError("Model was trained on a different data/cache version")
    val = load_split(cache, "val")
    predictor = Predictor(run, device=config["device"] if meta["kind"] == "mlp" else "cpu")
    result = metric(predictor.predict(val["features"], val["base"]), val["target"], val["age"])
    write_json(Path(run) / "reevaluation.json", result)
    return result
