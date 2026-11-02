from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import sys
import time

from .core import load_config, now, write_json


def doctor(config):
    import numpy as np
    import torch
    started = time.perf_counter()
    torch.set_num_threads(int(config["cpu_threads"]))
    result = {"checked_at": now(), "python": sys.version, "executable": sys.executable,
              "platform": platform.platform(), "numpy": np.__version__, "torch": torch.__version__,
              "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
              "cudnn_version": torch.backends.cudnn.version(), "checks": {}}
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    result["checks"]["numpy_bridge"] = bool(np.array_equal(torch.from_numpy(a).numpy(), a))
    if not torch.cuda.is_available():
        result["passed"] = False
    else:
        result["gpu"] = torch.cuda.get_device_name(0)
        result["compute_capability"] = list(torch.cuda.get_device_capability(0))
        free, total = torch.cuda.mem_get_info()
        result["gpu_free_bytes"], result["gpu_total_bytes"] = free, total
        x = torch.randn(128, 64, device="cuda", requires_grad=True)
        layer = torch.nn.Linear(64, 16).cuda()
        optimizer = torch.optim.AdamW(layer.parameters(), lr=0.001)
        loss = layer(x).square().mean()
        loss.backward()
        result["checks"]["fp32_forward_backward"] = bool(torch.isfinite(loss) and torch.isfinite(x.grad).all())
        before = layer.weight.detach().clone()
        optimizer.step()
        torch.cuda.synchronize()
        result["checks"]["adamw_parameter_update"] = bool(not torch.equal(before, layer.weight))
        result["bf16_supported"] = torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if result["bf16_supported"] else torch.float16
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=dtype):
            amp_loss = layer(x.detach()).square().mean()
        amp_loss.backward()
        torch.cuda.synchronize()
        result["amp_dtype"] = str(dtype)
        result["checks"]["amp_forward_backward"] = bool(torch.isfinite(amp_loss) and all(torch.isfinite(p.grad).all() for p in layer.parameters()))
        # Small real optimization check, independent of competition data.
        torch.manual_seed(123)
        inputs = torch.randn(64, 8, device="cuda")
        targets = inputs.sum(1, keepdim=True)
        model = torch.nn.Linear(8, 1).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.05)
        initial = float(torch.nn.functional.mse_loss(model(inputs), targets).detach())
        for _ in range(60):
            opt.zero_grad(set_to_none=True)
            tiny_loss = torch.nn.functional.mse_loss(model(inputs), targets)
            tiny_loss.backward()
            opt.step()
        final = float(torch.nn.functional.mse_loss(model(inputs), targets).detach())
        result["synthetic_overfit"] = {"initial_loss": initial, "final_loss": final, "steps": 60}
        result["checks"]["synthetic_loss_decreases"] = final < initial * 0.1
        result["passed"] = all(result["checks"].values())
    result["seconds"] = time.perf_counter() - started
    path = Path(config["artifact_dir"]) / "environment/doctor.json"
    write_json(path, result)
    lines = ["# PyTorch / CUDA 环境检查", "", f"时间：{result['checked_at']}", "",
             f"Python：{sys.version.split()[0]}；PyTorch：{torch.__version__}；CUDA 构建：{torch.version.cuda}。", "",
             f"GPU：{result.get('gpu', 'unavailable')}；总体通过：{result['passed']}。", "",
             "| 检查 | 结果 |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in result["checks"].items()]
    lines += ["", "合成数据优化只验证计算链路，不是比赛模型训练。", ""]
    path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description="Local-only CarbonGlobe workflow; never uploads or submits")
    parser.add_argument("command", choices=["doctor", "prepare", "train", "evaluate", "predict", "validate", "diagnose"])
    parser.add_argument("--config")
    parser.add_argument("--kind", choices=["ridge", "mlp"], default="mlp")
    parser.add_argument("--run-dir")
    parser.add_argument("--submission")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "doctor":
        result = doctor(config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["passed"]:
            raise SystemExit(1)
    elif args.command == "prepare":
        from .data import prepare
        print(prepare(config))
    elif args.command == "train":
        from .models import train
        train(config, args.kind)
    elif args.command in ["evaluate", "predict"]:
        if not args.run_dir:
            parser.error("--run-dir is required")
        if args.command == "evaluate":
            from .models import evaluate
            result = evaluate(config, args.run_dir)
        else:
            from .submission import predict_draft
            result = predict_draft(config, args.run_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "diagnose":
        if not args.run_dir or not args.submission:
            parser.error("--run-dir and --submission are required")
        from .submission import diagnose_draft
        print(json.dumps(diagnose_draft(config, args.run_dir, args.submission), ensure_ascii=False, indent=2))
    elif args.command == "validate":
        if not args.submission:
            parser.error("--submission is required")
        from .submission import validate_file
        result = validate_file(args.submission, Path(config["test_dir"]) / "sample_submission.csv", 185130)
        print(json.dumps(result, ensure_ascii=False, indent=2))
