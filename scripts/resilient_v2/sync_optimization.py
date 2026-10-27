"""Reduce diagnostic synchronization; keep every model/optimizer operation."""
from pathlib import Path
import hashlib
import inspect


def build_worker(module, generated_path):
    source = inspect.getsource(module.worker)
    replacements = [
        (
            "            starting_seen = seen\n",
            "            starting_seen = seen\n"
            "            device_sums = {k: torch.tensor(float(v), dtype=torch.float64, device=cfg['device']) for k, v in sums.items()}\n",
        ),
        (
            "                        if not torch.isfinite(loss):\n"
            "                            raise ValueError(\"Nonfinite loss\")\n"
            "                        loss.backward()\n"
            "                        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)\n"
            "                        if not torch.isfinite(norm):\n"
            "                            raise ValueError(\"Nonfinite gradient\")\n"
            "                        optimizers[arm].step()\n"
            "                        sums[arm] += float(loss.detach()) * len(rows)\n",
            "                        loss.backward()\n"
            "                        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)\n"
            "                        if not (torch.isfinite(loss.detach()) & torch.isfinite(norm)).item():\n"
            "                            raise ValueError(\"Nonfinite loss or gradient\")\n"
            "                        optimizers[arm].step()\n"
            "                        device_sums[arm].add_(loss.detach().to(torch.float64) * len(rows))\n",
        ),
        (
            '                        save_checkpoint(run, models, optimizers, best, stale, history, epoch, next_block, next_offset, sums, seen, identity)\n',
            '                        sums = {k: float(v.item()) for k, v in device_sums.items()}\n'
            '                        save_checkpoint(run, models, optimizers, best, stale, history, epoch, next_block, next_offset, sums, seen, identity)\n',
        ),
        (
            '            row = {"epoch": epoch, "training_loss": {k: v / count for k, v in sums.items()}}\n',
            '            sums = {k: float(v.item()) for k, v in device_sums.items()}\n'
            '            row = {"epoch": epoch, "training_loss": {k: v / count for k, v in sums.items()}}\n',
        ),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError("Original training template differs; do not apply unchecked optimization")
        source = source.replace(old, new)
    path = Path(generated_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    namespace = dict(module.__dict__)
    exec(compile(source, str(path), "exec"), namespace)
    return namespace["worker"], hashlib.sha256(path.read_bytes()).hexdigest()


def step(model, optimizer, inputs, truth, arm, accumulator, optimized):
    import torch
    from carbonglobe.v2 import matched_loss
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(*inputs, arm)
        loss = matched_loss(prediction, truth, .5)
    if not optimized and not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    if optimized:
        if not (torch.isfinite(loss.detach()) & torch.isfinite(norm)).item():
            raise ValueError("Nonfinite loss or gradient")
    elif not torch.isfinite(norm):
        raise ValueError("Nonfinite gradient")
    optimizer.step()
    if optimized:
        accumulator.add_(loss.detach().to(torch.float64) * len(truth))
    else:
        accumulator += float(loss.detach()) * len(truth)
    return accumulator, prediction.detach(), loss.detach(), norm.detach()
