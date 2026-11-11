"""Full-site AGB model conditioned on predicted year-40 height and initial states.

This is a climate-independent allometric contrast. It uses predicted, rather
than true, year-40 height as an input at both fit and validation time.
"""
import sys
import time
import shutil
import numpy as np
import lightgbm as lgb
from carbonglobe_feedback import ROOT, PROJECT, read, write, sha

sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts/resilient_v2"))
from carbonglobe.profile_data import tree_features

OUT = ROOT / "outputs/P0040_allometric_AGB_full_20261111"
CACHE = PROJECT / "artifacts/cache/cg_expanded_31ca48c962b56939"
SUITE = PROJECT / "artifacts/runs/20261028_011929_15age_profile_full"
ARCH = PROJECT / "artifacts/releases/20261028_011929_15age_profile_full_archive/lgb_seed20261026"
LB3 = ROOT / "outputs/LB3_historical_replay_20261102"
SCALE = np.array([10.90645, 3.39567])


def features(base, profile, h40):
    """One row per site-age; no weather or transformed K static variables."""
    n = len(base)
    assert len(h40) == n and len(profile) * 15 == n
    x = np.empty((n, 40), dtype="float32")
    x[:, 0] = np.maximum(h40, 0)
    x[:, 1:8] = np.asarray(base[:, 408:415], dtype="float32")
    x[:, 8:38] = np.repeat(np.asarray(profile, dtype="float32"), 15, axis=0)
    x[:, 38] = np.asarray(base[:, 415], dtype="float32")
    x[:, 39] = x[:, 0] - x[:, 1] / SCALE[0]
    return x


def make_split(split, sites, hmodel):
    base = np.load(CACHE / f"{split}_features.npy", mmap_mode="r", allow_pickle=False)
    profile = np.load(SUITE / f"{split}_profile.npy", mmap_mode="r", allow_pickle=False)
    truth = np.load(CACHE / f"{split}_target.npy", mmap_mode="r", allow_pickle=False)
    assert len(base) == sites * 15 and len(profile) == sites and not base.flags.writeable
    h40 = np.empty(len(base), dtype="float32")
    if split == "train":
        for first in range(0, len(base), 3000):
            stop = min(first+3000, len(base))
            rows = np.arange(first, stop)
            tx = tree_features(base, profile, rows, "profile")
            h40[first:stop] = np.maximum(
                np.asarray(base[first:stop, 408], dtype="float64") / SCALE[0]
                + hmodel.predict(tx, num_threads=4), 0)
            if first % 120000 == 0:
                print({"stage":"historical_height", "split":split, "rows":stop}, flush=True)
    else:
        old = np.load(ARCH / f"profile_{split}_endpoint.npy", mmap_mode="r", allow_pickle=False)
        h40[:] = np.maximum(np.asarray(old[:, 0]), 0)
    x = features(base, profile, h40)
    return x, np.asarray(truth[:, 1], dtype="float32"), h40


def metrics(pred, truth, baseline):
    p = np.maximum(np.asarray(pred, dtype="float64"), 0)
    t = np.asarray(truth, dtype="float64")
    b = np.maximum(np.asarray(baseline, dtype="float64"), 0)
    mse = lambda z:float(np.mean((z-t)**2))
    return dict(allometric_MSE=mse(p), baseline_AGB_MSE=mse(b),
                blend10_MSE=mse(.9*b+.1*p), blend25_MSE=mse(.75*b+.25*p),
                allometric_mean=float(p.mean()), baseline_mean=float(b.mean()),
                prediction_RMS_vs_baseline=float(np.sqrt(np.mean((p-b)**2))))


def main():
    OUT.mkdir(exist_ok=False)
    start = time.perf_counter()
    best = read(ROOT / "outputs/CarbonGlobe_当前最佳公开模型.json")
    assert best["public_score"] == .056 and sha(best["CSV_path"]) == best["CSV_sha256"]
    hmodel = lgb.Booster(model_file=str(ARCH / "profile_height.txt"))
    data = {name:make_split(name, n, hmodel)
            for name,n in (("train",52814),("val",338),("holdout",1000))}
    x,y,_ = data["train"]
    vx,vy,_ = data["val"]
    params = dict(objective="regression_l2", metric="l2", learning_rate=.05,
                  num_leaves=63, min_data_in_leaf=60, max_bin=127,
                  feature_fraction=1., bagging_fraction=.9, bagging_freq=1,
                  lambda_l2=1., num_threads=4, verbosity=-1,
                  deterministic=True, force_col_wise=True, seed=20261111)
    tr = lgb.Dataset(x, label=y, params=params)
    va = lgb.Dataset(vx, label=vy, reference=tr, params=params)
    last = [time.perf_counter()]
    def progress(env):
        now = time.perf_counter()
        if env.iteration == 0 or now-last[0]>=50:
            write(OUT / "progress.json", dict(stage="training", iteration=env.iteration+1,
                  validation_MSE=float(env.evaluation_result_list[0][2]), elapsed_seconds=now-start))
            print({"stage":"training", "iteration":env.iteration+1,
                   "validation_MSE":float(env.evaluation_result_list[0][2])}, flush=True)
            last[0] = now
    progress.order = 20
    model = lgb.train(params, tr, num_boost_round=1800, valid_sets=[va],
                      callbacks=[lgb.early_stopping(100, verbose=False), progress])
    model.save_model(str(OUT / "model.txt"), num_iteration=model.best_iteration)
    loaded = lgb.Booster(model_file=str(OUT / "model.txt"))
    result = dict(train_sites=52814, ages=15, training_rows=792210,
                  model_type="AGB from predicted H40 and known initial-state profile; no climate",
                  parameters=params, best_iteration=model.best_iteration,
                  model_sha256=sha(OUT / "model.txt"), P8_sha256=best["CSV_sha256"],
                  historical={}, future_labels_used=False,
                  candidate_created=False, automatic_submission=False)
    for name in ("val", "holdout"):
        sx, sy, _ = data[name]
        pred = loaded.predict(sx, num_threads=4)
        np.save(OUT / f"{name}_AGB_scaled.npy", np.maximum(pred,0).astype("float32"), allow_pickle=False)
        lb3 = np.load(LB3 / f"{name}_raw_history_LB3.npy", mmap_mode="r", allow_pickle=False)
        assert lb3.shape == (len(sy), 2)
        result["historical"][name] = metrics(pred, sy, lb3[:,1])
    result["elapsed_seconds"] = time.perf_counter()-start
    write(OUT / "results.json", result)
    write(OUT / "progress.json", dict(stage="complete", elapsed_seconds=result["elapsed_seconds"]))
    shutil.copy2(__file__, OUT / "source.py")
    assert sha(best["CSV_path"]) == best["CSV_sha256"]
    print({"stage":"complete", "seconds":result["elapsed_seconds"],
           "best_iteration":model.best_iteration, "historical":result["historical"]}, flush=True)


if __name__ == "__main__":
    main()
