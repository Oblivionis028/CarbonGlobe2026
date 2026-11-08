"""Continue both frozen full-site profile LightGBM models past the 1500-round cap."""
import gc
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import lightgbm as lgb
import numpy as np

from carbonglobe_feedback import ROOT, PROJECT, read, write, sha

sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts/resilient_v2"))
from carbonglobe.profile_data import tree_features, future_tree_blocks
from carbonglobe.profile_lgb import ContextSequence

OUT = ROOT / "outputs/P0040_EXT_profile_full_20261108"
CACHE = PROJECT / "artifacts/cache/cg_expanded_31ca48c962b56939"
ARCH = PROJECT / "artifacts/releases/20261028_011929_15age_profile_full_archive"
START = time.perf_counter()
SCALE = (10.90645, 3.39567)
TARGETS = ("height", "agb")


def status(stage, **fields):
    value = dict(stage=stage, updated_at=__import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
                 elapsed_seconds=time.perf_counter()-START, pid=os.getpid(), **fields)
    write(OUT / "progress.json", value)
    print(value, flush=True)


def metric(pred, truth):
    return float(np.mean((np.maximum(pred, 0) - truth) ** 2))


def main():
    OUT.mkdir(exist_ok=False)
    cfg = read(PROJECT / "configs/profile_full.json")
    best = read(ROOT / "outputs/CarbonGlobe_当前最佳公开模型.json")
    assert best["public_score"] == .056 and sha(best["CSV_path"]) == best["CSV_sha256"]
    data = {}
    for split, sites in (("train", 52814), ("val", 338), ("holdout", 1000)):
        base = np.load(CACHE / f"{split}_features.npy", mmap_mode="r")
        profile = np.load(ARCH / f"{split}_profile.npy", mmap_mode="r")
        target = np.load(CACHE / f"{split}_target.npy", mmap_mode="r")
        assert base.shape == (sites*15, 416) and profile.shape == (sites, 30)
        assert target.shape == (sites*15, 2)
        assert not any(a.flags.writeable for a in (base, profile, target))
        data[split] = dict(base=base, profile=profile, target=target)
    original = {name: ARCH / f"lgb_seed20261026/profile_{name}.txt" for name in TARGETS}
    original_sha = {name: sha(path) for name, path in original.items()}
    assert all(lgb.Booster(model_file=str(path)).current_iteration() == 1500 for path in original.values())
    write(OUT / "protocol.json", dict(training_sites=52814, training_rows=792210,
        feature_count=446, feature_order="identical to frozen profile model",
        difference="continue the two original models from 1500 to at most 3000 total trees",
        original_model_sha256=original_sha, same_training_split=True,
        same_validation_split=True, same_parameters=True,
        target="scaled year40 minus scaled known year0, independent height and AGB models",
        future_initial_policy="empirical R2, not organizer-confirmed",
        future_labels_used=False, public_score=None, automatic_submission=False))
    shutil.copy2(__file__, OUT / "source.py")
    state_path = ROOT / "outputs/24小时冲刺_当前任务.json"
    state = read(state_path)
    state.update(training_active=True, active_training=str(OUT), training_pid=os.getpid(),
                 EXT_profile_status="training")
    write(state_path, state)
    params = dict(objective="regression_l2", metric="l2", learning_rate=.05, num_leaves=63,
        min_data_in_leaf=50, max_bin=127, feature_fraction=1., bagging_fraction=.9,
        bagging_freq=1, lambda_l2=1., num_threads=4, verbosity=-1,
        deterministic=True, force_col_wise=True, seed=20261026)
    write(OUT / "parameters.json", params)
    report = dict(complete=False, public_score=None, automatic_submission=False,
                  targets={}, original_sha256=original_sha)
    models = {}
    tr, va = data["train"], data["val"]
    for j, target in enumerate(TARGETS):
        sequence = ContextSequence(tr["base"], tr["profile"], "profile")
        train_y = np.asarray(tr["target"][:, j], dtype="float64") - np.asarray(tr["base"][:, 408+j], dtype="float64") / SCALE[j]
        vx = tree_features(va["base"], va["profile"], np.arange(len(va["base"])), "profile")
        val_y = np.asarray(va["target"][:, j], dtype="float64") - np.asarray(va["base"][:, 408+j], dtype="float64") / SCALE[j]
        trainset = lgb.Dataset(sequence, label=train_y, params=params)
        validset = lgb.Dataset(vx, label=val_y, reference=trainset, params=params)
        last = [time.perf_counter()]

        def heartbeat(env):
            if time.perf_counter() - last[0] >= 25 or env.iteration == 0:
                status("training_round", target=target, total_iteration=env.iteration+1,
                       validation_delta_MSE=float(env.evaluation_result_list[0][2]))
                last[0] = time.perf_counter()

        heartbeat.order = 20
        status("training", target=target, from_round=1500, max_total_rounds=3000)
        started = time.perf_counter()
        booster = lgb.train(params, trainset, num_boost_round=1500, valid_sets=[validset],
                            init_model=str(original[target]),
                            callbacks=[lgb.early_stopping(100, verbose=False), heartbeat])
        seconds = time.perf_counter() - started
        saved = OUT / f"profile_{target}.txt"
        booster.save_model(str(saved), num_iteration=booster.best_iteration)
        loaded = lgb.Booster(model_file=str(saved))
        np.testing.assert_array_equal(booster.predict(vx[:16]), loaded.predict(vx[:16]))
        assert loaded.current_iteration() >= 1500
        report["targets"][target] = dict(old_trees=1500, new_trees=loaded.current_iteration(),
                                         training_seconds=seconds, model_sha256=sha(saved))
        models[target] = loaded
        del sequence, train_y, vx, val_y, trainset, validset, booster
        gc.collect()
        status("trained", target=target, total_trees=loaded.current_iteration(), seconds=seconds)
    for split in ("val", "holdout"):
        d = data[split]
        n = len(d["base"])
        pred = np.empty((n,2), dtype="float64")
        for first in range(0,n,4096):
            last = min(first+4096,n)
            features = tree_features(d["base"], d["profile"], np.arange(first,last), "profile")
            for j,target in enumerate(TARGETS):
                initial = np.asarray(d["base"][first:last,408+j],dtype="float64") / SCALE[j]
                pred[first:last,j] = np.maximum(initial + models[target].predict(features,num_threads=4),0)
        np.save(OUT / f"{split}_scaled.npy",pred,allow_pickle=False)
        truth = np.asarray(d["target"],dtype="float64")
        old = np.maximum(np.load(ARCH / f"lgb_seed20261026/profile_{split}_endpoint.npy",mmap_mode="r"),0)
        report[split] = {target: dict(old_MSE=metric(old[:,j],truth[:,j]),
                                      new_MSE=metric(pred[:,j],truth[:,j])) for j,target in enumerate(TARGETS)}
        status("predicted",split=split)
    future = np.empty((185130,2),dtype="float64")
    for scenario,first,base,profile,initial in future_tree_blocks(cfg):
        features = tree_features(base,profile,np.arange(len(base)),"profile")
        p = np.empty((len(base),2),dtype="float64")
        for j,target in enumerate(TARGETS):
            p[:,j] = np.maximum(initial[:,:,j].reshape(-1)/SCALE[j]+models[target].predict(features,num_threads=4),0)
        future[first:first+len(base)] = p
    assert np.isfinite(future).all() and future.min()>=0
    np.save(OUT/"future_scaled.npy",future,allow_pickle=False)
    status("predicted",split="future")
    assert sha(best["CSV_path"]) == best["CSV_sha256"]
    report.update(complete=True,total_seconds=time.perf_counter()-START,best_preserved=True)
    write(OUT/"results.json",report)
    state=read(state_path)
    state.update(training_active=False,active_training=None,training_pid=None,
                 EXT_profile_status="complete_needs_review",EXT_profile_output=str(OUT))
    write(state_path,state)
    status("complete",results=report)


if __name__=="__main__":
    try:
        main()
    except Exception:
        if OUT.exists():
            (OUT/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
            status("failed")
        raise
