"""Frozen C2 input-only ablation, full future inference, no training or upload."""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np

sys.dont_write_bytecode = True
import argparse
_parser = argparse.ArgumentParser(description="Reproduce the frozen C2 input-only ablation; no training or upload.")
_parser.add_argument("--project", type=Path, default=Path(r"D:\KAGGLE\CarbonGlobe2026"))
_parser.add_argument("--workspace", type=Path, default=Path('D:\\Codex program\\2026-10-24\\ieee-big-data-cup-2026-carbonglobe-2'))
_arguments = _parser.parse_args()
PROJECT = _arguments.project.resolve()
CHAT = _arguments.workspace.resolve()
FROZEN = PROJECT / "artifacts/releases/V2_C2_anchor3_public0165_20261027"
ORIGINAL = PROJECT / "artifacts/releases/20261027_005556_v2_closeout_full_archive"
SEEDS = [20261026, 20261027, 20261028]
MODES = ["as_provided", "inverse_HA", "inverse_7vars"]
OFFSET = np.array([-.900947, -.401412, -.532395, .117938, .259026, .127815, .084656], dtype="float64")
FACTOR = np.array([.876341, .876, .8413, .9540, .8440, .8438, .8588], dtype="float64")
SPECS = [("R1", "inverse_HA", "只还原树高和生物量", "y0_inverse_HA"),
         ("R2", "inverse_7vars", "还原全部七项初态", "y0_inverse_7vars")]
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = CHAT / "outputs" / ("C2初态还原对照_" + STAMP)

# Import the exact frozen inference implementation, without writing bytecode into it.
sys.path.insert(0, str(ORIGINAL / "source_snapshot/src"))
sys.path.insert(0, str(CHAT / "work/resilient_v2"))
from io_support import read_json, write_json
import torch
from carbonglobe.core import AGES, SCALE, SCENARIOS, metric
from carbonglobe.data import zip_memmap
from carbonglobe.submission_batch import write_candidate
from carbonglobe.v2 import normalize_initial
from carbonglobe.v2_closeout import AnchorGRU


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def status(stage, **detail):
    record = {"updated_at": now(), "stage": stage, "output": str(OUT), **detail}
    write_json(OUT / "进度.json", record)
    print(json.dumps(record, ensure_ascii=True), flush=True)


def inverse(y, mode):
    a = np.array(y, dtype="float64", copy=True)
    if mode not in MODES:
        raise ValueError("Unknown input policy")
    n = 0 if mode == "as_provided" else (2 if mode == "inverse_HA" else 7)
    if n:
        a[..., :n] = (a[..., :n]-OFFSET[:n]) / FACTOR[:n]
    # Preserve all signs, including rounding-size residuals and negative fluxes.
    return a.astype("float32")


def check_seal(folder, expected):
    if sha(folder / "manifest.json") != expected:
        raise ValueError("Frozen manifest changed: " + str(folder))
    manifest = read_json(folder / "manifest.json")
    for name, digest in manifest["files"].items():
        if sha(folder / name) != digest:
            raise ValueError("Frozen file changed: " + name)
    return manifest


def load_models(cfg):
    models = []
    for seed in SEEDS:
        p = FROZEN / "models" / f"history40_seed{seed}" / "best_anchored.pt"
        saved = torch.load(p, map_location="cuda", weights_only=True)
        if saved["arm"] != "anchored":
            raise ValueError("Expected frozen anchored model")
        model = AnchorGRU(cfg["monthly_hidden"], cfg["annual_hidden"]).cuda().eval()
        model.load_state_dict(saved["state_dict"], strict=True)
        model.requires_grad_(False)
        models.append(model)
    return models


@torch.inference_mode()
def forecast(models, normalized_climate, initial, stats, cfg):
    """Identical site/age batching and AMP settings to original C2 inference."""
    sites = len(initial)
    z, base = normalize_initial(initial.reshape(-1, 7), stats)
    x = torch.as_tensor(normalized_climate, device="cuda")
    z = torch.as_tensor(z, device="cuda")
    base = torch.as_tensor(base, device="cuda")
    age = torch.as_tensor(np.tile(AGES, sites).astype("float32"), device="cuda")
    result = np.empty((3, sites*15, 2), dtype="float32")
    for offset in range(0, len(base), cfg["validation_batch_size"]):
        rows = torch.arange(offset, min(len(base), offset+cfg["validation_batch_size"]), device="cuda")
        for mi, model in enumerate(models):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp_bfloat16"]):
                p = model(x[rows//15], z[rows], base[rows], age[rows], "anchored")[:, -1]
            a = p.float().cpu().numpy()
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite full inference prediction")
            result[mi, offset:offset+len(rows)] = a
    return result


def normalized(x, stats):
    a = np.array(x, dtype="float32", copy=True)
    a -= stats["x_mean"]
    a /= stats["x_std"] + 1e-10
    return a


def mean_prediction(raw):
    return np.maximum(np.asarray(raw, dtype="float64"), 0.).mean(0)


def historical_control(models, stats, cfg, provenance):
    """A known-label synthetic transform test; not a measurement of future accuracy."""
    cache = Path(cfg["cache"])
    cache_meta = read_json(cache / "metadata.json")
    for name in ["val_ids.npy", "val_target.npy", "val_y.npy"]:
        if sha(cache/name) != cache_meta["sha256"][name]:
            raise ValueError("Historical control source changed")
    ids = np.load(cache/"val_ids.npy", mmap_mode="r")
    y = np.load(cache/"val_y.npy", mmap_mode="r")
    truth = np.load(cache/"val_target.npy", mmap_mode="r")
    x = np.load(Path(cfg["data_dir"])/"data_global/glob_X_fea.npy", mmap_mode="r")
    if len(ids) != 338 or y.shape != (338,15,41,7):
        raise ValueError("Unexpected held validation shape")
    predictions = {m: np.empty((3,len(truth),2), dtype="float32")
                   for m in ["correct_raw_reference", *MODES]}
    input_delta = 0.
    for start in range(0,len(ids),cfg["evaluation_site_block"]):
        stop = min(len(ids), start+cfg["evaluation_site_block"])
        climate = normalized(x[ids[start:stop]], stats)
        initial = np.array(y[start:stop,:,0], dtype="float32")
        encoded = initial.astype("float64") * FACTOR + OFFSET
        decoded = inverse(encoded, "inverse_7vars")
        np.testing.assert_array_equal(decoded, initial)
        input_delta = max(input_delta, float(np.max(np.abs(decoded-initial))))
        predictions["correct_raw_reference"][:,start*15:stop*15] = forecast(models, climate, initial, stats, cfg)
        for mode in MODES:
            predictions[mode][:,start*15:stop*15] = forecast(models, climate, inverse(encoded,mode), stats,cfg)
    result = {}
    for mode, p in predictions.items():
        result[mode] = metric(mean_prediction(p),truth,np.tile(AGES,len(ids)))
        np.save(OUT/"control"/(mode+"_endpoint.npy"), p, allow_pickle=False)
    np.testing.assert_array_equal(predictions["inverse_7vars"],predictions["correct_raw_reference"])
    old = read_json(FROZEN/"C2_检查记录.json")["validation"]["score"]
    np.testing.assert_allclose(result["correct_raw_reference"]["score"],old,rtol=1e-12,atol=1e-14)
    for mi, source in enumerate(provenance):
        saved = np.load(Path(source["model_path"]).parent/"anchored_validation_trajectory.npy",mmap_mode="r") if (Path(source["model_path"]).parent/"anchored_validation_trajectory.npy").exists() else None
        # Original trajectories are referenced by their original run location.
        saved_path = Path(source["future_prediction_path"]).parent/"anchored_validation_trajectory.npy"
        saved = np.load(saved_path,mmap_mode="r")
        np.testing.assert_array_equal(predictions["correct_raw_reference"][mi], saved[:,-1])
    return {"kind":"synthetic encoding of known historical initial states using proposed coefficients",
            "sites":338,"rows":5070,"metrics":result,
            "decoded_initial_max_abs_difference_from_raw":input_delta,
            "raw_reference_reproduces_original_C2":True,
            "all_seven_inverse_reproduces_original_raw_prediction_exactly":True,
            "future_accuracy_estimate":False,
            "interpretation":"Tests correct implementation conditional on the proposed transform; cannot establish that competition inputs used this generator."}


def distribution(p):
    physical = p * SCALE
    return {"rows":len(p), "mean_scaled":p.mean(0).tolist(), "mean_physical":physical.mean(0).tolist(),
            "zero_fraction":(p==0).mean(0).tolist(),"max_physical":physical.max(0).tolist(),
            "quantiles_physical_01_50_99":np.quantile(physical,[.01,.5,.99],axis=0).tolist(),
            "height_above_35m_fraction":float(np.mean(physical[:,0]>35.)),
            "accuracy_estimate":False}


def compare(p, baseline):
    d = (p-baseline)*SCALE
    return {"rms_change_physical":np.sqrt(np.mean(d*d,0)).tolist(),
            "mean_change_physical":d.mean(0).tolist(),
            "prediction_correlation":[float(np.corrcoef(p[:,i],baseline[:,i])[0,1]) for i in range(2)],
            "rows_with_any_change":int(np.any(p!=baseline,axis=1).sum()),"not_error_improvement":True}


def make_report(result):
    lines=["# 封存C2初态还原对照与最后两次提交", "",f"完成时间：{result['finished_at']}。使用封存C2的三个实际最佳模型，不训练新模型、不调整权重。", "",
        "比较三种输入：原样读取、只还原树高和生物量（R1）、还原七项初态（R2）。系数来自Lucas公开笔记，尚非官方确认公式；生物量系数包含其公开榜校准经验。",
        "气候原值、原训练标准化统计、40年预测、各模型最终负输出置零再三者平均、比赛输出缩放均保持一致。没有给新候选增加35米上限；初态中的小负数和负通量没有被裁掉。", "",
        "## 完整未来预测的变化", "",
        "下表是模型预测分布，不能作为未来真实误差。两个目标的零值率分别计算。", "",
        "| 情景 | 方案 | 树高均值（米） | 生物量均值（原单位） | 树高零值率 | 生物量零值率 |", "|---|---|---:|---:|---:|---:|"]
    names={"as_provided":"原C2", "inverse_HA":"R1：还原两项", "inverse_7vars":"R2：还原七项"}
    for scenario in SCENARIOS:
        for mode in MODES:
            d=result["future_distribution"][mode][scenario]
            lines.append(f"| {scenario} | {names[mode]} | {d['mean_physical'][0]:.4f} | {d['mean_physical'][1]:.4f} | {d['zero_fraction'][0]:.2%} | {d['zero_fraction'][1]:.2%} |")
    lines += ["", "还原后预测发生变化，说明初态处理确实会影响这三个封存模型。均值改变或零值减少不等于真实误差减少；目前只有原C2已取得公开榜0.165，R1、R2的公开榜分数均待用户手动提交后填写。", "",
        "各林龄的结果、与原预测的差异及超过35米的比例保存在完整结果.json。35米只作检查参照，本轮不混入新的上限处理，以保持对照明确。", "",
        "## 有答案的模拟检查", "",
        "在338个历史验证站点上，人为用笔记系数变换已知初态，再交给三种处理方式；实际标签保持原样。此检查验证程序逻辑，不验证真实测试包的生成方式。", "",
        "| 输入处理 | 模拟历史验证MSE |", "|---|---:|"]
    ctl=result["historical_synthetic_control"]
    for mode,label in [("correct_raw_reference","原本正确的历史初态"),("as_provided","人为变换后直接使用"),("inverse_HA","人为变换后还原两项"),("inverse_7vars","人为变换后还原七项")]:
        lines.append(f"| {label} | {ctl['metrics'][mode]['score']:.8f} |")
    lines += ["", "七项逆变换后的初态和预测，均与原始正确历史输入逐元素一致。未来原样输入也已全量重算，与此前封存预测逐元素一致；由此排除了更换模型或推理流程导致对照差异。", "",
        "## 今天最后两次提交", "",
        f"额度只读核对时间：{result['quota']['checked_at']}；当时还可提交{result['quota'].get('num_allowed_now','未知')}次。上传时以Kaggle页面即时额度为准。建议按R1、R2顺序各提交一次，均使用对应CSV本身。", "",
        "| 顺序 | 候选 | 要回答的问题 | 公开榜成绩 |", "|---|---|---|---|"]
    for item in result["candidates"]:
        question="相比原C2，目标两项初态还原是否改善未来误差？" if item["key"]=="R1" else "相比R1，额外五项初态还原是否有帮助？"
        lines.append(f"| {item['key']} | {item['filename']} | {question} | 待填写 |")
    lines += ["", "两份文件均为185,130行，列名id,height,agb，编号与官方样例逐行一致，无重复、缺行、非有限值或负输出；CSV重新读取与数值数组完全一致。模型重新加载后的首、中、末位置复算通过。每项哈希和来源均已保存。", "",
        "不要根据预测看起来更好就替换原C2；保留0.165版本，取得新分数后再比较。R2采用更多尚未确认的系数，因此不能仅凭模拟检查的结果断定它一定胜过R1。", "",
        "## 后续提醒：全量检验15个林龄的初态信息", "",
        "- [ ] R1与R2评分出来后，先记录成绩并确定后续使用的初态处理。",
        "- [ ] 随后全量比较加入同站点15个林龄初始树高和生物量的LightGBM与GRU，使用全部52,814训练站点，保留338验证站点和1,000历史检查站点。",
        "- [ ] 每条方向先完成一个随机起点的全量训练，有改善依据后补两个随机起点；与原S3单模型及C2三次平均分别比较。",
        "- [ ] 继续检查跨时期和不同林龄的误差。Transformer排在输入处理和站点信息对照之后。", "",
        "上述待办是本轮完成时的明确提醒，不是已启动的训练或后台定时任务。两个情景的大输入均只读映射；原始数据和已有封存包没有修改。代理没有发起Kaggle上传或正式提交。", ""]
    return "\n".join(lines)


def main():
    OUT.mkdir(exist_ok=False)
    for name in ["raw", "control", "delivery"]:
        (OUT/name).mkdir()
    started=time.perf_counter()
    seal_record=read_json(CHAT/"outputs/V2三次提交结果_20261027/成绩保存记录.json")
    manifest=check_seal(FROZEN,seal_record["archive_manifest_sha256"])
    original_manifest_sha=read_json(FROZEN/"source_archive_reference.json")["original_manifest_sha256"]
    if sha(ORIGINAL/"manifest.json")!=original_manifest_sha:
        raise ValueError("Original inference snapshot manifest changed")
    original_manifest=read_json(ORIGINAL/"manifest.json")
    source_hashes={}
    for p in (ORIGINAL/"source_snapshot/src/carbonglobe").glob("*.py"):
        relative=p.relative_to(ORIGINAL).as_posix()
        expected=original_manifest["files"][relative]
        if sha(p)!=expected:
            raise ValueError("Frozen inference code changed")
        source_hashes[relative]=expected
    cfg=read_json(FROZEN/"config.json")
    norm_files=[FROZEN/"models"/f"history40_seed{s}"/"normalization.npz" for s in SEEDS]
    if len({sha(p) for p in norm_files})!=1:
        raise ValueError("Three frozen models use different normalization")
    with np.load(norm_files[0],allow_pickle=False) as f:
        stats={k:f[k] for k in f.files}
    torch.set_num_threads(cfg["cpu_threads"])
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    provenance=[v for v in read_json(FROZEN/"完整检查与来源记录.json")["source_models_and_predictions"] if v["arm"]=="anchored"]
    if [v["seed"] for v in provenance]!=SEEDS:
        raise ValueError("Unexpected frozen seed order")
    baseline_raw=[]
    for source in provenance:
        if sha(source["future_prediction_path"])!=source["future_prediction_sha256"]:
            raise ValueError("Original C2 future prediction changed")
        baseline_raw.append(np.load(source["future_prediction_path"],mmap_mode="r"))
    protocol={"started_at":now(),"seeds":SEEDS,"frozen_C2":str(FROZEN),
        "model_weights_changed":False,"normalization_refitted":False,"training":False,"uploaded":False,
        "offset":OFFSET.tolist(),"factor":FACTOR.tolist(),"input_transform":"float64 inverse; cast to original float32; then original training normalization",
        "input_clipping":False,"output_clipping":"final endpoint below zero only, per model before equal averaging",
        "output_scale":"already height/10.90645, agb/3.39567; no second division",
        "height_upper_cap_added":False,"source":"https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060",
        "official_transform_confirmed":False,"future_labels_used":False,
        "hypotheses_fixed_before_new_public_scores":True,"source_sha256":source_hashes,
        "new_training_planned_after_submission_results":"Full 52814-site LightGBM and GRU with 15-age initial height/agb profiles"}
    write_json(OUT/"实验设置.json",protocol)
    models=load_models(cfg)
    status("有答案的模拟检查",models=3,sites=338)
    control=historical_control(models,stats,cfg,provenance)
    write_json(OUT/"历史模拟检查.json",control)
    predictions={mode:np.lib.format.open_memmap(OUT/"raw"/(mode+"_3models_raw_scaled.npy"),mode="w+",dtype="float32",shape=(3,185130,2)) for mode in MODES}
    source_metadata={}
    progress_last=time.perf_counter()
    for si,scenario in enumerate(SCENARIOS):
        path=Path(cfg["test_dir"])/f"test_{scenario}.npz"
        stat=path.stat()
        source_metadata[str(path)]={"size":stat.st_size,"mtime_ns":stat.st_mtime_ns}
        x,y=zip_memmap(path,"test_x.npy"),zip_memmap(path,"test_y0.npy")
        if x.flags.writeable or y.flags.writeable or x.shape!=(6171,40,12,136) or y.shape!=(6171,15,7):
            raise ValueError("Future sources must have expected shapes and read-only mappings")
        for start in range(0,6171,cfg["evaluation_site_block"]):
            stop=min(6171,start+cfg["evaluation_site_block"])
            climate=normalized(x[start:stop],stats)
            rows=slice(si*92565+start*15,si*92565+stop*15)
            initial=np.array(y[start:stop],dtype="float32")
            for mode in MODES:
                p=forecast(models,climate,inverse(initial,mode),stats,cfg)
                predictions[mode][:,rows]=p
                if mode=="as_provided":
                    for mi in range(3):
                        np.testing.assert_array_equal(p[mi],baseline_raw[mi][rows])
            if time.perf_counter()-progress_last>=20 or stop==6171:
                status("完整未来预测",scenario=scenario,sites_done_in_scenario=stop,sites_total=6171,
                       scenario_number=si+1,scenario_count=2,models=3,input_policies=3,
                       seconds=round(time.perf_counter()-started,1))
                progress_last=time.perf_counter()
        for p in predictions.values():
            p.flush()
    # Fresh model reload, independent selected blocks at the start, middle and tail.
    del models
    torch.cuda.empty_cache()
    models=load_models(cfg)
    verification={mode:0. for mode in MODES}
    for si,scenario in enumerate(SCENARIOS):
        path=Path(cfg["test_dir"])/f"test_{scenario}.npz"
        x,y=zip_memmap(path,"test_x.npy"),zip_memmap(path,"test_y0.npy")
        for start in [0,3072,6144]:
            stop=min(start+cfg["evaluation_site_block"],6171)
            climate=normalized(x[start:stop],stats)
            rows=slice(si*92565+start*15,si*92565+stop*15)
            for mode in MODES:
                p=forecast(models,climate,inverse(y[start:stop],mode),stats,cfg)
                np.testing.assert_array_equal(p,predictions[mode][:,rows])
                verification[mode]=max(verification[mode],float(np.max(np.abs(p-predictions[mode][:,rows]))))
    status("预测完成，核验CSV与保存记录")
    means={mode:mean_prediction(p) for mode,p in predictions.items()}
    future_distribution={mode:{scenario:distribution(p[si*92565:(si+1)*92565]) for si,scenario in enumerate(SCENARIOS)} for mode,p in means.items()}
    ages=np.tile(AGES,6171*2)
    age_distribution={mode:{str(int(age)):distribution(p[ages==age]) for age in AGES} for mode,p in means.items()}
    comparisons={mode:compare(means[mode],means["as_provided"]) for mode in MODES if mode!="as_provided"}
    comparisons["R2_vs_R1"]=compare(means["inverse_7vars"],means["inverse_HA"])
    original_csv=FROZEN/"CarbonGlobe_C2_V2_anchor3_CG52814_nonnegative.csv"
    with original_csv.open(newline="",encoding="utf-8") as f:
        old_values=np.array([[float(r['height']),float(r['agb'])] for r in csv.DictReader(f)])
    np.testing.assert_array_equal(means["as_provided"],old_values)
    candidates=[]
    for key,mode,label,short in SPECS:
        filename=f"CarbonGlobe_{key}_C2_{short}_CG52814_nonnegative.csv"
        path=OUT/"delivery"/filename
        check=write_candidate(path,means[mode],Path(cfg["test_dir"])/"sample_submission.csv")
        if check["negative_count"]!=[0,0]:
            raise ValueError("Negative final output")
        with path.open(newline="",encoding="utf-8") as f:
            parsed=np.array([[float(r['height']),float(r['agb'])] for r in csv.DictReader(f)])
        np.testing.assert_array_equal(parsed,means[mode])
        np.save(OUT/"raw"/(mode+"_final_mean_scaled.npy"),means[mode],allow_pickle=False)
        item={"key":key,"mode":mode,"label":label,"filename":filename,"technical_checks":check,
              "csv_roundtrip_exact":True,"future_public_score":None,"future_accuracy_measured":False}
        write_json(OUT/"delivery"/(key+"_检查记录.json"),item)
        candidates.append(item)
    if len({v["technical_checks"]["sha256"] for v in candidates})!=2:
        raise ValueError("The two candidates are numerically identical")
    for path,before in source_metadata.items():
        stat=Path(path).stat()
        if before!={"size":stat.st_size,"mtime_ns":stat.st_mtime_ns}:
            raise ValueError("Original test source metadata changed")
    check_seal(FROZEN,seal_record["archive_manifest_sha256"])
    quota=read_json(CHAT/"outputs/Kaggle_本次提交额度.json")
    result={"finished_at":now(),"elapsed_seconds":time.perf_counter()-started,"output":str(OUT),
        "protocol":protocol,"historical_synthetic_control":control,"future_distribution":future_distribution,
        "future_distribution_by_age":age_distribution,"changes_from_original":comparisons,
        "as_provided_full_prediction_matches_frozen_C2_exactly":True,
        "fresh_reload_max_abs_difference":verification,"fresh_reload_sites_per_scenario":91,
        "source_metadata_unchanged":True,"frozen_C2_manifest_sha256":seal_record["archive_manifest_sha256"],
        "candidates":candidates,"quota":quota,"uploaded":False,"new_training_started":False,
        "reminder":"R1/R2 scores next; then full 52814-site experiments adding 15-age initial height and agb profiles"}
    write_json(OUT/"完整结果.json",result)
    report=make_report(result)
    (OUT/"结果与最后两次提交计划.md").write_text(report,encoding="utf-8")
    (OUT/"delivery"/"结果与最后两次提交计划.md").write_text(report,encoding="utf-8")
    shutil.copy2(Path(__file__),OUT/"生成与核验记录.py")
    shutil.copy2(OUT/"完整结果.json",OUT/"delivery"/"完整检查记录.json")
    files={p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!="进度.json"}
    write_json(OUT/"manifest.json",{"created_at":now(),"files":files})
    for name,digest in files.items():
        if sha(OUT/name)!=digest:
            raise ValueError("New result archive hash mismatch")
    bundle=OUT.parent/(OUT.name+"_两份CSV.zip")
    with zipfile.ZipFile(bundle,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted((OUT/"delivery").iterdir()):
            z.write(path,path.name)
    with zipfile.ZipFile(bundle) as z:
        if z.testzip() is not None:
            raise ValueError("Delivery ZIP integrity error")
    receipt={"finished_at":now(),"output":str(OUT),"delivery":str(OUT/"delivery"),"zip":str(bundle),
        "zip_sha256":sha(bundle),"manifest_sha256":sha(OUT/"manifest.json"),
        "candidates":[{k:v[k] for k in ['key','filename','label']} for v in candidates],
        "all_checks_passed":True,"original_prediction_reproduced_exactly":True,
        "uploaded":False,"new_training_started":False,"reminder":result["reminder"]}
    write_json(CHAT/"outputs/C2初态还原对照_完成记录.json",receipt)
    status("全部完成",elapsed_seconds=round(result["elapsed_seconds"],1),zip=str(bundle))
    print(json.dumps({"receipt":receipt,"future_distribution":future_distribution,"synthetic_control":control['metrics']},ensure_ascii=True,indent=2),flush=True)


if __name__=="__main__":
    main()
