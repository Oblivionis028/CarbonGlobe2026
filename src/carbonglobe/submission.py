from __future__ import annotations

import csv
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .core import AGES, SCALE, SCENARIOS, now, read_json, sha256, write_json
from .data import climate_summary, combine_features, load_split, zip_memmap
from .models import Predictor, transform


def validate_file(path, sample, expected_rows=None):
    count = 0
    ids = set()
    numeric = []
    with Path(path).open(newline="", encoding="utf-8-sig") as f, Path(sample).open(newline="", encoding="utf-8-sig") as s:
        actual, reference = csv.DictReader(f), csv.DictReader(s)
        if actual.fieldnames != ["id", "height", "agb"] or reference.fieldnames != actual.fieldnames:
            raise ValueError("CSV columns must be exactly id,height,agb")
        for row, target in zip_longest(actual, reference):
            if row is None or target is None:
                raise ValueError("Submission row count differs from sample")
            if None in row or any(v is None for v in row.values()):
                raise ValueError("Malformed CSV row")
            if row["id"] != target["id"] or row["id"] in ids:
                raise ValueError("ID order mismatch or duplicate ID")
            values = [float(row["height"]), float(row["agb"])]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite submission value")
            ids.add(row["id"])
            numeric.append(values)
            count += 1
    if not count or (expected_rows is not None and count != expected_rows):
        raise ValueError(f"Expected {expected_rows} rows, got {count}")
    values = np.asarray(numeric, dtype=np.float64)
    result = {"schema_valid": True, "rows": count, "unique_ids": len(ids), "sha256": sha256(path),
              "columns": ["id", "height", "agb"],
              "scaling_check": "Cannot infer correct units from CSV values alone; verify model provenance.",
              "negative_count": (values < 0).sum(0).tolist(),
              "min": values.min(0).tolist(), "max": values.max(0).tolist(),
              "mean": values.mean(0).tolist(), "quantiles_01_50_99": np.quantile(values, [0.01, 0.5, 0.99], axis=0).tolist()}
    return result


def review_forecast_distribution(prediction, historical_reference):
    """Review heuristics across domains, not accuracy estimates or physical limits."""
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(historical_reference, dtype=np.float64)
    reference_mean = reference.mean(0)
    ratio = prediction.mean(0) / np.maximum(reference_mean, 1e-12)
    threshold = 0.01
    reference_near_zero = ((reference >= 0) & (reference < threshold)).mean(0)
    forecast_near_zero = ((prediction >= 0) & (prediction < threshold)).mean(0)
    reasons = []
    if np.any((ratio < 0.25) | (ratio > 4)):
        reasons.append("Forecast target mean differs by more than a factor of four from historical validation; review distribution collapse or inflation.")
    if np.any(forecast_near_zero > reference_near_zero + 0.20):
        reasons.append("Nonnegative near-zero forecasts exceed the historical validation rate by more than 20 percentage points; review output collapse.")
    return {"historical_validation_target_mean": reference_mean.tolist(),
            "forecast_mean_to_historical_mean_ratio": ratio.tolist(),
            "near_zero_threshold_scaled": threshold,
            "historical_nonnegative_near_zero_fraction": reference_near_zero.tolist(),
            "forecast_nonnegative_near_zero_fraction": forecast_near_zero.tolist(),
            "interpretation": "Historical and future distributions can differ. These are review flags, not official rules or proof of forecast error."}, reasons


def diagnose_draft(config, run, path):
    """Inspect covariate shift and extrapolation; never change predicted values."""
    path, run = Path(path).resolve(), Path(run).resolve()
    report = read_json(path.with_suffix(".json"))
    if report["sha256"] != sha256(path):
        raise ValueError("Candidate was changed since generation")
    model_metrics = read_json(run / "metrics.json")
    if report["model_sha256"] != model_metrics["model_sha256"]:
        raise ValueError("Candidate does not belong to this model")
    predictor = Predictor(run, device=config["device"] if read_json(run / "model.json")["kind"] == "mlp" else "cpu")
    per_scenario = {}
    for scenario in SCENARIOS:
        archive = Path(config["test_dir"]) / f"test_{scenario}.npz"
        x, initial = zip_memmap(archive, "test_x.npy"), zip_memmap(archive, "test_y0.npy")
        selected = np.unique(np.linspace(0, len(x) - 1, 128, dtype=int))
        maximum = np.zeros(416)
        beyond8, total = 0, 0
        for start in range(0, len(selected), 16):
            ids = selected[start:start + 16]
            features = combine_features(climate_summary(x[ids]), np.array(initial[ids], dtype=np.float32))
            z = np.abs(transform(predictor.feature_values(features), predictor.mean, predictor.std))
            maximum = np.maximum(maximum, z.max(0))
            beyond8 += int((z > 8).sum())
            total += z.size
        top = np.argsort(maximum)[-10:][::-1]
        per_scenario[scenario] = {"sample_sites": len(selected), "max_abs_feature_z": float(maximum.max()),
                                  "element_fraction_abs_z_gt8": beyond8 / total,
                                  "top_features": [{"feature_index_zero_based": int(j), "max_abs_z": float(maximum[j])} for j in top]}
        del x, initial
    train = load_split(predictor.meta["cache"], "train")
    low, high = train["target"].min(0), train["target"].max(0)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        prediction = np.array([[float(r["height"]), float(r["agb"])] for r in reader])
    outside = ((prediction < low) | (prediction > high)).mean(0)
    val = load_split(predictor.meta["cache"], "val")
    output_review, output_reasons = review_forecast_distribution(prediction, val["target"])
    diagnostic = {"checked_at": now(), "feature_shift": per_scenario,
                  "training_final_target_range_scaled": {"min": low.tolist(), "max": high.tolist()},
                  "prediction_fraction_outside_train_target_range": outside.tolist(),
                  "output_distribution_review": output_review,
                  "interpretation": "Historical ranges are diagnostics, not proven future physical bounds. Predictions were not clipped; feature-shift statistics use unclipped features."}
    reasons = list(report["unresolved_reasons"])
    reasons.extend(output_reasons)
    if max(v["max_abs_feature_z"] for v in per_scenario.values()) > 20:
        reasons.append("Future summary features exceed 20 training standard deviations; review covariate shift before submission.")
    if np.max(outside) > 0.05:
        reasons.append("More than 5% of predictions for at least one target fall outside the training endpoint range; review extrapolation.")
    if any(report["negative_count"]):
        reasons.append("Negative height/agb predictions require a documented interpretation or validated postprocessing; no output clipping was applied.")
    report["model_feature_clip_z"] = predictor.clip
    report["test_initial_state_used"] = predictor.uses_initial_state
    report["initial_state_policy"] = ("Raw initial states read as provided, with no inverse normalization; standardized model features may be clipped as recorded separately."
                                      if predictor.uses_initial_state else "Not used by this model: all seven initial-state input columns and the residual base are zeroed.")
    report["unresolved_reasons"] = list(dict.fromkeys(reasons))
    report["ready_for_submission"] = not report["unresolved_reasons"]
    report["distribution_diagnostics"] = diagnostic
    write_json(path.with_suffix(".json"), report)
    markdown = path.with_suffix(".md")
    text = markdown.read_text(encoding="utf-8").split("\n## 分布与外推检查\n")[0]
    for state in ["True", "False"]:
        for label in ["技术检查允许提交", "综合检查通过"]:
            text = text.replace(f"{label}：{state}。", f"综合检查通过：{report['ready_for_submission']}。")
    text += "\n## 分布与外推检查\n\n"
    text += "历史范围只是诊断，不是已证实的未来物理边界；未修改任何预测。\n\n"
    text += f"模型标准化输入限幅：{predictor.clip}；下表检查的是限幅前输入。初始状态原始数组及输出预测未被裁剪。\n\n"
    text += f"模型使用测试初始状态：{predictor.uses_initial_state}。\n\n"
    text += "| 情景 | 抽样站点 | 最大绝对标准分数 | 特征元素绝对标准分数>8比例 |\n|---|---:|---:|---:|\n"
    for scenario, values in per_scenario.items():
        text += f"| {scenario} | {values['sample_sites']} | {values['max_abs_feature_z']:.2f} | {values['element_fraction_abs_z_gt8']:.2%} |\n"
    text += f"\n预测超出历史训练终点范围的比例：height={outside[0]:.2%}，agb={outside[1]:.2%}。\n\n"
    text += f"未来预测均值 / 历史验证目标均值：{output_review['forecast_mean_to_historical_mean_ratio']}。\n\n"
    text += f"非负近零预测比例（提交尺度小于 0.01）：{output_review['forecast_nonnegative_near_zero_fraction']}；历史验证对应比例：{output_review['historical_nonnegative_near_zero_fraction']}。\n\n"
    text += f"综合检查允许提交：{report['ready_for_submission']}。\n\n"
    text += "\n".join("- " + reason for reason in report["unresolved_reasons"]) + "\n"
    markdown.write_text(text, encoding="utf-8")
    return report


def predict_draft(config, run):
    run = Path(run).resolve()
    metadata = read_json(run / "model.json")
    metrics = read_json(run / "metrics.json")
    predictor = Predictor(run, device=config["device"] if metadata["kind"] == "mlp" else "cpu")
    root = Path(config["test_dir"])
    with (root / "sites_ssp.csv").open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["site"]:
            raise ValueError("Unexpected site table")
        sites = [int(row["site"]) for row in reader]
    if sites != list(range(6171)):
        raise ValueError("Expected 6171 sequential competition site IDs")
    output = Path(config["artifact_dir"]) / "submissions"
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"DRAFT_{run.name}.csv"
    if target.exists():
        raise FileExistsError("Candidate already exists; use its saved validation or a new run")
    temporary = target.with_suffix(".csv.tmp")
    scenario_stats = {}
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "height", "agb"])
        for scenario in SCENARIOS:
            path = root / f"test_{scenario}.npz"
            x, y0 = zip_memmap(path, "test_x.npy"), zip_memmap(path, "test_y0.npy")
            if x.shape != (6171, 40, 12, 136) or y0.shape != (6171, 15, 7):
                raise ValueError("Unexpected competition array shape")
            stats = []
            for start in range(0, len(sites), int(config["site_chunk"])):
                end = min(len(sites), start + int(config["site_chunk"]))
                initial = np.array(y0[start:end], dtype=np.float32)
                features = combine_features(climate_summary(x[start:end]), initial)
                base = (initial[:, :, :2].reshape(-1, 2) / SCALE).astype(np.float32)
                prediction = predictor.predict(features, base).reshape(end - start, 15, 2)
                stats.append(prediction.reshape(-1, 2))
                for j, site in enumerate(sites[start:end]):
                    for a, age in enumerate(AGES):
                        values = prediction[j, a]
                        writer.writerow([f"{scenario}_{site}_{age}", format(float(values[0]), ".9g"), format(float(values[1]), ".9g")])
            values = np.concatenate(stats)
            scenario_stats[scenario] = {"rows": len(values), "negative_count": (values < 0).sum(0).tolist(),
                                        "min": values.min(0).tolist(), "max": values.max(0).tolist(),
                                        "mean": values.mean(0).tolist()}
            del x, y0
    result = validate_file(temporary, root / "sample_submission.csv", expected_rows=185130)
    temporary.replace(target)
    reasons = []
    if predictor.uses_initial_state and not config["test_initial_state_semantics_confirmed"]:
        reasons.append("Test initial-state negative values / preparation semantics remain unconfirmed; values were used as provided.")
    if metrics["improvement_vs_persistence"] <= 0:
        reasons.append("Model did not beat local persistence reference.")
    if not metrics["full_official_split"]:
        reasons.append("Model did not use the full official train/validation split.")
    result.update({"created_at": now(), "file": str(target), "run": str(run), "scenario_stats": scenario_stats,
                   "model_sha256": metrics["model_sha256"], "local_validation_score": metrics["validation"]["score"],
                   "pipeline_output_scale": SCALE.tolist(), "pipeline_already_scaled": True,
                   "initial_state_policy": "Raw initial states read as provided, with no inverse normalization; standardized model features may be clipped as recorded separately.",
                   "model_feature_clip_z": predictor.clip,
                   "test_initial_state_used": predictor.uses_initial_state,
                   "ready_for_submission": not reasons, "unresolved_reasons": reasons,
                   "uploaded": False, "submission_authorization_required": True})
    write_json(target.with_suffix(".json"), result)
    lines = ["# 首次提交候选检查", "", f"时间：{now()}", "", f"文件：`{target.name}`", "",
             f"格式检查通过：{result['schema_valid']}；行数：{result['rows']}。", "",
             f"本地验证 MSE：{result['local_validation_score']:.9f}，不是公开榜成绩。", "",
             f"SHA-256：`{result['sha256']}`", "", f"技术检查允许提交：{result['ready_for_submission']}。", "",
             "此文件为本地草稿，未上传。正式提交需另获用户授权。", ""]
    if reasons:
        lines += ["尚未解决：", "", *["- " + reason for reason in reasons], ""]
    lines += ["| 情景 | 行数 | height 负预测数 | agb 负预测数 |", "|---|---:|---:|---:|"]
    lines += [f"| {name} | {v['rows']} | {v['negative_count'][0]} | {v['negative_count'][1]} |" for name, v in scenario_stats.items()]
    target.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return diagnose_draft(config, run, target)
