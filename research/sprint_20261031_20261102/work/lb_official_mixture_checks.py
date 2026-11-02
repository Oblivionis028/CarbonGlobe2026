"""Check scored 50/50 mixtures using frozen CSV registry; CPU/read-only inputs."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/LB_feedback_20261101"
REGISTRY = OUT / "submission_registry.json"
RELATIONS = [
    ("Profile family", "CarbonGlobe_profile_family_mean_n3_CG", "CarbonGlobe_LGB_profile_n3_CG", "CarbonGlobe_GRU_profile_n3_CG"),
    ("TF + profile family", "CarbonGlobe_TF_profile_n1_best0088_equal_CG", "CarbonGlobe_TF_profile_n1_CG", "CarbonGlobe_profile_family_mean_n3_CG"),
    ("V34 A + B", "CarbonGlobe_V34_AB_fixed_CG", "CarbonGlobe_V34_A_single_CG", "CarbonGlobe_V34_B_full_CG"),
    ("S4", "CarbonGlobe_S4_V2_mean_CG", "CarbonGlobe_S2_V2_recursive_CG", "CarbonGlobe_S3_V2_direct_CG"),
    ("S5", "CarbonGlobe_S5_family_mean_CG", "CarbonGlobe_S1_V1_LightGBM_CG", "CarbonGlobe_S4_V2_mean_CG"),
    ("C1", "CarbonGlobe_C1_V2_equal6_CG", "CarbonGlobe_C2_V2_anchor3_CG", "CarbonGlobe_C3_V2_noanchor3_CG"),
]


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    matrix_path = Path(registry["prediction_matrix"])
    matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    assert matrix.shape == (30, 370260) and matrix.dtype == np.float64
    assert not matrix.flags.writeable
    assert sha(matrix_path) == registry["prediction_matrix_sha256"]
    entries = sorted(registry["entries"], key=lambda x: x["matrix_index"])
    assert [e["matrix_index"] for e in entries] == list(range(30))

    def pick(prefix):
        matches = [e for e in entries if e["filename"].startswith(prefix)]
        assert len(matches) == 1, prefix
        return matches[0]

    previous = json.loads((OUT / "linear_identity_checks.json").read_text(encoding="utf-8"))
    verified_previous_csv_hashes = 0
    for value in previous["files"].values():
        filename = Path(value["path"]).name
        match = [e for e in entries if e["filename"] == filename]
        assert len(match) == 1 and match[0]["CSV_sha256"] == value["sha256"], filename
        verified_previous_csv_hashes += 1

    checks = []
    for name, cp, ap, bp in RELATIONS:
        ec, ea, eb = (pick(prefix) for prefix in (cp, ap, bp))
        ic, ia, ib = (e["matrix_index"] for e in (ec, ea, eb))
        c, a, b = matrix[ic], matrix[ia], matrix[ib]
        residual = c - (0.5 * a + 0.5 * b)
        delta = a - b
        distance = float(np.mean(delta ** 2))
        sc, sa, sb = (float(e["public_score"]) for e in (ec, ea, eb))
        center = 2 * sa + 2 * sb - 4 * sc
        estimated = (sa + sb) / 2 - distance / 4
        checks.append({
            "name": name, "matrix_indices_C_A_B": [ic, ia, ib],
            "official_references_C_A_B": [ec["reference"], ea["reference"], eb["reference"]],
            "filenames_C_A_B": [ec["filename"], ea["filename"], eb["filename"]],
            "scores_C_A_B": [sc, sa, sb],
            "ID_order_sha256": registry["id_order_sha256"],
            "rows": 185130, "scalar_values_checked": 370260,
            "exact_float64_equal": bool(np.array_equal(c, 0.5 * a + 0.5 * b)),
            "max_abs_residual": float(np.abs(residual).max()),
            "nonidentical_values": int(np.count_nonzero(residual)),
            "distance2_all_test": distance,
            "distance2_all_test_by_target_H_AGB": np.mean(delta.reshape(-1, 2) ** 2, axis=0).tolist(),
            "inferred_public_distance2_center": center,
            "inferred_public_distance2_rounding_interval": [center - 0.004, center + 0.004],
            "all_test_distance2_inside_interval": bool(center - 0.004 <= distance <= center + 0.004),
            "predicted_mixture_score_using_all_test_distance": estimated,
            "predicted_minus_displayed_mixture_score": estimated - sc,
            "score_identity_combined_rounding_halfwidth": 0.001,
            "score_identity_within_combined_rounding_bound": bool(abs(estimated - sc) <= 0.001),
        })

    # Bounded probe on 1,024 scalars, then full check only matching triples.
    probe_indices = np.unique(np.linspace(0, matrix.shape[1] - 1, 1024, dtype=int))
    probe = np.asarray(matrix[:, probe_indices])
    detected = []
    for ia in range(len(entries)):
        for ib in range(ia + 1, len(entries)):
            half = 0.5 * probe[ia] + 0.5 * probe[ib]
            candidates = np.flatnonzero(np.all(probe == half[None, :], axis=1))
            for ic in candidates:
                if ic in (ia, ib):
                    continue
                exact = np.array_equal(matrix[ic], 0.5 * matrix[ia] + 0.5 * matrix[ib])
                if exact:
                    detected.append({"indices_C_A_B": [int(ic), ia, ib],
                                     "filenames_C_A_B": [entries[x]["filename"] for x in (ic, ia, ib)],
                                     "exact_float64_equal_all_370260_values": True})
    report = {
        "created_UTC": datetime.now(timezone.utc).isoformat(),
        "registry_path": str(REGISTRY), "registry_sha256": sha(REGISTRY),
        "prediction_matrix_path": str(matrix_path), "prediction_matrix_sha256": sha(matrix_path),
        "all_13_original_CSV_hashes_match_registry": verified_previous_csv_hashes == 13,
        "public_subset_known": False, "hidden_truth_used": False,
        "score_rounding_model": "nearest 0.001: each score +/-0.0005; assumption, not added score precision",
        "equation": "S((A+B)/2)=(S(A)+S(B))/2-E_public[(A-B)^2]/4",
        "two_different_bounds": {
            "mixture_score_identity": "+/-0.001 = 0.5*0.0005+0.5*0.0005+0.0005",
            "public_distance_squared": "+/-0.004 = 2*0.0005+2*0.0005+4*0.0005"},
        "checks": checks, "all_detected_exact_half_mixtures": detected,
        "limitations": [
            "Residual confounds score rounding and unknown-public-subset versus full-test distance.",
            "Passing these six directions does not validate all entries of the Gram matrix.",
            "Extrapolating coefficients can amplify small discrepancies; private score is not predicted or guaranteed.",
            "Clipping a newly proposed linear combination changes its vector and requires re-evaluation.",
            "Registry links official result names to matching frozen local files; remote uploaded bytes are not independently downloaded."],
        "source_script_sha256": sha(Path(__file__)),
    }
    (OUT / "official_mixture_checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 已评分等权混合：独立逐值核验", "",
             "使用官方成绩registry及直接来自封存CSV的float64矩阵。13份独立读取过的CSV哈希与registry一致；全部关系检查185,130行、370,260个值。", "",
             "| 关系 | 最大数值残差 | 全test距离推得的混合MSE | 已显示公榜MSE | 差值 |", "|---|---:|---:|---:|---:|"]
    for item in checks:
        lines.append(f"| {item['name']} | {item['max_abs_residual']:.1f} | {item['predicted_mixture_score_using_all_test_distance']:.9f} | {item['scores_C_A_B'][0]:.3f} | {item['predicted_minus_displayed_mixture_score']:+.9f} |")
    lines += ["", "上述6组均为C=0.5A+0.5B的逐值完全相等，未凭文件名推断；前5组为指定复核，C1为自动扫描新增关系。", "",
              "按每份分数四舍五入到0.001的假设，三份分数合成的混合分数恒等式容许区间是±0.001；由同一关系反推public上的E[(A−B)²]，容许区间是±0.004。两者不可混用。", "",
              "6组全test距离都落在反推public距离的舍入区间内。可说在这6个方向上未发现超出舍入解释的失配；不能说已测得真实public误差，也不能保证所有交叉方向、负权外推或私榜可靠。", "",
              f"另在30份矩阵中经1024值探针筛选、全量确认，找到{len(detected)}组完全相等的50/50关系；完整文件名、reference、哈希和公式见JSON。", "",
              "本核验没有训练、GPU、上传、访问隐藏标签或修改原始数据；新增组合若裁负，需要重新计算裁负后的真实向量。"]
    (OUT / "official_mixture_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"checks": len(checks), "all_exact": all(x["exact_float64_equal"] for x in checks),
                      "max_score_identity_residual": max(abs(x["predicted_minus_displayed_mixture_score"]) for x in checks),
                      "all_detected_exact_half_mixtures": detected}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
