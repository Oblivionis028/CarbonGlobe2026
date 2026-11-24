# 公开成绩记录：截至2026年11月2日

我按已核对的36条实际提交反馈整理本表。MSE 越低越好；这些记录已参与模型选择，不属于独立研究测试。排名与实时额度不由本表推断。

| 记录编号 | 提交文件 | 实际公开 MSE |
|---:|---|---:|
| 57634507 | `CarbonGlobe_V1.0.1_LightGBM_nonnegative.csv` | 0.275 |
| 57664190 | `CarbonGlobe_S1_V1_LightGBM_CG52814_nonnegative.csv` | 0.277 |
| 57664200 | `CarbonGlobe_S2_V2_recursive_CG52814_nonnegative.csv` | 0.186 |
| 57664211 | `CarbonGlobe_S3_V2_direct_CG52814_nonnegative.csv` | 0.171 |
| 57664218 | `CarbonGlobe_S4_V2_mean_CG52814_nonnegative.csv` | 0.172 |
| 57664228 | `CarbonGlobe_S5_family_mean_CG52814_nonnegative.csv` | 0.184 |
| 57703082 | `CarbonGlobe_C1_V2_equal6_CG52814_nonnegative.csv` | 0.168 |
| 57703085 | `CarbonGlobe_C2_V2_anchor3_CG52814_nonnegative.csv` | 0.165 |
| 57703095 | `CarbonGlobe_C3_V2_noanchor3_CG52814_nonnegative.csv` | 0.175 |
| 57704583 | `CarbonGlobe_R1_C2_y0_inverse_HA_CG52814_nonnegative.csv` | 0.131 |
| 57704586 | `CarbonGlobe_R2_C2_y0_inverse_7vars_CG52814_nonnegative.csv` | 0.128 |
| 57723300 | `CarbonGlobe_GRU_control_n3_CG52814_R2initial_nonnegative.csv` | 0.131 |
| 57723309 | `CarbonGlobe_GRU_profile_n3_CG52814_R2initial_nonnegative.csv` | 0.117 |
| 57723312 | `CarbonGlobe_LGB_profile_n3_CG52814_R2initial_nonnegative.csv` | 0.106 |
| 57723320 | `CarbonGlobe_profile_family_mean_n3_CG52814_R2initial_nonnegative.csv` | 0.088 |
| 57732815 | `CarbonGlobe_TF_profile_n1_best0088_equal_CG52814_R2initial_nonnegative.csv` | 0.096 |
| 57756839 | `CarbonGlobe_U2_C3_inverse7_n3_CG52814_nonnegative.csv` | 0.131 |
| 57756843 | `CarbonGlobe_U1_S2_inverse7_CG52814_nonnegative.csv` | 0.156 |
| 57756847 | `CarbonGlobe_TF_profile_n1_CG52814_R2initial_nonnegative.csv` | 0.124 |
| 57768939 | `CarbonGlobe_V31_B_varied_replace1_CG52814_R2initial_nonnegative.csv` | 0.088 |
| 57769200 | `CarbonGlobe_V31_A_fixed_replace1_CG52814_R2initial_nonnegative.csv` | 0.088 |
| 57793894 | `CarbonGlobe_V33_age_attention_seed26_CG52814_R2initial_nonnegative.csv` | 0.120 |
| 57793908 | `CarbonGlobe_V33_F4height_keep0088AGB_CG52814_R2initial_nonnegative.csv` | 0.085 |
| 57823138 | `CarbonGlobe_V34_B_full_CG52814_R2initial_nonnegative.csv` | 0.086 |
| 57823141 | `CarbonGlobe_V34_A_single_CG52814_R2initial_nonnegative.csv` | 0.119 |
| 57823149 | `CarbonGlobe_V34_AB_fixed_CG52814_R2initial_nonnegative.csv` | 0.094 |
| 57823545 | `CarbonGlobe_V34_T1_new_AGBtree_keep_old_GRU_CG52814_R2initial_nonnegative.csv` | 0.087 |
| 57827509 | `CarbonGlobe_G1_oldAGBtree_newGRU3_keep0085height_CG52814_R2initial_nonnegative.csv` | 0.085 |
| 57857279 | `CarbonGlobe_NC1_AGB_noCO2_seed26_keep0085height_CG52814_R2initial_nonnegative.csv` | 0.084 |
| 57859092 | `CarbonGlobe_NCW5_AGB_noCO2_seed26_CG52814_R2initial_nonnegative.csv` | 0.084 |
| 57860811 | `CarbonGlobe_LB1_publicFeedback30_convex_nonnegative.csv` | 0.071 |
| 57861343 | `CarbonGlobe_LB2_publicFeedback31_bounded_nonnegative.csv` | 0.068 |
| 57871428 | `CarbonGlobe_LB3_RoundingAware32_nonnegative.csv` | 0.064 |
| 57893976 | `CarbonGlobe_LB4_XGB174_probe25_with_LB3_nonnegative.csv` | 0.066 |
| 57894368 | `CarbonGlobe_LB5_XGB25_AGBonly_keep0064height_nonnegative.csv` | 0.065 |
| 57895191 | `CarbonGlobe_LB6_DHT1_probe15_with_LB3_nonnegative.csv` | 0.068 |

当前最佳：LB3，编号57871428，0.064。机器可读记录见[公开成绩索引](../research/20261102_route_review/public_scores.json)。
当前最佳的权重与处理顺序见[融合配置](../research/20261102_route_review/best_blend.json)。完整成员预测保留在本地，未上传。
