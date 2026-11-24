# CarbonGlobe 2026

[简体中文](README.md) · English

I maintain this record of **Aether**'s entry in the CarbonGlobe AI Emulation Challenge at IEEE Big Data Cup 2026. It brings together our competition solution, experimental results, and the materials I used to reproduce the final blend.

We used initial forest states and future environmental sequences to predict year-40 canopy height and aboveground biomass (AGB) under SSP1-2.6 and SSP5-8.5. Training targets came from CarbonGlobe's Ecosystem Demography simulations.

- **Top eight in the final evaluation.** The organizers confirmed Aether as a finalist after rerunning the submitted models on a held-out test set.
- **0.055 normalized MSE on the Kaggle public leaderboard.** The first LightGBM baseline scored 0.275. The final blend was submission `58366747`. [Final release](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055) · [Submission record](docs/history/2026-11-15/reports/2026-11-15_0.055官方成绩和提交时间核验.md)

## Team Aether

| Member | Affiliation |
| --- | --- |
| [Luo Yuxuan (罗宇轩)](https://github.com/Oblivionis028) | School of Life Sciences, Hainan Normal University |
| Feng Zizhe (冯子哲) | Hubei University of Arts and Science, 湖北科创学院（隆中） |

## Final solution

We used LightGBM to predict the endpoint from climate summaries and initial states. GRU and Transformer branches processed environmental sequences. LB3 combined the forecasts, and P8 applied joint calibration to the blend. Our final prediction combines **85% P8 and 15% same-site age reference**. The reference uses original test initial states at different ages within a site and interpolates on a log-age axis to the initial stand age plus 40 years.

![Final prediction pipeline and one of its ProfileGRU branches](research/final_report/figures/01s_network_architecture.png)

| Stage | Kaggle public MSE ↓ |
| --- | ---: |
| First LightGBM baseline | 0.275 |
| Equal blend of multi-age LightGBM and GRU | 0.088 |
| LB3 blend | 0.064 |
| P8 joint calibration | 0.056 |
| Final P8 and age-reference blend | **0.055** |

We used public leaderboard feedback to select blends and calibrate forecasts. Each historical experiment documents its evaluation split, forecast period, and error measure.

## Reproduce and explore

| Start here | What you can check |
| --- | --- |
| [Replay the final blend](docs/final_replay.md) | Rebuild all 185,130 rows using the archived P8 predictions and official initial states, then compare the SHA-256 digest |
| [English technical report](research/final_report/REPORT.en.md) · [中文报告](research/final_report/REPORT.zh.md) | Model architecture, scenario contrasts, and historical results by age and geographic block |
| [Regenerate figures and analyses](research/final_report/REPRODUCE.md) | Redraw seven figures from bundled summaries or recompute analyses from official inputs |
| [Twenty milestones](docs/history/2026-11-15/reports/2026-11-15_GitHub公榜里程碑发布记录.md) · [Releases](https://github.com/Oblivionis028/CarbonGlobe2026/releases) | Archived submissions, public scores, sources, and timestamps |
| [Earlier training workflow](docs/baseline_workflow.md) · [Experiment archive](docs/history/README.md) · [Changelog](CHANGELOG.md) | Historical baselines, training commands, and experiment notes |

Sources include the [Kaggle competition](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge), the [CarbonGlobe dataset and baselines](https://github.com/zhwang0/carbon-globe), [Lucas Bruzzone’s leaderboard blend](https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060), and [Agnuxo1’s age reference](https://github.com/Agnuxo1/carbonglobe-emulator-2026).
