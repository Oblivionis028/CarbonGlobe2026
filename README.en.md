# CarbonGlobe 2026

[简体中文](README.md) · English

Team **Aether** won **Second Prize** in the 2026 IEEE Big Data Cup AI Emulation Challenge.

<p align="center">
  <a href="docs/awards/IEEE_Big_Data_Cup_2026_Award_Top2.pdf">
    <img src="docs/awards/IEEE_Big_Data_Cup_2026_Award_Top2.png" width="528" alt="Second Prize certificate for Yuxuan Luo and Zizhe Feng in the 2026 IEEE Big Data Cup AI Emulation Challenge">
  </a><br>
  Yuxuan Luo and Zizhe Feng<br>
  December 17, 2026 · <a href="docs/awards/IEEE_Big_Data_Cup_2026_Award_Top2.pdf">Certificate (PDF)</a>
</p>

We used initial forest states and future environmental sequences to predict year-40 canopy height and aboveground biomass (AGB) under SSP1-2.6 and SSP5-8.5. Training targets came from CarbonGlobe's Ecosystem Demography simulations.

- The organizers selected Aether as **one of eight finalists** after rerunning the submitted models on a held-out test set.
- **0.055 normalized MSE on the Kaggle public leaderboard.** The first LightGBM baseline scored 0.275. The final blend was submission `58366747`. [Final release](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055) · [Submission record](docs/history/2026-11-15/reports/2026-11-15_0.055官方成绩和提交时间核验.md)

## Team Aether

| Member | Affiliation |
| --- | --- |
| [Luo Yuxuan (罗宇轩)](https://github.com/Oblivionis028) | School of Life Sciences, Hainan Normal University |
| Feng Zizhe (冯子哲) | Hubei University of Arts and Science, 湖北科创学院（隆中） |

## Final solution

How tall will the canopy of a 20-year-old forest be at age 60, and how much aboveground biomass will it hold? We combine two estimates for each target.

- **The model forecast contributes 85%.** LightGBM uses climate summaries, while GRUs and Transformers process monthly environmental data. We combined 19 forecasts into a weighted blend (LB3), rescaled canopy height (P1), then jointly calibrated both targets (P8).
- **The same-site age reference contributes 15%.** The test data provide initial forest states at 15 ages per site. To estimate the reference at age 60, we interpolate between the initial values at ages 50 and 70 on a log-age scale.

![The LB3 blend of 19 forecasts passes through P1 height rescaling and P8 joint calibration. The final forecast combines 85% P8 and 15% same-site age reference.](docs/figures/architecture/overview.svg)

[View all five figures (PDF)](docs/figures/architecture/CarbonGlobe-2026-Figures.pdf) · [Model settings and blend weights](research/final_report/results/model_architecture.json)

| Stage | Kaggle public MSE ↓ |
| --- | ---: |
| First LightGBM baseline | 0.275 |
| Equal blend of multi-age LightGBM and GRU | 0.088 |
| LB3 blend | 0.064 |
| P1 canopy height rescaling | 0.062 |
| P8 joint calibration | 0.056 |
| Final P8 and age-reference blend | **0.055** |

We used public leaderboard feedback to select blends and calibrate forecasts. Each historical experiment documents its evaluation split, forecast period, and error measure.

### Model architectures and age reference

The three models below predict changes in canopy height and aboveground biomass. We add each predicted change to the corresponding scaled initial value. The models differ in how they process 40 years of environmental data.

<details>
<summary><strong>LightGBM</strong> · Separate tree ensembles for height and biomass</summary>

We summarize each of the 136 environmental variables by its mean, trend and seasonality. We combine these 408 features with seven initial state variables, a log transform of starting age and 30 height and biomass values across 15 ages. Two tree ensembles use the same 446 features to predict changes in height and biomass separately.

![Two LightGBM ensembles use the same 446 features to estimate changes in canopy height and aboveground biomass separately.](docs/figures/architecture/lightgbm.svg)

[Feature construction](src/carbonglobe/profile_data.py) · [Model training](src/carbonglobe/profile_lgb.py)

</details>

<details>
<summary><strong>ProfileGRU</strong> · Monthly inputs and yearly state updates</summary>

A monthly GRU reads 12 months in sequence. Its final hidden state summarizes the environmental conditions for that year. Starting from the initial forest state, a second GRU updates its hidden state each year using the annual summary and the site's age profile.

![A 128-unit monthly GRU encodes each year of environmental data. A 256-unit annual GRU updates its state over 40 years.](docs/figures/architecture/profile-gru.svg)

[Model definition](src/carbonglobe/profile_gru.py) · [Annual recurrence](src/carbonglobe/v2_closeout.py)

</details>

<details>
<summary><strong>ProfileTransformer</strong> · Full attention within years and causal attention across years</summary>

Each month can attend to all 12 months in its year. We average the monthly representations and add information about the initial forest state, stand age and time. The annual encoder uses causal attention, so each year can attend only to itself and earlier years.

![A square grid shows full attention across 12 months. A triangular grid shows causal attention across 40 years.](docs/figures/architecture/profile-transformer.svg)

[Model definition](src/carbonglobe/transformer.py) · [Training configuration](configs/v3_transformer.json)

</details>

<details>
<summary><strong>Same-site age reference</strong> · Estimating a value at age 60 from ages 50 and 70</summary>

At site 2306 under SSP1-2.6, interpolation on the log-age axis gives 45.8% weight to age 50 and 54.2% to age 70. The resulting reference for scaled canopy height is 0.5599. Combining the P8 forecast of 0.7715 (85%) with this reference (15%) gives a final prediction of **0.7398**. We apply the same calculation to aboveground biomass.

![Initial canopy heights at site 2306, the interpolated value at age 60 and the final predictions for both targets.](docs/figures/architecture/age-reference.svg)

[Interpolation and blending code](docs/history/2026-11-15/scripts/github_release_anchor15_replay.py) · [Replay the final submission](docs/final_replay.md)

</details>

## Reproduce and explore

| Start here | What you can check |
| --- | --- |
| [Replay the final blend](docs/final_replay.md) | Rebuild all 185,130 rows using the archived P8 predictions and official initial states, then compare the SHA-256 digest |
| [English technical report](research/final_report/REPORT.en.md) · [中文报告](research/final_report/REPORT.zh.md) | Model architecture, scenario contrasts, and historical results by age and geographic block |
| [Reproduce the report figures](research/final_report/REPRODUCE.md) | Redraw the seven figures in the technical report from bundled summaries or recompute analyses from official inputs |
| [Twenty milestones](docs/history/2026-11-15/reports/2026-11-15_GitHub公榜里程碑发布记录.md) · [Releases](https://github.com/Oblivionis028/CarbonGlobe2026/releases) | Archived submissions, public scores, sources, and timestamps |
| [Earlier training workflow](docs/baseline_workflow.md) · [Experiment archive](docs/history/README.md) · [Changelog](CHANGELOG.md) | Historical baselines, training commands, and experiment notes |

## References

1. Z. Wang et al. *CarbonGlobe: A Global-Scale, Multi-Decade Dataset and Benchmark for Carbon Forecasting in Forest Ecosystems*. NeurIPS 2025, Datasets and Benchmarks Track. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0b82662b6c32e887bb252a74d8cb2d5e-Abstract-Datasets_and_Benchmarks_Track.html) · [Dataset](https://huggingface.co/datasets/ai-spatial/CarbonGlobe) · [Baseline code](https://github.com/zhwang0/carbon-globe)
2. L. Ma et al. *Global evaluation of the Ecosystem Demography model (ED v3.0)*. Geoscientific Model Development, 15(5), 1971–1994, 2022. [Paper](https://gmd.copernicus.org/articles/15/1971/2022/)
3. G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 2017. [Paper](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
4. K. Cho et al. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP 2014, 1724–1734. [GRU paper](https://aclanthology.org/D14-1179/)
5. A. Vaswani et al. *Attention Is All You Need*. NeurIPS 2017. [Transformer paper](https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
6. IEEE Big Data Cup 2026. *AI Emulation Challenge*. [Kaggle competition](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge)
7. Lucas Bruzzone. *CarbonGlobe: from 0.142 to 0.060*. [Kaggle notebook on leaderboard blending](https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060)
8. Francisco Angulo de Lafuente (Agnuxo1). *Technical report — IEEE BigData Cup 2026, AI Emulation Challenge (CarbonGlobe)*. 2026. [Age-reference report](https://github.com/Agnuxo1/carbonglobe-emulator-2026/blob/master/TECHNICAL_REPORT.md) · [Code](https://github.com/Agnuxo1/carbonglobe-emulator-2026)
