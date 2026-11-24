# CarbonGlobe 2026

[简体中文](README.md) · English · [Research report](REPORT.en.md)

This is my entry for the IEEE Big Data Cup 2026 CarbonGlobe challenge. Given a forest's initial state and a sequence of environmental drivers, the model predicts canopy height and aboveground biomass at year 40. The first LightGBM submission had a public mean squared error (MSE) of 0.275. The blend archived on 15 November scored **0.055**. [Competition](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge) · [Final submission](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055)

![Final prediction pipeline and ProfileGRU architecture](figures/01s_network_architecture.png)

For the final submission, I replaced 15% of the P8 prediction with a same-site age reference. Across 92,565 matched site–age pairs, the median absolute difference between the two scenarios fell by about 15%. With paired simulator targets, the next check would score the mean of the two scenarios and their difference separately.

In the historical simulations, carrying the previous decade's trend forward by 20 years reduced biomass MSE by 34.6% in the one-year initial-age group, compared with holding the initial forecast state constant. In the 500-year group the same rule increased MSE by 134.1%. [Geographic error map](figures/06_geographic_error_atlas.png)

[Reproduction and vector figures](REPRODUCE.md) · [20 archived submissions](results/milestones.json)
