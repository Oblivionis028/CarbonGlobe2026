# CarbonGlobe 2026

[简体中文](README.md) · English · [Research report](REPORT.en.md)

I review **Aether**'s final solution for the IEEE Big Data Cup 2026 CarbonGlobe challenge. We predicted year-40 canopy height and aboveground biomass from the initial forest state and a sequence of environmental drivers. The first LightGBM submission had a public mean squared error (MSE) of 0.275. Our final blend scored **0.055** on 15 November. [Competition](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge) · [Final submission](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055)

![Final prediction pipeline and ProfileGRU architecture](figures/01s_network_architecture.png)

I assigned 15% of the final prediction weight to a same-site age reference and retained P8 for the balance. Across 92,565 matched site–age pairs, the median absolute difference between the two scenarios decreased by about 15%. Paired simulator endpoints would allow me to evaluate the error in the scenario mean and the error in the scenario contrast separately.

In the historical simulations, I compared a 20-year extrapolation of the preceding decade's trend with a forecast that held the starting state constant. Extrapolation reduced biomass MSE by 34.6% at an initial age of one year and increased it by 134.1% at 500 years. [Geographic error map](figures/06_geographic_error_atlas.png)

[Reproduction and vector figures](REPRODUCE.md) · [20 archived submissions](results/milestones.json)
