# Stand age and scenario contrasts in CarbonGlobe 2026

[Project home](README.en.md) · [中文报告](REPORT.zh.md)

[Luo Yuxuan (罗宇轩)](https://github.com/Oblivionis028) · 17 November 2026

For the final submission on 15 November, I used P8 as the base forecast and assigned 15% of the prediction weight to a same-site age reference. The displayed public MSE decreased from 0.056 to 0.055. I paired the two scenarios by site and initial age and found that the median absolute scenario contrast decreased for both targets. [P8 submission](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-p8-joint-0056) · [Final submission](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055)

## How the forecasts were combined

The challenge asks for year-40 canopy height and aboveground biomass (AGB) under SSP1-2.6 and SSP5-8.5. The score averages squared errors after dividing height by 10.90645 and AGB by 3.39567. The first LightGBM submission had a public MSE of 0.275. One early drop in Figure 1 came from the test inputs. With the C2 models and blend weights fixed, applying an empirical inverse transform to initial height and AGB moved the score from 0.165 to 0.131. Extending it to all seven ecosystem variables brought the score to 0.128. [Competition](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge) · [CarbonGlobe dataset paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0b82662b6c32e887bb252a74d8cb2d5e-Abstract-Datasets_and_Benchmarks_Track.html) · [Submission records](results/milestones.json)

![Public scores for 20 archived submissions and final blend weights](figures/01_score_and_blend.png)

**Figure 1.** The 20 selected submissions are evenly spaced in submission order. MSE is shown on a logarithmic scale. Dates are in Beijing time. [SVG](figures/01_score_and_blend.svg)

I calibrated the archived model outputs using public leaderboard feedback to obtain P8. For the age-reference branch, I interpolated between known initial states at different ages within each site. I evaluated the interpolation at the starting age plus 40 years on a log-age axis and used the nearest boundary value outside the interpolation range. The final forecast weights the branches 85:15. ProfileGRU is one of the models in the upstream ensemble. It takes the last monthly hidden state as each year's environmental representation. The annual recurrent cell advances the state, and the prediction head estimates changes that are added to initial height and AGB. [Public age-reference implementation](https://github.com/Agnuxo1/carbonglobe-emulator-2026/blob/master/TECHNICAL_REPORT.md) · [Architecture and source records](results/model_architecture.json)

![Archived prediction pipeline and ProfileGRU network architecture](figures/01s_network_architecture.png)

**Model architecture.** (a) ProfileGRU unfolded over annual steps. The dashed edge adds scaled initial height and biomass to the predicted changes. (b) Calibrated ensemble forecasts and the same-site age reference enter the final 85:15 blend. Layer dimensions were checked against the saved weights. [SVG](figures/01s_network_architecture.svg)

## What changed across scenarios

I paired the predictions from 6,171 locations by site and initial age, giving 92,565 pairs. The contrast is the SSP5-8.5 prediction minus the SSP1-2.6 prediction, in the normalized submission units.

| Year-40 target | P8 median absolute contrast | Final blend | Reduction |
| --- | ---: | ---: | ---: |
| Canopy height | 0.02390 | 0.02030 | 15.05% |
| Aboveground biomass | 0.05915 | 0.05030 | 14.96% |

![Distribution of scenario contrasts by initial age](figures/02_scenario_by_age.png)

**Figure 2.** The top row shows the median absolute contrast. The bottom row shows the signed contrast for the final blend, with 10th–90th and 25th–75th percentile bands. [SVG](figures/02_scenario_by_age.svg) · [Group statistics](results/future_predictions.json)

The age patterns differ between targets. In the final blend, the median absolute contrast for height is 0.0329 at an initial age of 1 year and 0.0123 at 500 years. For AGB it is 0.0307 and 0.0708 at the same ages. The age reference has a small contrast in most pairs. Among pairs with an absolute contrast of at least 0.01 in both versions, the sign changes in 1 of 61,528 pairs for height and 10 of 67,699 for AGB. [Paired results](results/future_predictions.json)

![P8 scenario contrasts and the weighted contribution of the age reference](figures/03_scenario_contribution_density.png)

**Figure 3.** The horizontal axis is the P8 contrast. The vertical axis is the age-reference contrast multiplied by 0.15, its contribution to the final contrast. Near the horizontal zero line, the final contrast is approximately 85% of the original P8 contrast. [SVG](figures/03_scenario_contribution_density.svg) · [Binning methods](REPRODUCE.md)

Evaluating the accuracy of the revised scenario contrasts requires paired simulator endpoints. Let $e_{126}$ and $e_{585}$ denote the prediction errors at the same site and initial age. With equal weights for both scenarios, the paired MSE decomposes into two terms.

$$
\frac{e_{126}^2+e_{585}^2}{2}=
\left(\frac{e_{126}+e_{585}}{2}\right)^2+
\frac{(e_{585}-e_{126})^2}{4}.
$$

The first term is the squared error in the mean level across scenarios. The second is one quarter of the squared error in the contrast. Either term can increase while the total falls. Paired simulator outcomes would let us score both terms separately. To isolate the effect of the environmental drivers, both simulations would also need the same initial state. In the available inputs, 84,293 pairs (91.1%) differ by more than 10⁻⁶ in at least one initial-state variable.

## The same growth trend at different starting ages

I used linear extrapolation as a comparison in the historical Ecosystem Demography (ED) simulations. To forecast the next 20 years, I doubled the change from years 10 to 20 and added it to the forecast's starting state. Relative to holding the year-20 state constant, extrapolation reduced AGB MSE by 34.6% at an initial age of one year and increased it by 134.1% at 500 years. Pooled across ages, AGB MSE increased by 71.5%.

![Linearly extrapolated and ED-simulated changes by initial age](figures/04_historical_growth_ribbons.png)

**Figure 4.** The horizontal axis is the 20-year extrapolated change before clipping. The vertical axis is the 20-year simulated change. Bands cover the 10th–90th percentiles within bins and the diagonal marks equality. [SVG](figures/04_historical_growth_ribbons.svg)

To check whether an age-specific multiplier helps, I used 54,152 historical grid cells at 15 starting ages, holding out each of 263 geographic blocks of 10°×10° in turn. Each fit uses the same simulation period from the remaining blocks. The common and age-specific fits use identical splits and fitting rules. [Historical dataset](https://huggingface.co/datasets/ai-spatial/CarbonGlobe) · [Experimental details](REPRODUCE.md)

| 20-year forecast | Height RMSE (m) | AGB RMSE (kg C/m²) |
| --- | ---: | ---: |
| Persistence at year 20 | 2.737 | 0.921 |
| Linear extrapolation | 2.874 | 1.206 |
| Common fitted multiplier | 2.400 | 0.864 |
| Age-specific fitted multiplier | 2.180 | 0.822 |

Compared with the common multiplier, the age-specific fit reduces MSE by 17.5% for height and 9.6% for AGB. The 95% geographic-block resampling intervals are [14.6%, 20.7%] and [1.6%, 19.0%]. Against persistence, the reductions are 36.6% and 20.4%. These are results for transfer across locations within one simulation period. A separate time window would test whether the fitted multipliers carry over. [Full results and intervals](results/historical_trend.json)

![Error ratios by initial age and forecast horizon](figures/05_age_horizon_forest.png)

**Figure 5.** The age and horizon breakdown also includes the 10-year forecast. Points are MSE relative to persistence, with intervals from resampling geographic blocks. [SVG](figures/05_age_horizon_forest.svg)

![Geographic error ratios for the 20-year historical forecast](figures/06_geographic_error_atlas.png)

**Figure 6.** The maps include 222 blocks with at least 30 sites. Linear extrapolation lowers the combined error relative to persistence in 83 blocks, and age-specific fitting lowers it in 205. Height and AGB are scaled by the competition divisors and then given equal weight. [SVG](figures/06_geographic_error_atlas.svg) · [Natural Earth land polygons](https://www.naturalearthdata.com/downloads/110m-physical-vectors/110m-land/)

[Data sources, figure scripts and reproduction commands](REPRODUCE.md)
