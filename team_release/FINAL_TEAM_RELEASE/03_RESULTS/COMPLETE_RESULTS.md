# Results and interpretation

July–September 2024 development validation only. **A** is unmasked, **B** is the archived 25-cap masked system, and **C** combines the validated longer-trained reference with newly trained forward folds and boosters. All twelve forecasts share exactly 545,376 active cell-hours and the same event/control support.

## Complete comparison

Each entry is **MAE / RMSE / signed bias**. Positive bias indicates underprediction. Citywide units are departures per hour after summing the 247-cell footprint; all other entries use departures per active cell-hour. Matched scores give each of the 56 events equal weight. The full CSV includes observations, counts, phases and venues.

| System / forecast | Overall | Native exposure | Matched events | Matched controls | Outside exposure | Citywide |
| --- | --- | --- | --- | --- | --- | --- |
| A · CNN–LSTM | 5.358 / 10.654 / +0.076 | 8.450 / 15.117 / +1.945 | 8.987 / 16.013 / +2.174 | 7.152 / 12.530 / +0.675 | 5.348 / 10.637 / +0.070 | 501.428 / 785.731 / +18.819 |
| A · Calendar | 5.233 / 10.247 / -0.774 | 7.891 / 13.423 / +0.866 | 8.350 / 14.216 / +0.732 | 6.607 / 11.106 / -0.755 | 5.225 / 10.236 / -0.779 | 441.723 / 722.288 / -191.169 |
| A · Structured | 5.234 / 10.262 / -0.746 | 7.549 / 12.400 / +0.512 | 7.982 / 13.128 / +0.318 | 6.610 / 11.123 / -0.631 | 5.227 / 10.255 / -0.750 | 442.292 / 722.205 / -184.205 |
| A · Event gate | 5.356 / 10.648 / +0.075 | 7.966 / 13.774 / +1.591 | 8.440 / 14.567 / +1.759 | 7.152 / 12.530 / +0.675 | 5.348 / 10.637 / +0.070 | 501.154 / 785.107 / +18.551 |
| B · CNN–LSTM | 5.365 / 10.698 / +0.118 | 8.593 / 15.658 / +2.263 | 9.209 / 16.700 / +2.560 | 7.316 / 12.996 / +0.961 | 5.355 / 10.679 / +0.112 | 517.766 / 800.446 / +29.199 |
| B · Calendar | 5.188 / 10.415 / +0.745 | 8.145 / 14.741 / +3.606 | 8.654 / 15.694 / +3.806 | 6.913 / 12.255 / +2.101 | 5.179 / 10.399 / +0.736 | 481.636 / 756.046 / +183.936 |
| B · Structured | 5.190 / 10.399 / +0.734 | 7.658 / 13.332 / +3.265 | 8.122 / 14.184 / +3.387 | 6.931 / 12.282 / +2.092 | 5.183 / 10.389 / +0.726 | 483.068 / 757.155 / +181.312 |
| B · Event gate | 5.363 / 10.691 / +0.117 | 8.026 / 14.019 / +1.923 | 8.585 / 14.954 / +2.141 | 7.316 / 12.996 / +0.961 | 5.355 / 10.679 / +0.112 | 517.428 / 799.794 / +28.941 |
| C · CNN–LSTM | 5.194 / 10.434 / -0.250 | 8.460 / 16.478 / +2.071 | 9.019 / 17.425 / +2.149 | 7.146 / 14.069 / +0.534 | 5.184 / 10.410 / -0.257 | 492.774 / 792.967 / -61.813 |
| C · Calendar | 5.116 / 10.289 / +0.065 | 8.272 / 15.957 / +3.294 | 8.756 / 16.822 / +3.266 | 6.871 / 13.571 / +1.578 | 5.106 / 10.266 / +0.055 | 455.562 / 738.012 / +16.062 |
| C · Structured | 5.120 / 10.280 / +0.090 | 7.772 / 14.335 / +3.001 | 8.193 / 15.085 / +2.895 | 6.870 / 13.506 / +1.549 | 5.112 / 10.265 / +0.081 | 458.401 / 739.239 / +22.308 |
| C · Event gate | 5.192 / 10.427 / -0.251 | 7.916 / 14.786 / +1.778 | 8.404 / 15.627 / +1.779 | 7.146 / 14.069 / +0.534 | 5.184 / 10.410 / -0.257 | 492.602 / 792.435 / -62.035 |

![Full comparison across stages](../04_FIGURES/complete_comparison.png)

## Primary scientific contrast in System C

The development results support the incremental predictive value of structured-event features in the event-masked two-stage system. They do not establish that masking itself improves forecasting relative to the original unmasked system.

| C matched-event contrast | MAE change [95% interval] | MAE reduction % | RMSE change [95% interval] | RMSE reduction % |
| --- | --- | --- | --- | --- |
| CNN–LSTM → Calendar | -0.263 [-0.463, -0.102] | +2.92% | -0.603 [-1.143, +0.027] | +3.46% |
| Calendar → Structured | -0.562 [-0.903, -0.310] | +6.42% | -1.737 [-2.521, -0.886] | +10.32% |
| CNN–LSTM → Structured | -0.826 [-1.257, -0.490] | +9.15% | -2.340 [-3.596, -1.149] | +13.43% |

Baseline → calendar measures general residual learning. Calendar → structured isolates the added event feature block on fixed training and evaluation support. Baseline → structured combines the two. Both matched-event error estimates favored adding the event block. For both endpoints the week-block interval favors the structured forecast. These are predictive comparisons on reused development data, with 56 cases, 12 event-start weeks and heuristic schedule availability. They do not identify a causal effect of events or imply that the optimizer mask itself helps.

| C structured minus calendar | MAE change [95% interval] | RMSE change [95% interval] | Bias change |
| --- | --- | --- | --- |
| Overall | +0.004 [-0.005, +0.013] | -0.009 [-0.040, +0.025] | +0.025 |
| Native exposure | -0.500 [-0.754, -0.285] | -1.622 [-2.290, -0.807] | -0.293 |
| Matched events | -0.562 [-0.903, -0.310] | -1.737 [-2.521, -0.886] | -0.371 |
| Matched controls | -0.001 [-0.063, +0.058] | -0.064 [-0.186, +0.111] | -0.029 |
| Outside exposure | +0.006 [-0.003, +0.014] | -0.001 [-0.030, +0.030] | +0.026 |
| Citywide | +2.839 [-4.035, +10.098] | +1.227 [-6.027, +8.827] | +6.246 |

A native event-exposed row contributes little to the pooled metric because only 1,673 of 545,376 active targets are exposed. The full structured model can change outside-exposure predictions via the fitted shared splits and leaves. The gate preserves those baseline predictions exactly. Report matched controls separately from the entire outside-exposure set.

| Group | Cases | MAE change [95% interval] | RMSE change [95% interval] | Bias change |
| --- | --- | --- | --- | --- |
| Barclays Center | 11 | -1.519 [-2.119, -1.020] | -3.003 [-3.779, -2.136] | -1.359 |
| Madison Square Garden | 2 | -3.233 | -6.144 | -2.047 |
| Yankee Stadium | 43 | -0.193 [-0.247, -0.149] | -0.341 [-0.424, -0.268] | -0.040 |
| before | 56 | -0.288 [-1.135, +0.226] | -1.837 [-3.694, +0.198] | -0.533 |
| during | 56 | -0.194 [-0.267, -0.107] | -0.240 [-0.298, -0.154] | -0.322 |
| after | 56 | -0.991 [-1.484, -0.637] | -2.555 [-3.338, -1.747] | -0.233 |

System C’s structured booster had lower event MAE for 49 of 56 cases. The venue results include 43 Yankee Stadium cases and two at Madison Square Garden. Omitted intervals indicate insufficient blocks for clustered resampling. These comparisons are descriptive across multiple subgroups. Of the schedule features, `nearest_distance_km` has the highest share of fitted split gain. Split use describes the fitted trees and cannot establish which variable causes demand changes. [Fitted-feature table](fitted_feature_usage.csv)

![Paired event-feature comparisons](../04_FIGURES/event_information.png)

## Convergence, new forward errors and forecasting consequences

The cap-50 reference reached epoch 32 within 37 epochs. The within-run normalized validation MSE fell from 0.000186299 by epoch 25 to 0.000175787, a 5.64% reduction. Compared with the archived cap-25 checkpoint, pooled MAE/RMSE changed from 5.365/10.698 to 5.194/10.434, while matched-event MAE/RMSE changed from 9.209/16.700 to 9.019/17.425. The fresh seeded runs differ numerically on early epochs. Only the within-run loss comparison isolates extra epochs from those early differences.

| Forward fold | Optimizer / select / forward hours | Active cells | Scale | Excluded targets | Best epoch / epochs run | GPU seconds | Peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2023Q4 | 5639 / 720 / 2189 | 232 | 688 | 5,050 | 20 / 25 | 90.04 | 1.096 |
| 2024Q1 | 7804 / 744 / 2165 | 245 | 774 | 6,787 | 37 / 42 | 201.99 | 1.097 |
| 2024Q2 | 9988 / 725 / 2184 | 245 | 774 | 8,515 | 20 / 25 | 149.72 | 1.096 |

![Optimizer and selection convergence](../04_FIGURES/stage1_learning.png)

| Fold | B MAE / RMSE / bias | C MAE / RMSE / bias | B → C 99th-percentile absolute error |
| --- | --- | --- | --- |
| 2023Q4 | 4.251 / 8.268 / -0.824 | 4.271 / 8.432 / -0.693 | 33.86 → 35.38 |
| 2024Q1 | 3.310 / 7.120 / +0.160 | 3.208 / 6.689 / +0.227 | 28.79 → 27.40 |
| 2024Q2 | 4.954 / 9.674 / -0.143 | 4.968 / 9.705 / +0.163 | 39.85 → 40.07 |

The forward tables describe the complete eligible active fold support. The new and archived folds have the same targets, exposure and scaling rules. The changed labels are new forecast errors. The 2024 Q1 fold improved in both MAE and RMSE and reduced its 99th-percentile error. The Q4 and Q2 folds had slightly higher errors and larger tails. Those two fits ran 25 epochs because patience stopped them. The cap change allows more updates but does not guarantee them. The absolute-error tail and signed bias show effects that MAE alone can miss. [All forward distributions, including exposed and outside rows](forward_residual_distributions.csv)

![Earlier and new forward error tails](../04_FIGURES/forward_residuals.png)

| C minus B | Pooled ΔMAE / ΔRMSE | Matched-event ΔMAE / ΔRMSE | Citywide ΔMAE / ΔRMSE |
| --- | --- | --- | --- |
| CNN–LSTM | -0.171 / -0.264 | -0.191 / +0.725 | -24.993 / -7.479 |
| Calendar | -0.072 / -0.127 | +0.102 / +1.128 | -26.074 / -18.034 |
| Structured | -0.071 / -0.119 | +0.071 / +0.901 | -24.667 / -17.916 |
| Event gate | -0.171 / -0.264 | -0.182 / +0.673 | -24.825 / -7.359 |

The longer training question includes these full pipeline changes, with Stage 2 refit to its own residuals in C. Both new boosters improved pooled MAE and RMSE versus their B counterparts and both had higher matched-event errors. The lowest pooled MAE moved from B calendar to C calendar. A calendar still led pooled RMSE, and A structured still led both matched-event endpoints. At the citywide level, C’s boosters reduced mean underprediction and both aggregate errors versus their B counterparts. Citywide bias, for example, can change once same-direction local errors are summed. The tail diagnostics are descriptive rather than a diagnosis of their causes.

| Forecast | B → C citywide abs. P99 | B → C citywide signed bias |
| --- | --- | --- |
| CNN–LSTM | 3060.4 → 3172.5 | +29.2 → -61.8 |
| Calendar | 2799.9 → 3000.6 | +183.9 → +16.1 |
| Structured | 2738.1 → 3020.0 | +181.3 → +22.3 |
| Event gate | 3060.2 → 3172.4 | +28.9 → -62.0 |

![Citywide errors](../04_FIGURES/citywide_comparison.png)

## Model cost

New C forward training took **441.75 GPU seconds**, including selection. The full historical GPU totals (reference and three folds) were 486.21 s for A, 551.70 s for B and 731.32 s for C. C reuses its 289.57 s reference. The C batched reference replay processed 2,208 validation grids in 1.493 GPU seconds. C calendar and structured prediction added 0.400 and 0.681 CPU seconds, excluding design-matrix setup. The gate evaluates both boosters. Timings are hardware- and batch-specific. [Training cost](training_cost.csv) · [Inference cost](inference_cost.csv)

[Decision and freeze draft](../07_FINAL_EVALUATION/MODEL_SELECTION_AND_DECISION.md) · [Limitations](LIMITATIONS.md)
