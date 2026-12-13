# Post-event adapter: toronto, 500 m grid, TEST (October-December 2024), scored once

Post-event cell-hours: 1948 from 45 events on 42 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd    min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline                3.234    NaN    NaN    NaN                          3.234                 0.871
flag                    3.290    NaN    NaN    NaN                          3.290                 0.357
llm                     3.076  0.028  3.023  3.144                          3.054                 0.372
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                            delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset reference candidate                                                        
all    baseline  flag           0.055   0.005    0.107                         0.0
                 llm           -0.158  -0.217   -0.100                         1.0
       flag      llm           -0.214  -0.281   -0.147                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                            delta_MAE  ci_low  ci_high
subset reference candidate                            
all    baseline  flag           0.055   0.005    0.107
                 llm           -0.181  -0.236   -0.127
       flag      llm           -0.236  -0.301   -0.173
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline  flag   llm    n
group                              
-1            2.74  2.91  2.73  487
0             4.83  4.63  3.97  487
1             2.98  3.13  3.01  487
2             2.39  2.48  2.51  487
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline  flag   llm     n
group                               
CFL           4.15  4.43  4.19    72
MLS           9.31  9.38  9.29    72
NBA           2.56  2.60  2.35   792
NHL           3.27  3.31  3.08  1012
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  0.7097  1.7360
flag      0.7258  1.7631
llm       0.7093  1.7335
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch           holdout_mse           holdout_mse_baseline     
              mean       std        mean       std                 mean  std
variant                                                                     
llm          23.55  5.529585    0.001456  0.000014             0.001888  0.0
```
