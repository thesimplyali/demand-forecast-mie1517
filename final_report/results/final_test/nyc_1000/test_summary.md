# Post-event adapter: nyc, 1000 m grid, TEST (October-December 2024), scored once

Post-event cell-hours: 976 from 68 events on 54 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd    min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline               14.161    NaN    NaN    NaN                         14.161                 3.705
flag                   14.134    NaN    NaN    NaN                         14.134                -1.363
llm                    12.203  0.206  11.88  12.82                         11.966                 1.126
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                                  delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset       reference candidate                                                        
all          baseline  flag          -0.027  -0.544    0.431                         1.0
                       llm           -1.957  -2.458   -1.449                         1.0
             flag      llm           -1.930  -2.502   -1.341                         1.0
without WNBA baseline  flag           0.013  -0.469    0.509                         0.0
                       llm           -1.862  -2.362   -1.380                         1.0
             flag      llm           -1.875  -2.470   -1.282                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                                  delta_MAE  ci_low  ci_high
subset       reference candidate                            
all          baseline  flag          -0.027  -0.544    0.431
                       llm           -2.194  -2.684   -1.679
             flag      llm           -2.167  -2.739   -1.572
without WNBA baseline  flag           0.013  -0.469    0.509
                       llm           -2.087  -2.582   -1.616
             flag      llm           -2.100  -2.689   -1.504
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline   flag    llm    n
group                                
-1           14.94  13.82  12.67  244
0            20.07  17.59  14.17  244
1            12.57  14.72  12.73  244
2             9.06  10.41   8.30  244
```

## MAE by league (seed-averaged forecasts)

```
forecast                  baseline   flag    llm    n
group                                                
MLB                           5.71   5.45   4.83  112
NBA                          12.86  12.78  10.53  464
NHL                          18.60  18.45  15.96  288
WNBA                         27.24  26.44  22.97   48
college football              2.79   2.75   3.02   32
convention or trade show     14.41  18.16  14.32   32
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  4.1133  8.1755
flag      4.1036  8.1999
llm       4.1093  8.1593
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch           holdout_mse           holdout_mse_baseline     
              mean       std        mean       std                 mean  std
variant                                                                     
llm           11.9  5.320269    0.000367  0.000005             0.000468  0.0
```
