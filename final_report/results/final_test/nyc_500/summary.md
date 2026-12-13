# Post-event adapter: nyc, 500 m grid, validation (July-September 2024)

Post-event cell-hours: 2672 from 58 events on 49 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd    min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline                3.852    NaN    NaN    NaN                          3.852                 1.051
flag                    3.829    NaN    NaN    NaN                          3.829                 0.560
llm                     3.427  0.082  3.307  3.672                          3.364                 0.473
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                                  delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset       reference candidate                                                        
all          baseline  flag          -0.023  -0.089    0.043                        1.00
                       llm           -0.425  -0.576   -0.286                        1.00
             flag      llm           -0.402  -0.533   -0.279                        1.00
without WNBA baseline  flag          -0.030  -0.099    0.030                        1.00
                       llm           -0.244  -0.359   -0.131                        0.95
             flag      llm           -0.214  -0.285   -0.142                        0.95
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                                  delta_MAE  ci_low  ci_high
subset       reference candidate                            
all          baseline  flag          -0.023  -0.089    0.043
                       llm           -0.488  -0.636   -0.350
             flag      llm           -0.464  -0.598   -0.341
without WNBA baseline  flag          -0.030  -0.099    0.030
                       llm           -0.295  -0.410   -0.191
             flag      llm           -0.265  -0.331   -0.198
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline  flag   llm    n
group                              
-1            3.90  3.95  3.59  668
0             5.61  5.37  4.36  668
1             3.42  3.39  3.21  668
2             2.47  2.60  2.30  668
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline  flag   llm     n
group                               
MLB           2.68  2.70  2.45  1804
MLS           3.29  3.26  3.11    88
NHL           8.24  7.31  6.65   104
WNBA          6.38  6.38  5.33   676
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  2.3986  4.5102
flag      2.3849  4.5354
llm       2.3978  4.5077
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch           holdout_mse           holdout_mse_baseline     
              mean       std        mean       std                 mean  std
variant                                                                     
llm          11.85  4.602917    0.000435  0.000004             0.000582  0.0
```
