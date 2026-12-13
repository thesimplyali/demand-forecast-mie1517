# Post-event adapter: toronto, 500 m grid, validation (July-September 2024)

Post-event cell-hours: 2048 from 52 events on 46 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd   min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline                7.574    NaN   NaN    NaN                          7.574                 3.931
flag                    7.210    NaN   NaN    NaN                          7.210                 1.520
llm                     6.893  0.074  6.79  7.048                          6.802                 0.838
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                            delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset reference candidate                                                        
all    baseline  flag          -0.364  -0.537   -0.193                         1.0
                 llm           -0.681  -0.892   -0.447                         1.0
       flag      llm           -0.317  -0.459   -0.160                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                            delta_MAE  ci_low  ci_high
subset reference candidate                            
all    baseline  flag          -0.364  -0.537   -0.193
                 llm           -0.772  -0.989   -0.541
       flag      llm           -0.408  -0.555   -0.255
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline  flag   llm    n
group                              
-1            8.41  7.85  7.12  512
0             9.76  8.83  7.83  512
1             7.01  6.90  6.92  512
2             5.12  5.26  5.34  512
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline   flag    llm     n
group                                 
CFL          11.24  11.27  10.78   180
MLB           7.30   6.83   6.45  1600
MLS           7.98   7.80   7.34   180
NHL           4.32   4.69   4.01    88
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  1.1003  2.5259
flag      1.1214  2.5387
llm       1.0987  2.5126
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch           holdout_mse           holdout_mse_baseline     
              mean       std        mean       std                 mean  std
variant                                                                     
llm          23.55  5.529585    0.001456  0.000014             0.001888  0.0
```
