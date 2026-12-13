# Post-event adapter: toronto, 1000 m grid, TEST (October-December 2024), scored once

Post-event cell-hours: 376 from 45 events on 42 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd    min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline               10.299    NaN    NaN    NaN                         10.299                 5.448
flag                   10.089    NaN    NaN    NaN                         10.089                 0.559
llm                     9.366  0.166  9.106  9.729                          9.201                 2.416
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                            delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset reference candidate                                                        
all    baseline  flag          -0.210  -0.905    0.460                         1.0
                 llm           -0.933  -1.308   -0.538                         1.0
       flag      llm           -0.723  -1.333   -0.094                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                            delta_MAE  ci_low  ci_high
subset reference candidate                            
all    baseline  flag          -0.210  -0.905    0.460
                 llm           -1.098  -1.486   -0.688
       flag      llm           -0.888  -1.503   -0.253
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline   flag    llm   n
group                               
-1            7.00   8.58   7.27  94
0            18.75  16.34  13.27  94
1             8.84   8.79   8.80  94
2             6.60   6.64   7.45  94
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline   flag    llm    n
group                                
CFL           8.22   9.40   7.87   24
MLS          22.11  24.35  22.87   24
NBA           8.34   7.89   6.79  144
NHL          10.57  10.04   9.48  184
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  0.9687  2.8222
flag      0.9743  2.8459
llm       0.9678  2.8140
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch            holdout_mse           holdout_mse_baseline     
              mean        std        mean       std                 mean  std
variant                                                                      
llm           43.5  14.562027    0.001349  0.000018             0.002397  0.0
```
