# Post-event adapter: chicago, 500 m grid, TEST (October-December 2024), scored once

Post-event cell-hours: 1532 from 46 events on 43 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)    sd    min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline                1.624   NaN    NaN    NaN                          1.624                 0.677
flag                    1.747   NaN    NaN    NaN                          1.747                 0.216
llm                     1.334  0.06  1.238  1.452                          1.301                 0.035
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                            delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset reference candidate                                                        
all    baseline  flag           0.123   0.081    0.168                         0.0
                 llm           -0.289  -0.494   -0.116                         1.0
       flag      llm           -0.413  -0.595   -0.253                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                            delta_MAE  ci_low  ci_high
subset reference candidate                            
all    baseline  flag           0.123   0.081    0.168
                 llm           -0.323  -0.534   -0.142
       flag      llm           -0.446  -0.638   -0.277
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline  flag   llm    n
group                              
-1            1.67  1.73  1.41  383
0             2.97  2.87  2.16  383
1             1.13  1.35  0.99  383
2             0.73  1.04  0.65  383
```

## MAE by league (seed-averaged forecasts)

```
forecast          baseline  flag   llm    n
group                                      
MLS                   3.81  4.67  3.92   32
NBA                   0.82  0.97  0.73  608
NFL                   6.03  5.94  4.11  192
NHL                   0.88  1.00  0.77  596
college football      1.78  1.95  1.70  104
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  0.2535  0.8258
flag      0.2654  0.8231
llm       0.2533  0.8224
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch            holdout_mse           holdout_mse_baseline     
              mean        std        mean       std                 mean  std
variant                                                                      
llm           33.4  11.600363    0.000531  0.000006             0.001049  0.0
```
