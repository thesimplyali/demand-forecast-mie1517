# Post-event adapter: chicago, 2000 m grid, TEST (October-December 2024), scored once

Post-event cell-hours: 184 from 46 events on 43 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd    min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline               10.941    NaN    NaN    NaN                         10.941                 5.882
flag                    9.991    NaN    NaN    NaN                          9.991                 2.734
llm                     7.502  0.513  6.929  8.848                          7.090                -0.652
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                            delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset reference candidate                                                        
all    baseline  flag          -0.950  -1.786   -0.219                         1.0
                 llm           -3.439  -6.097   -1.375                         1.0
       flag      llm           -2.488  -4.555   -0.712                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                            delta_MAE  ci_low  ci_high
subset reference candidate                            
all    baseline  flag          -0.950  -1.786   -0.219
                 llm           -3.852  -6.668   -1.595
       flag      llm           -2.901  -5.171   -0.955
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline   flag    llm   n
group                               
-1            9.93   8.84   6.63  46
0            21.64  17.56  11.90  46
1             8.02   8.72   5.81  46
2             4.18   4.85   4.02  46
```

## MAE by league (seed-averaged forecasts)

```
forecast          baseline   flag    llm   n
group                                       
MLS                  22.54  25.34  16.54   4
NBA                   4.39   4.56   3.47  76
NFL                  48.05  41.13  26.97  24
NHL                   4.95   4.66   3.79  72
college football     10.00   8.52   6.77   8
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  0.7803  2.6628
flag      0.7889  2.6548
llm       0.7783  2.6254
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch            holdout_mse           holdout_mse_baseline     
              mean        std        mean       std                 mean  std
variant                                                                      
llm          53.15  17.865801     0.00059  0.000016             0.001513  0.0
```
