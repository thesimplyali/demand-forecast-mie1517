# Post-event adapter: chicago, 1000 m grid, TEST (October-December 2024), scored once

Post-event cell-hours: 580 from 46 events on 43 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd    min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline                3.356    NaN    NaN    NaN                          3.356                 1.728
flag                    3.513    NaN    NaN    NaN                          3.513                 0.506
llm                     2.485  0.127  2.345  2.834                          2.423                -0.154
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                            delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset reference candidate                                                        
all    baseline  flag           0.157  -0.017    0.314                         0.0
                 llm           -0.870  -1.341   -0.461                         1.0
       flag      llm           -1.027  -1.395   -0.677                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                            delta_MAE  ci_low  ci_high
subset reference candidate                            
all    baseline  flag           0.157  -0.017    0.314
                 llm           -0.933  -1.399   -0.527
       flag      llm           -1.090  -1.457   -0.741
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline  flag   llm    n
group                              
-1            3.33  3.06  2.27  145
0             6.48  5.76  4.33  145
1             2.25  3.35  1.88  145
2             1.36  1.89  1.21  145
```

## MAE by league (seed-averaged forecasts)

```
forecast          baseline   flag   llm    n
group                                       
MLS                   6.40   8.09  5.12   16
NBA                   1.47   1.70  1.12  228
NFL                  10.87  10.68  7.50   96
NHL                   1.63   1.76  1.18  216
college football      4.71   4.77  3.90   24
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  0.3761  1.2638
flag      0.3863  1.2849
llm       0.3756  1.2569
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch           holdout_mse           holdout_mse_baseline     
              mean       std        mean       std                 mean  std
variant                                                                     
llm           40.6  7.916671    0.000791  0.000016             0.002086  0.0
```
