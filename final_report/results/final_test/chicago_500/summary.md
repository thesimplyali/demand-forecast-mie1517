# Post-event adapter: chicago, 500 m grid, validation (July-September 2024)

Post-event cell-hours: 3728 from 94 events on 77 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)    sd    min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline                2.984   NaN    NaN    NaN                          2.984                 1.104
flag                    2.985   NaN    NaN    NaN                          2.985                -0.328
llm                     2.608  0.05  2.528  2.738                          2.561                -0.018
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                                  delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset       reference candidate                                                        
all          baseline  flag           0.001  -0.085    0.096                         0.0
                       llm           -0.376  -0.485   -0.259                         1.0
             flag      llm           -0.377  -0.470   -0.288                         1.0
without WNBA baseline  flag          -0.033  -0.125    0.065                         1.0
                       llm           -0.425  -0.536   -0.305                         1.0
             flag      llm           -0.393  -0.495   -0.299                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                                  delta_MAE  ci_low  ci_high
subset       reference candidate                            
all          baseline  flag           0.001  -0.085    0.096
                       llm           -0.424  -0.533   -0.306
             flag      llm           -0.424  -0.517   -0.333
without WNBA baseline  flag          -0.033  -0.125    0.065
                       llm           -0.476  -0.591   -0.352
             flag      llm           -0.443  -0.545   -0.346
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline  flag   llm    n
group                              
-1            3.61  3.20  2.99  932
0             4.11  3.89  3.36  932
1             2.55  2.99  2.28  932
2             1.67  1.86  1.62  932
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline  flag   llm     n
group                               
MLB           2.95  2.91  2.54  3112
MLS           5.74  5.54  4.21   128
NFL           7.23  7.43  5.97    96
NHL           1.23  1.58  1.21    32
WNBA          1.34  1.65  1.41   360
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  0.4069  1.2412
flag      0.4149  1.2251
llm       0.4063  1.2308
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch            holdout_mse           holdout_mse_baseline     
              mean        std        mean       std                 mean  std
variant                                                                      
llm           33.4  11.600363    0.000531  0.000006             0.001049  0.0
```
