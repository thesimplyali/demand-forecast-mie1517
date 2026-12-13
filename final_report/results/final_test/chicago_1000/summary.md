# Post-event adapter: chicago, 1000 m grid, validation (July-September 2024)

Post-event cell-hours: 1016 from 94 events on 77 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd   min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline                7.516    NaN   NaN    NaN                          7.516                 4.298
flag                    6.520    NaN   NaN    NaN                          6.520                 0.719
llm                     5.939  0.263  5.48  6.661                          5.828                -0.810
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                                  delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset       reference candidate                                                        
all          baseline  flag          -0.996  -1.339   -0.665                        1.00
                       llm           -1.577  -2.063   -1.013                        1.00
             flag      llm           -0.581  -0.945   -0.168                        0.90
without WNBA baseline  flag          -1.175  -1.522   -0.846                        1.00
                       llm           -1.816  -2.307   -1.231                        1.00
             flag      llm           -0.641  -1.045   -0.189                        0.95
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                                  delta_MAE  ci_low  ci_high
subset       reference candidate                            
all          baseline  flag          -0.996  -1.339   -0.665
                       llm           -1.688  -2.164   -1.134
             flag      llm           -0.692  -1.048   -0.296
without WNBA baseline  flag          -1.175  -1.522   -0.846
                       llm           -1.939  -2.441   -1.360
             flag      llm           -0.764  -1.164   -0.348
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline  flag   llm    n
group                              
-1            9.75  7.11  7.01  254
0            12.00  9.12  7.88  254
1             5.00  6.05  4.99  254
2             3.31  3.79  3.44  254
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline   flag    llm    n
group                                
MLB           7.91   6.58   6.05  772
MLS          10.30   9.67   7.17   64
NFL          12.56  12.84  10.39   48
NHL           1.99   2.13   2.27   12
WNBA          2.01   2.36   2.20  120
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  0.5904  1.9161
flag      0.6051  1.9406
llm       0.5890  1.8877
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch           holdout_mse           holdout_mse_baseline     
              mean       std        mean       std                 mean  std
variant                                                                     
llm           40.6  7.916671    0.000791  0.000016             0.002086  0.0
```
