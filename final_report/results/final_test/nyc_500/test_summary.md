# Post-event adapter: nyc, 500 m grid, TEST (October-December 2024), scored once

Post-event cell-hours: 3384 from 68 events on 54 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd    min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline                5.473    NaN    NaN    NaN                          5.473                 1.998
flag                    5.294    NaN    NaN    NaN                          5.294                 0.438
llm                     4.905  0.057  4.825  5.029                          4.822                 0.726
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                                  delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset       reference candidate                                                        
all          baseline  flag          -0.179  -0.271   -0.092                         1.0
                       llm           -0.569  -0.693   -0.443                         1.0
             flag      llm           -0.389  -0.493   -0.284                         1.0
without WNBA baseline  flag          -0.181  -0.280   -0.087                         1.0
                       llm           -0.537  -0.668   -0.419                         1.0
             flag      llm           -0.356  -0.454   -0.255                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                                  delta_MAE  ci_low  ci_high
subset       reference candidate                            
all          baseline  flag          -0.179  -0.271   -0.092
                       llm           -0.651  -0.775   -0.524
             flag      llm           -0.472  -0.573   -0.370
without WNBA baseline  flag          -0.181  -0.280   -0.087
                       llm           -0.618  -0.746   -0.499
             flag      llm           -0.437  -0.531   -0.337
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline  flag   llm    n
group                              
-1            5.85  5.49  5.27  846
0             7.49  6.76  5.67  846
1             4.97  5.18  4.90  846
2             3.58  3.75  3.44  846
```

## MAE by league (seed-averaged forecasts)

```
forecast                  baseline  flag   llm     n
group                                               
MLB                           2.44  2.44  2.17   308
NBA                           4.71  4.55  4.07  1716
NHL                           7.29  7.02  6.49   936
WNBA                          8.17  8.01  7.00   208
college football              1.40  1.38  1.37    88
convention or trade show      8.07  7.74  7.85   128
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  2.0068  3.8854
flag      1.9633  3.8861
llm       2.0056  3.8793
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch           holdout_mse           holdout_mse_baseline     
              mean       std        mean       std                 mean  std
variant                                                                     
llm          11.85  4.602917    0.000435  0.000004             0.000582  0.0
```
