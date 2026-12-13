# Post-event adapter: chicago, 2000 m grid, validation (July-September 2024)

Post-event cell-hours: 376 from 94 events on 77 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd    min     max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline               15.825    NaN    NaN     NaN                         15.825                10.822
flag                   13.407    NaN    NaN     NaN                         13.407                 3.372
llm                    11.900  0.857  10.69  13.788                         11.543                -2.811
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                                  delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset       reference candidate                                                        
all          baseline  flag          -2.418  -3.208   -1.618                        1.00
                       llm           -3.925  -5.444   -2.415                        1.00
             flag      llm           -1.507  -2.697   -0.315                        0.95
without WNBA baseline  flag          -2.777  -3.652   -1.945                        1.00
                       llm           -4.493  -6.139   -2.868                        1.00
             flag      llm           -1.715  -3.017   -0.401                        0.95
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                                  delta_MAE  ci_low  ci_high
subset       reference candidate                            
all          baseline  flag          -2.418  -3.208   -1.618
                       llm           -4.282  -5.857   -2.720
             flag      llm           -1.863  -3.050   -0.666
without WNBA baseline  flag          -2.777  -3.652   -1.945
                       llm           -4.876  -6.587   -3.217
             flag      llm           -2.099  -3.493   -0.776
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline   flag    llm   n
group                               
-1           19.61  13.77  13.94  94
0            28.53  21.29  16.09  94
1             9.69  11.66   9.32  94
2             5.47   6.90   6.82  94
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline   flag    llm    n
group                                
MLB          14.77  12.14  10.88  304
MLS          37.69  30.61  21.71   16
NFL          56.86  54.94  40.56   12
NHL           4.33   4.70   3.28    4
WNBA          3.94   4.53   4.65   40
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  1.2053  3.9929
flag      1.2141  3.9654
llm       1.2010  3.9267
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch            holdout_mse           holdout_mse_baseline     
              mean        std        mean       std                 mean  std
variant                                                                      
llm          53.15  17.865801     0.00059  0.000016             0.001513  0.0
```
