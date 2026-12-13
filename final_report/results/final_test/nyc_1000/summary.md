# Post-event adapter: nyc, 1000 m grid, validation (July-September 2024)

Post-event cell-hours: 876 from 58 events on 49 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd    min    max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline                8.518    NaN    NaN    NaN                          8.518                 4.165
flag                    8.481    NaN    NaN    NaN                          8.481                 0.035
llm                     7.207  0.187  6.755  7.528                          7.057                 1.324
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                                  delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset       reference candidate                                                        
all          baseline  flag          -0.037  -0.334    0.276                         1.0
                       llm           -1.311  -1.695   -0.972                         1.0
             flag      llm           -1.274  -1.772   -0.832                         1.0
without WNBA baseline  flag          -0.027  -0.374    0.329                         1.0
                       llm           -0.803  -1.062   -0.544                         1.0
             flag      llm           -0.775  -1.191   -0.368                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                                  delta_MAE  ci_low  ci_high
subset       reference candidate                            
all          baseline  flag          -0.037  -0.334    0.276
                       llm           -1.461  -1.827   -1.129
             flag      llm           -1.424  -1.920   -0.995
without WNBA baseline  flag          -0.027  -0.374    0.329
                       llm           -0.944  -1.205   -0.686
             flag      llm           -0.917  -1.330   -0.516
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline   flag    llm    n
group                                
-1            7.86   6.78   6.50  219
0            14.39  12.79  10.07  219
1             6.66   7.43   6.63  219
2             5.16   6.93   5.02  219
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline   flag    llm    n
group                                
MLB           5.95   5.72   5.02  656
MLS           6.77   7.08   6.22   32
NHL          18.61  22.38  16.97   32
WNBA         17.59  17.51  13.74  156
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  4.9256  9.6873
flag      5.1078  9.7718
llm       4.9233  9.6802
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch           holdout_mse           holdout_mse_baseline     
              mean       std        mean       std                 mean  std
variant                                                                     
llm           11.9  5.320269    0.000367  0.000005             0.000468  0.0
```
