# Post-event adapter: toronto, 1000 m grid, validation (July-September 2024)

Post-event cell-hours: 616 from 52 events on 46 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd     min     max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline               18.540    NaN     NaN     NaN                         18.540                12.010
flag                   15.541    NaN     NaN     NaN                         15.541                 3.702
llm                    15.208  0.417  14.772  16.217                         14.863                 4.076
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                            delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset reference candidate                                                        
all    baseline  flag          -2.999  -3.833   -2.107                         1.0
                 llm           -3.332  -4.251   -2.395                         1.0
       flag      llm           -0.333  -0.844    0.185                         0.8
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                            delta_MAE  ci_low  ci_high
subset reference candidate                            
all    baseline  flag          -2.999  -3.833   -2.107
                 llm           -3.678  -4.606   -2.709
       flag      llm           -0.679  -1.205   -0.169
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline   flag    llm    n
group                                
-1           22.50  16.70  16.85  154
0            27.04  20.43  17.36  154
1            14.79  15.29  14.53  154
2             9.83   9.74  10.71  154
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline   flag    llm    n
group                                
CFL          31.28  30.26  28.04   60
MLB          16.83  13.29  13.00  480
MLS          20.73  18.85  17.04   60
NHL          13.78  15.42  13.17   16
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  1.5396  4.2766
flag      1.5453  4.2179
llm       1.5349  4.2212
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch            holdout_mse           holdout_mse_baseline     
              mean        std        mean       std                 mean  std
variant                                                                      
llm           43.5  14.562027    0.001349  0.000018             0.002397  0.0
```
