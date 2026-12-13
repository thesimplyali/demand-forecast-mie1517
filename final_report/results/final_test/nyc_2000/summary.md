# Post-event adapter: nyc, 2000 m grid, validation (July-September 2024)

Post-event cell-hours: 232 from 58 events on 49 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd     min     max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline               17.705    NaN     NaN     NaN                         17.705                 7.118
flag                   15.786    NaN     NaN     NaN                         15.786                 3.834
llm                    15.831  1.164  13.868  19.366                         14.790                 0.651
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                                  delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset       reference candidate                                                        
all          baseline  flag          -1.919  -2.827   -1.034                        1.00
                       llm           -1.873  -3.308   -0.456                        0.95
             flag      llm            0.046  -1.356    1.562                        0.55
without WNBA baseline  flag          -1.797  -2.702   -0.944                        1.00
                       llm           -0.354  -1.574    0.996                        0.70
             flag      llm            1.443   0.047    2.940                        0.05
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                                  delta_MAE  ci_low  ci_high
subset       reference candidate                            
all          baseline  flag          -1.919  -2.827   -1.034
                       llm           -2.915  -4.409   -1.479
             flag      llm           -0.996  -2.328    0.450
without WNBA baseline  flag          -1.797  -2.702   -0.944
                       llm           -1.208  -2.429    0.093
             flag      llm            0.588  -0.650    1.898
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline   flag    llm   n
group                               
-1           15.04  13.10  15.17  58
0            28.61  23.74  18.08  58
1            15.28  13.28  14.26  58
2            11.89  13.02  11.65  58
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline   flag    llm    n
group                                
MLB          11.50  10.17  10.54  164
MLS          17.55  17.69  13.43    8
NHL          31.18  17.86  27.93    8
WNBA         35.21  32.87  26.39   52
```

## All active cell-hours (seed-averaged forecasts)

```
              MAE     RMSE
forecast                  
baseline  13.0063  25.2575
flag      13.2836  25.4333
llm       13.0023  25.2514
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch           holdout_mse           holdout_mse_baseline     
              mean       std        mean       std                 mean  std
variant                                                                     
llm          21.15  8.530287    0.000315  0.000008              0.00037  0.0
```
