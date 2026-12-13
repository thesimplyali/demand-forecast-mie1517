# Post-event adapter: toronto, 2000 m grid, TEST (October-December 2024), scored once

Post-event cell-hours: 180 from 45 events on 42 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd     min     max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline               17.829    NaN     NaN     NaN                         17.829                 8.224
flag                   18.907    NaN     NaN     NaN                         18.907                -2.695
llm                    17.655  0.448  16.787  18.628                         17.511                 6.092
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                            delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset reference candidate                                                        
all    baseline  flag           1.078  -0.185    2.499                         0.0
                 llm           -0.174  -1.293    1.096                         0.6
       flag      llm           -1.252  -3.195    0.656                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                            delta_MAE  ci_low  ci_high
subset reference candidate                            
all    baseline  flag           1.078  -0.185    2.499
                 llm           -0.318  -1.433    0.928
       flag      llm           -1.396  -3.364    0.509
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline   flag    llm   n
group                               
-1           11.34  14.00  12.92  45
0            32.34  25.80  25.55  45
1            15.88  19.90  17.34  45
2            11.76  15.93  14.23  45
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline   flag    llm   n
group                               
CFL          22.64  29.32  20.37   8
MLS          64.66  69.82  70.41   8
NBA          12.46  12.29  10.99  72
NHL          17.54  18.75  17.76  92
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  1.6757  5.5360
flag      1.7445  6.0125
llm       1.6754  5.5346
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch            holdout_mse           holdout_mse_baseline     
              mean        std        mean       std                 mean  std
variant                                                                      
llm          50.85  12.966658    0.001168  0.000031             0.001863  0.0
```
