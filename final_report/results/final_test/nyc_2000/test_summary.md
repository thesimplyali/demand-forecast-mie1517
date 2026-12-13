# Post-event adapter: nyc, 2000 m grid, TEST (October-December 2024), scored once

Post-event cell-hours: 272 from 68 events on 54 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd     min     max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline               39.934    NaN     NaN     NaN                         39.934                21.742
flag                   37.562    NaN     NaN     NaN                         37.562                14.724
llm                    33.475  1.177  32.082  36.637                         32.587                10.613
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                                  delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset       reference candidate                                                        
all          baseline  flag          -2.372  -3.594   -1.071                         1.0
                       llm           -6.460  -8.223   -4.618                         1.0
             flag      llm           -4.088  -5.768   -2.469                         1.0
without WNBA baseline  flag          -2.349  -3.649   -0.956                         1.0
                       llm           -6.175  -7.981   -4.557                         1.0
             flag      llm           -3.827  -5.612   -2.236                         1.0
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                                  delta_MAE  ci_low  ci_high
subset       reference candidate                            
all          baseline  flag          -2.372  -3.594   -1.071
                       llm           -7.347  -9.114   -5.516
             flag      llm           -4.976  -6.726   -3.408
without WNBA baseline  flag          -2.349  -3.649   -0.956
                       llm           -7.092  -8.872   -5.451
             flag      llm           -4.743  -6.597   -3.132
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline   flag    llm   n
group                               
-1           36.43  35.53  30.10  68
0            66.55  58.83  44.68  68
1            30.50  30.13  30.58  68
2            26.25  25.77  24.99  68
```

## MAE by league (seed-averaged forecasts)

```
forecast                  baseline   flag    llm    n
group                                                
MLB                          16.18  15.03  11.12   28
NBA                          36.34  33.48  27.82  132
NHL                          55.63  53.66  48.00   72
WNBA                         61.67  58.94  50.24   16
college football              5.64   4.66   4.08    8
convention or trade show     35.91  33.30  36.72   16
```

## All active cell-hours (seed-averaged forecasts)

```
              MAE     RMSE
forecast                  
baseline  11.4995  21.7461
flag      11.7834  21.7183
llm       11.4876  21.7056
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch           holdout_mse           holdout_mse_baseline     
              mean       std        mean       std                 mean  std
variant                                                                     
llm          21.15  8.530287    0.000315  0.000008              0.00037  0.0
```
