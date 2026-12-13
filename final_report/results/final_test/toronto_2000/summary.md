# Post-event adapter: toronto, 2000 m grid, validation (July-September 2024)

Post-event cell-hours: 208 from 52 events on 46 dates. 20 seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input, trained on all cell-hours.

## Post-event MAE (departures per cell-hour)

```
          MAE per seed (mean)     sd     min     max  MAE of seed-averaged forecast  bias (seed-averaged)
baseline               53.021    NaN     NaN     NaN                         53.021                35.968
flag                   44.820    NaN     NaN     NaN                         44.820                16.764
llm                    42.728  1.892  40.106  46.982                         41.684                16.737
```

## Change in post-event MAE: one trained adapter (candidate - reference)

Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share of (candidate seed, reference seed) pairs where the candidate has the lower MAE.

```
                            delta_MAE  ci_low  ci_high  share_of_seed_pairs_better
subset reference candidate                                                        
all    baseline  flag          -8.200 -11.230   -5.454                        1.00
                 llm          -10.293 -14.293   -5.950                        1.00
       flag      llm           -2.093  -5.520    1.529                        0.85
```

## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)

```
                            delta_MAE  ci_low  ci_high
subset reference candidate                            
all    baseline  flag          -8.200 -11.230   -5.454
                 llm          -11.337 -15.238   -7.097
       flag      llm           -3.137  -6.503    0.376
```

## MAE by hour from the expected end (seed-averaged forecasts)

```
forecast  baseline   flag    llm   n
group                               
-1           62.69  48.34  45.67  52
0            76.82  57.71  48.27  52
1            45.37  41.94  42.04  52
2            27.21  31.30  30.74  52
```

## MAE by league (seed-averaged forecasts)

```
forecast  baseline   flag    llm    n
group                                
CFL          89.06  92.13  79.18   20
MLB          50.19  39.74  37.38  160
MLS          54.77  49.96  47.09   20
NHL          15.23  15.28  20.49    8
```

## All active cell-hours (seed-averaged forecasts)

```
             MAE    RMSE
forecast                
baseline  2.7097  8.6939
flag      2.7618  8.8740
llm       2.6973  8.5824
```

## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)

```
        best_epoch            holdout_mse           holdout_mse_baseline     
              mean        std        mean       std                 mean  std
variant                                                                      
llm          50.85  12.966658    0.001168  0.000031             0.001863  0.0
```
