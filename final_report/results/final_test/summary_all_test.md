# Post-event results across cities and grid sizes: Test, October to December 2024

9 of 9 setups finished. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input; LLM adapter = the seed-averaged adapter forecast. Changes are candidate minus reference with a 95% interval that resamples event dates; negative means a lower error.

## Per cell-hour (departures per cell-hour)

```
    city grid  events  cell-hours  mean actual per cell-hour  MAE baseline  MAE flag  MAE llm LLM adapter vs baseline   LLM adapter vs flag    flag vs baseline
New York 500m      68        3384                     19.730         5.473     5.294    4.822    -11.9% [-14.2, -9.6]   -8.9% [-10.8, -7.0]  -3.3% [-4.9, -1.7]
New York  1km      68         976                     78.959        14.161    14.134   11.966   -15.5% [-19.0, -11.9] -15.3% [-19.4, -11.1]  -0.2% [-3.8, +3.0]
New York  2km      68         272                    284.768        39.934    37.562   32.587   -18.4% [-22.8, -13.8]  -13.2% [-17.9, -9.1]  -5.9% [-9.0, -2.7]
 Chicago 500m      46        1532                      1.869         1.624     1.747    1.301    -19.9% [-32.9, -8.7] -25.5% [-36.5, -15.8] +7.6% [+5.0, +10.4]
 Chicago  1km      46         580                      5.060         3.356     3.513    2.423   -27.8% [-41.7, -15.7] -31.0% [-41.5, -21.1]  +4.7% [-0.5, +9.3]
 Chicago  2km      46         184                     21.114        10.941     9.991    7.090   -35.2% [-60.9, -14.6]  -29.0% [-51.8, -9.6] -8.7% [-16.3, -2.0]
 Toronto 500m      45        1948                      7.470         3.234     3.290    3.054      -5.6% [-7.3, -3.9]    -7.2% [-9.2, -5.3]  +1.7% [+0.2, +3.3]
 Toronto  1km      45         376                     32.332        10.299    10.089    9.201    -10.7% [-14.4, -6.7]   -8.8% [-14.9, -2.5]  -2.0% [-8.8, +4.5]
 Toronto  2km      45         180                     85.394        17.829    18.907   17.511      -1.8% [-8.0, +5.2]   -7.4% [-17.8, +2.7] +6.0% [-1.0, +14.0]
```

## One trained adapter instead of the seed average (vs the baseline)

```
    city grid  % change, one adapter  share of seed pairs better
New York 500m                -10.388                         1.0
New York  1km                -13.823                         1.0
New York  2km                -16.176                         1.0
 Chicago 500m                -17.825                         1.0
 Chicago  1km                -25.929                         1.0
 Chicago  2km                -31.430                         1.0
 Toronto 500m                 -4.900                         1.0
 Toronto  1km                 -9.063                         1.0
 Toronto  2km                 -0.977                         0.6
```

## Venue area: departures summed over an event's window cells, per hour

```
    city grid  venue-area hours  mean actual per venue-area hour  venue-area MAE baseline  venue-area MAE flag  venue-area MAE llm LLM adapter vs baseline      flag vs baseline
New York 500m               272                          245.463                   40.103               32.766              26.468   -34.0% [-40.7, -27.0] -18.3% [-25.2, -11.5]
New York  1km               272                          283.324                   38.136               37.950              29.906   -21.6% [-27.5, -15.9]    -0.5% [-6.7, +5.3]
New York  2km               272                          284.768                   39.934               37.562              32.587   -18.4% [-22.8, -13.8]    -5.9% [-9.0, -2.7]
 Chicago 500m               184                           15.560                    9.393                9.410               5.579   -40.6% [-61.6, -21.0]    +0.2% [-4.2, +4.7]
 Chicago  1km               184                           15.951                    9.167                9.163               5.542   -39.5% [-59.5, -22.6]    -0.0% [-5.3, +4.6]
 Chicago  2km               184                           21.114                   10.941                9.991               7.090   -35.2% [-60.9, -14.6]   -8.7% [-16.3, -2.0]
 Toronto 500m               180                           80.844                   20.340               20.946              18.245    -10.3% [-14.4, -6.2]    +3.0% [-2.0, +7.6]
 Toronto  1km               180                           67.539                   19.385               18.241              16.419    -15.3% [-20.8, -9.8]   -5.9% [-15.7, +4.4]
 Toronto  2km               180                           85.394                   17.829               18.907              17.511      -1.8% [-8.0, +5.2]   +6.0% [-1.0, +14.0]
```

## All active cell-hours (outside the window the adapter returns the baseline)

```
    city grid  full-grid MAE baseline  full-grid MAE flag  full-grid MAE llm
New York 500m                  2.0068              1.9633             2.0056
New York  1km                  4.1133              4.1036             4.1093
New York  2km                 11.4995             11.7834            11.4876
 Chicago 500m                  0.2535              0.2654             0.2533
 Chicago  1km                  0.3761              0.3863             0.3756
 Chicago  2km                  0.7803              0.7889             0.7783
 Toronto 500m                  0.7097              0.7258             0.7093
 Toronto  1km                  0.9687              0.9743             0.9678
 Toronto  2km                  1.6757              1.7445             1.6754
```
