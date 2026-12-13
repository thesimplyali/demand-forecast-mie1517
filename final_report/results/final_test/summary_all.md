# Post-event results across cities and grid sizes: Validation, July to September 2024

9 of 9 setups finished. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the event mask as an input; LLM adapter = the seed-averaged adapter forecast. Changes are candidate minus reference with a 95% interval that resamples event dates; negative means a lower error.

## Per cell-hour (departures per cell-hour)

```
    city grid  events  cell-hours  mean actual per cell-hour  MAE baseline  MAE flag  MAE llm LLM adapter vs baseline   LLM adapter vs flag      flag vs baseline
New York 500m      58        2672                     10.795         3.852     3.829    3.364    -12.7% [-16.5, -9.1]  -12.1% [-15.6, -8.9]    -0.6% [-2.3, +1.1]
New York  1km      58         876                     34.260         8.518     8.481    7.057   -17.2% [-21.4, -13.2] -16.8% [-22.6, -11.7]    -0.4% [-3.9, +3.2]
New York  2km      58         232                    114.720        17.705    15.786   14.790    -16.5% [-24.9, -8.4]   -6.3% [-14.7, +2.9]  -10.8% [-16.0, -5.8]
 Chicago 500m      94        3728                      5.058         2.984     2.985    2.561   -14.2% [-17.9, -10.3] -14.2% [-17.3, -11.1]    +0.0% [-2.9, +3.2]
 Chicago  1km      94        1016                     16.435         7.516     6.520    5.828   -22.5% [-28.8, -15.1]  -10.6% [-16.1, -4.5]  -13.2% [-17.8, -8.9]
 Chicago  2km      94         376                     38.596        15.825    13.407   11.543   -27.1% [-37.0, -17.2]  -13.9% [-22.7, -5.0] -15.3% [-20.3, -10.2]
 Toronto 500m      52        2048                     23.077         7.574     7.210    6.802    -10.2% [-13.1, -7.1]    -5.7% [-7.7, -3.5]    -4.8% [-7.1, -2.5]
 Toronto  1km      52         616                     66.856        18.540    15.541   14.863   -19.8% [-24.8, -14.6]    -4.4% [-7.8, -1.1] -16.2% [-20.7, -11.4]
 Toronto  2km      52         208                    281.736        53.021    44.820   41.684   -21.4% [-28.7, -13.4]   -7.0% [-14.5, +0.8] -15.5% [-21.2, -10.3]
```

## One trained adapter instead of the seed average (vs the baseline)

```
    city grid  % change, one adapter  share of seed pairs better
New York 500m                -11.043                        1.00
New York  1km                -15.394                        1.00
New York  2km                -10.580                        0.95
 Chicago 500m                -12.609                        1.00
 Chicago  1km                -20.977                        1.00
 Chicago  2km                -24.802                        1.00
 Toronto 500m                 -8.997                        1.00
 Toronto  1km                -17.972                        1.00
 Toronto  2km                -19.413                        1.00
```

## Venue area: departures summed over an event's window cells, per hour

```
    city grid  venue-area hours  mean actual per venue-area hour  venue-area MAE baseline  venue-area MAE flag  venue-area MAE llm LLM adapter vs baseline      flag vs baseline
New York 500m               232                          124.323                   25.652               24.298              18.261   -28.8% [-40.8, -18.4]   -5.3% [-12.5, +1.4]
New York  1km               232                          129.362                   26.240               24.510              19.284   -26.5% [-33.1, -20.4]   -6.6% [-12.2, -1.1]
New York  2km               232                          114.720                   17.705               15.786              14.790    -16.5% [-24.9, -8.4]  -10.8% [-16.0, -5.8]
 Chicago 500m               376                           50.146                   18.750               16.696              12.019   -35.9% [-45.1, -26.1]  -11.0% [-17.7, -3.6]
 Chicago  1km               376                           44.410                   17.284               14.334              12.322   -28.7% [-38.7, -17.2] -17.1% [-23.6, -10.4]
 Chicago  2km               376                           38.596                   15.825               13.407              11.543   -27.1% [-37.0, -17.2] -15.3% [-20.3, -10.2]
 Toronto 500m               208                          227.221                   51.070               41.190              36.376   -28.8% [-36.3, -20.9] -19.3% [-25.0, -13.7]
 Toronto  1km               208                          197.995                   47.095               38.774              35.750   -24.1% [-30.9, -17.2] -17.7% [-24.0, -11.4]
 Toronto  2km               208                          281.736                   53.021               44.820              41.684   -21.4% [-28.7, -13.4] -15.5% [-21.2, -10.3]
```

## All active cell-hours (outside the window the adapter returns the baseline)

```
    city grid  full-grid MAE baseline  full-grid MAE flag  full-grid MAE llm
New York 500m                  2.3986              2.3849             2.3978
New York  1km                  4.9256              5.1078             4.9233
New York  2km                 13.0063             13.2836            13.0023
 Chicago 500m                  0.4069              0.4149             0.4063
 Chicago  1km                  0.5904              0.6051             0.5890
 Chicago  2km                  1.2053              1.2141             1.2010
 Toronto 500m                  1.1003              1.1214             1.0987
 Toronto  1km                  1.5396              1.5453             1.5349
 Toronto  2km                  2.7097              2.7618             2.6973
```
