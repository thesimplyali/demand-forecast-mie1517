# Dataset and preprocessing

We forecast **departures**, counted where and when rentals start, one hour ahead. This is observed use. An empty dock can prevent a potential trip from appearing in these counts. Predicting arrivals would instead count where and when trips end and would support a different question about dock capacity.

The cleaned Citi Bike series covers January 2023 through December 2024. Station and timestamp fields were normalized. The earlier cleaning removes duplicate or missing trip records, requires valid NYC station identifiers and locations, and applies trip duration (1–180 minutes), distance (≤20 km) and inferred speed (≤30 km/h) filters. Of 79,051,050 decoded trips in the fine-grid accounting, 79,050,896 were counted in the study grid and 154 preceded its time window. The 2,347 mapped stations define a historical footprint. A prospective run should account for station changes as they become known.

Station coordinates are assigned to a regular lattice with a shared southwest origin, fixed latitude and longitude steps and row-major cell IDs. Nominal 250 m, 500 m and 1,000 m grids have 116 × 64, 58 × 32 and 29 × 16 cells. Aggregating aligned fine cells preserves departure counts. The fixed lattice lets a convolution reuse neighborhood patterns across the city. Counts exist on naive NYC-local hourly labels. Spring missing-clock labels are padded, fall repeated labels are combined, and forecast examples using irregular labels as targets or lags are skipped. The first 174 hours supply history.

Native cell scores apply to different-sized targets. On the common 1,000 m support, direct 1,000 m forecasts scored 5.358/10.654 (MAE/RMSE), summed 500 m scored 5.631/11.563, summed 250 m scored 6.023/12.872, and same-hour-last-week persistence scored 7.295/18.066. The final experiments use the direct 1,000 m grid. [Historical spatial results](../08_REFERENCE/project/outputs/nyc_stage1/spatial_resolution_250m_001/common_grid_metrics.csv)

![Observed demand across the grid](../04_FIGURES/demand_heatmap.png)
