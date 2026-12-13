# Matched 500 m extension and selective corrections

The 500 m forward experiment inherits the exact local-time targets and three quarter boundaries of the verified 1,000 m run. Optimizer fit, scaling and active support stop before each checkpoint-selection tail. The tail ends before forward prediction starts. Forecast inputs may include already observed demand from the forward quarter. These observations never update the model, scale or mask. The original grid and CNN–LSTM configuration are fixed. Legacy station geography was derived across the full study, and the reference architecture was chosen in earlier work.

At each resolution, fit calendar-only and structured Ridge on October 2023–March 2024 forward residuals, select alpha by clipped-forecast RMSE on April–June 2024, then refit on all three forward blocks. Predeclared penalties are 0.0001, 0.001, 0.01, 0.1, 0.3 and 1.0. The two additional penalties extend the original grid. There is no gate-specific coefficient or tuning. July–September is opened after the correction parameters at both resolutions are saved.

## Exposure and clipping

The event catalog, forecast-time `known_by` gate and half-open schedule midpoint window (two hours before scheduled start through three hours after expected end) are unchanged. Only point venues enter features. An event qualifies spatially if the cell center is within 1 km by haversine distance or it is the containing cell by the original half-open grid edges. At each resolution, multiple events contribute to one cell-hour row, and the strict policy has no verified exact dated schedule versions. Strict structured Ridge therefore equals calendar-only. Heuristic exposure is a listed schedule assumption; absence of exposure leaves unlisted activity unknown.

Let `b` be the frozen Stage 1 forecast, `c(x)` the **raw** signed calendar Ridge adjustment and `s(x,e)` the **raw** structured Ridge adjustment. Calendar and structured forecasts are `max(0, b + c)` and `max(0, b + s)`. The gated forecast is exactly `b` outside heuristic exposure and `max(0, b + s - c)` inside it. Clipping happens once at the native resolution. Corrections are applied only where the frozen Stage 1 mask is active. The aggregate is a sum of the four already clipped child forecasts. No further clipping or scaling is applied on the common grid.

## Evaluation

The native grids use their respective Stage 1 active masks. The common grid uses the original 247-cell 1,000 m support and the same 2,208 validation hours for all methods. Its exposure mask is fixed as the union of the direct 1,000 m heuristic exposure and any active exposed 500 m child. Use this same union for every forecast; outside it no gate is triggered at either scale. Native exposed and outside metrics use each scale's own mask. The union is an evaluation stratum, separate from treatment eligibility in the original diagnostic windows.

Overall cell-hour errors pool equally across active cells and times. Citywide totals sum those active cells first and use one observation per hour. Event and control scores, by phase and venue, reuse the unchanged matched windows, alignment and equal-event weighting. Compare the two models on the same common matched rows, and keep native 500 m results in separate units. Signed profiles are equal-event means within the original start/end hour bins for both cases and their matched controls. A positive residual is actual minus forecast.

The fixed cohort is dominated by Yankee Stadium. The geometry coarsens venue proximity, expected sports ends are estimates, and retrospective heuristic schedule availability is unverified. The held-out block remains reserved.

## Reproduce

Run these commands from the workspace root with a fresh comparison directory. The first command fits the three new 500 m checkpoints on CUDA. The second reuses the prior 1,000 m folds.

```bash
comparison_dir=outputs/nyc_stage2/residual_correction_comparison_002
~/.venvs/mie1517-nyc/bin/python -B outputs/nyc_stage2/residual_correction_comparison_001/build_500m_folds.py --output "$comparison_dir"
OPENBLAS_NUM_THREADS=4 ~/.venvs/mie1517-nyc/bin/python -B outputs/nyc_stage2/residual_correction_comparison_001/run_comparison.py --output "$comparison_dir"
~/.venvs/mie1517-nyc/bin/python -B outputs/nyc_stage2/residual_correction_comparison_001/make_figures.py --output "$comparison_dir"
```
