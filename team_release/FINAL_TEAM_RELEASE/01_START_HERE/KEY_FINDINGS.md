# Key findings

- The reused longer-trained reference has pooled Stage 1 MAE/RMSE **5.194/10.434**. Its independent checkpoint reload reproduced its archived predictions exactly.
- Adding events to C's calendar booster changed matched-event MAE by **-0.562 [-0.903, -0.310]** and RMSE by **-1.737 [-2.521, -0.886]** departures per active cell-hour. This is the primary within-baseline comparison.
- Achieving the lowest pooled MAE and achieving the lowest event-matched MAE are different operational goals. The observed pooled winner is **C calendar**, and the matched-event winner is **A structured**.
- The event gate shares the same fitted boosters and preserves all unexposed baseline predictions exactly.
- The same 247 active cells, 2,208 hours, event cases, and matched controls were used for A, B and C. Signed bias and citywide totals are separate endpoints.

The development results support the incremental predictive value of structured-event features in the event-masked two-stage system. They do not establish that masking itself improves forecasting relative to the original unmasked system.

[Metrics](../03_RESULTS/ALL_MODEL_RESULTS.csv) · [Uncertainty and limitations](../03_RESULTS/LIMITATIONS.md)
