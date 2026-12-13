# Matched-capacity event-feature ablation

On the 1,000 m July–September validation block, adding heuristic scheduled-event features at fixed tree settings reduced matched-event MAE from **8.350 to 7.982** and RMSE from **14.216 to 13.128** departures per active cell-hour. The paired changes were −0.368 MAE (95% week-block interval −0.505 to −0.246) and −1.088 RMSE (−1.449 to −0.683). Overall MAE was 5.233 for calendar-only and 5.234 for structured. Matched-control MAE was 6.607 and 6.610. The localized improvement persists under the matched cap, with little change in the overall or control metrics.

Only the missing calendar model was fitted. It used the same 366,070 rows across the three forward folds, including 6,070 heuristic-exposed rows, the same inverse-probability weights, residual labels and calendar/baseline features. The structured artifact was reused after checking its SHA-256, exact parameters, feature order and exact reproduction of its saved validation predictions. Both fitted ensembles have 100 trees, each with 31 leaves. The calendar and structured mean maximum depths are 10.31 and 10.40. The structured model uses 165 event-feature split nodes across 46 trees. The cap and realized leaf counts match, while the learned splits and depths can differ. The earlier 15-leaf calendar result supplies context.

Paired scores use identical counts and windows for all methods. Overall and exposure scores pool over active cell-hours. Citywide scores sum active cells first and operate over hours. Matched statistics weight the 56 events equally and keep the previous control windows, counts and within-event averaging. The intervals resample 12 Monday–Sunday event-start weeks 2,000 times, with both methods evaluated on each draw and the same calendar blocks applied to both. Reused controls and shared venues leave dependence across weeks. The case composition is 43 Yankee Stadium, 11 Barclays Center and two Madison Square Garden events. Heuristic schedule availability, estimated durations, reused development validation, and venue concentration limit inference about prospective performance and transfer. The October–December evaluation remains reserved.

## Reproduce

Run from the workspace root with a new directory. This command fits one HistGradientBoostingRegressor and references the earlier frozen artifacts.

```bash
OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4 ~/.venvs/mie1517-nyc/bin/python -B \
  outputs/nyc_stage2/event_capacity_ablation_001/run_ablation.py \
  --output outputs/nyc_stage2/event_capacity_ablation_002
```
