# First scheduled-event residual corrections

## Forward Stage 1 forecasts

The original 1,000 m grid, six-step inputs and CNN–LSTM settings are fixed. For each expanding fold the optimizer sees labels only before its one-month selection tail. The maximum for scaling uses only the prefix before that tail and the active mask uses only eligible optimizer targets. The best checkpoint is selected by masked MSE on the tail and restored. The checkpoint, scaler and mask are frozen for the next quarter. Inputs during that quarter may use observed demand through the preceding hour. Such observations are inputs and do not update weights or the scaler. The forecast origin is the start of the target hour. Original New York local index and DST filter rules apply. This is forward prediction on an inherited retrospective geography. The original station/grid definition uses both study years and the fixed reference configuration had already been selected in earlier experiments.

`forward_fold_plan.json` records the counts and boundaries as checked before fitting. Each fold holds separate fit artifacts, including `validation_predictions.npz` for the internal checkpoint-selection tail. Only `forward_residuals.parquet` supplies correction training labels. It stores one row per target and cell, the actual, frozen forecast, residual, active flag, fold, scale and checkpoint hash. `forward_index.npz` identifies the exact eligible targets and support. The exported forecast labels end before July 2024. All eligible grid cells are exported and correction fit uses the active subset of each fold.

## Scheduled features and availability

A target contributes a point-venue event when its hour midpoint is within two hours before scheduled start to three hours after expected end and the origin is at or after `known_by`. Spatial support uses a 1 km radius around the venue based on the aligned cell centers, plus the containing cell. Route and area anchors are excluded from features and the original diagnostic continues to use their anchors for approximate control screening.

The sparse schedule tables store keys `(target_hour, cell_id)`. Missing keys are numeric zeros within the listed-event exposure contract. This does not certify that no event occurred. Features include event presence/count, category flags, any before/during/after window flags, and any expected-end uncertainty based on the recorded end-time basis. Distance and hours since both schedule endpoints use the nearest event, breaking ties by event ID. The output preserves the contributing IDs and latest `known_by` for each key. Both model variants also use local hour grouped into weekday/weekend profiles, individual weekday indicators and cyclic month features. There are no event text, outcomes, attendance, realized end or post-event demand features.

The strict policy requires dated evidence for the actual field values of a venue schedule version, including the expected end, by origin. The supplied CSV gives archive candidate citations, but it provides no verified dated schedule snapshots matching those exact fields. The strict table is empty and the strict correction therefore equals calendar-only. The heuristic policy treats `known_by` as an assumption about those fields. These results are a sensitivity comparison and do not establish historical prospective performance. Expected sports ends are based on typical durations.

## Correction fitting and validation

Fit ridge coefficients using forward residuals from the first two quarters and choose regularization from a fixed four-value grid on the last forward quarter. The selection metric is RMSE after nonnegative clipping. Refit the selected ridge on all three forward quarters. The means and standard deviations used for ridge are computed on the training portion of the corresponding fit. The corrected count is the frozen Stage 1 prediction plus the predicted residual, clipped at zero. The same support is used for all methods and updates are restricted to active cells. The strict result shares the calendar-only parameters because strict support is empty. No July–September outcome is used for model or regularization selection.

Evaluate the saved July–September reference checkpoint forecasts after fitting. Overall errors are pooled over active cell-hours. Localized and matched-control metrics reuse the original point-venue cohort and equal-event weighting. Control windows may recur. The signed bias is actual minus prediction. The results reuse one season and one NYC grid with a concentrated sports sample, so venue slices are descriptive and neither effects nor generalization can be inferred from them. Earlier fold models have less history than the frozen July reference, which can change the residual distribution. Archive confirmation, more seasons, and an untouched holdout are needed before a prospective claim.

## Observed results and next decision

The 1,573,353 active forward cell-hours included 6,070 with heuristic event exposure and zero with strict exposure. Both ridge models chose the largest tested penalty, 0.1. On the overall validation block, adding calendar and heuristic schedule features reduced RMSE by 0.028 and increased MAE by 0.188 relative to the uncorrected forecast. The heuristic features gave only a small incremental change over calendar-only overall. On the matched event cohort they lowered MAE from 8.999 to 8.902 relative to calendar-only. Event MAE was lower at each of the three represented venues relative to calendar-only, but Madison Square Garden has two events and Barclays Center has eleven. Madison Square Garden event RMSE was slightly higher under the heuristic correction. Relative to the uncorrected baseline, event MAE was higher at Yankee Stadium and lower at the other two venues. These descriptive slices do not establish transfer to new venues, seasons or event categories.

Collect and verify dated schedule versions and establish a stronger structured baseline before adding LLM text features. This experiment provides a small, assumption-dependent localized signal, incomplete evidence on transfer and no strict event exposure. July–September remains a reused validation block. Final model selection and the untouched October–December test remain open.

## Reproduce

Run these commands from the workspace root with a new output directory. The first command fits three new fold checkpoints and requires CUDA.

```bash
run_dir=outputs/nyc_stage2/residual_correction_002
~/.venvs/mie1517-nyc/bin/python -B outputs/nyc_stage2/residual_correction_001/build_forward_folds.py --output "$run_dir"
OPENBLAS_NUM_THREADS=4 ~/.venvs/mie1517-nyc/bin/python -B outputs/nyc_stage2/residual_correction_001/run_corrections.py --output "$run_dir"
~/.venvs/mie1517-nyc/bin/python -B outputs/nyc_stage2/residual_correction_001/make_figures.py --output "$run_dir"
```
