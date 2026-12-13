# Proposed Stage 2 training interface

Use one row per `(grid_version, cell_id, target_hour)` for a given immutable Stage 1 run and forecast horizon. Join event records through a separate many-to-one feature aggregation so overlaps never duplicate the demand target. For training and scoring, preserve one prediction series per frozen checkpoint and support mask.

| Field | Meaning and availability |
|---|---|
| `grid_version`, `cell_id`, `active_training` | Versioned cell geometry and support fitted using data before the fold cutoff. Retain inactive cells with flags. |
| `target_hour_local`, `forecast_origin`, `timezone`, `split`, `fold_id` | One-hour target and its as-of time. In the current protocol the origin is the start of the target hour and demand is observed only through the prior hour. Preserve the original valid-hour manifest. Future offset-aware sources can add UTC and fold information after validation. |
| `baseline_prediction`, `stage1_checkpoint_sha256`, `stage1_fit_end_exclusive` | The frozen count forecast and its provenance. Its fit cutoff must precede or equal the target block start. |
| `calendar` | Weekday, local hour, month and any holiday flag with a documented as-of source. These can be computed before the forecast. |
| `event_asof` | For each contributing event record, retain ID, category, scheduled start, expected end, relative time to both, point distance in meters, geographic support, announcement timestamp and basis, and a schedule-version hash. Gate each field by evidence it was available at the forecast origin. Quantify sensitivity to heuristic availability, and require dated provenance for primary prospective claims. |
| `event_text_asof` / `text_features` | Optional dated event copy or embeddings from fields known by the origin. Retain original text hash, publication/version evidence and extractor/model version. Screen for post-event edits, realized attendance or outcomes, and unsupported route claims. A schedule timestamp alone does not date the prose. |
| `actual_demand`, `residual` | Labels only, observed after the target hour. `residual = actual_demand - baseline_prediction`, measured in departures. Forecast `baseline_prediction + predicted_residual` with any nonnegative clipping specified in the model contract. |

Use aligned point buffers for features with valid geometry. Record anchor-only cases as uncertain, and keep them outside the primary point-venue correction until there is a defensible support rule. Represent overlapping events as a union exposure flag plus the list or count of contributors. A missing event record represents unknown coverage. Never use actual attendance, realized end times, results, or demand outcomes inside features. The current diagnostic uses expected ends and retrospective schedule fields to define evaluation windows. Those fields still need independent as-of gating for prospective use.

## Forward residual construction

1. Choose Stage 1 training settings and declare chronological cutoffs before generating Stage 2 features. For each fold, use only observations earlier than its forecast block to fit Stage 1, fit the scaler and support, and choose the early-stopping checkpoint using an earlier chronological tail. Training-only fitting must respect the same lag and DST-valid-hour rules.
2. Use an expanding origin. One feasible example is fit through December 2023 and predict January–March 2024, then fit through March 2024 and predict April–June 2024. At each target origin, the model can consume only earlier observations. Save the forward predictions, fit cutoffs, grid, masks, scaler and checkpoint hashes. Form residuals only from the still-unseen targets after that block is scored. If a design uses Stage 1 hyperparameters chosen on later validation, disclose that prior selection when interpreting the forward folds.
3. Assemble Stage 2 supervised data from these forward predictions. Keep only one residual per fold, target and cell. Compare a calendar-only residual control with structured event features before testing text. If Stage 2 tuning is needed inside the training period, use a later chronological residual block or further rolling folds and document reuse.
4. July–September 2024 is the existing model-selection and diagnostic block. Use its residuals for validation evaluation. Generate none of the correction-model training labels from that block or from in-sample fitted Stage 1 outputs. Preserve October–December 2024 for a later frozen evaluation. Record the final grid, baseline, masks, feature availability policy and postprocessing before opening it.

No forward residual generation or Stage 2 fit was run for this diagnostic.
