# Draft protocol for the reserved quarter

**Group approval pending.** The October–December 2024 targets are reserved and have not been opened for this evaluation.

1. **Freeze the primary scientific contrast.** Compare C calendar-only and C structured-event corrections on the same C reference forecast. Primary metric is paired C structured-minus-calendar matched-event MAE. Lower is better. Preserve equal weighting of event cases, then report RMSE, bias, event/control row counts and paired week blocks. Treat A versus C as an additional system comparison.
2. **Freeze the operating candidate.** For event-local accuracy the provisional development leader is System A structured. Include both A and C CNN–LSTM forecasts and both calendar boosters, A structured, C structured, same hour last week at 1,000 m, and B as a historical comparator. Event gating is an optional, predeclared sensitivity. If a pooled operating endpoint is chosen, sign that alternate decision before the run.
3. **Freeze support and exposure.** Use the original 29 × 16 grid, 247 training-active cells and eligible NYC-local target hours strictly in the held-out quarter. Use legal historical lags available before each origin. Use eligible point anchors within 1 km or containing cell, target midpoint in [start−2 h, expected end+3 h), and the exact heuristic known-by cutoff. Apply the existing ±7/14-day whole-window matching protocol to eligible same-location/control hours within the test quarter. Record exclusion counts, catalog hashes and cases with no matched controls. Do not change geometry or use realized schedules.
4. **Freeze statistical reporting.** Use identical targets for every candidate; paired percentile intervals use 10,000 event-start week draws (seed 1517) for match contrasts, and target-hour week blocks for pooled outcomes. Report matched RMSE and bias, native exposure, matched controls, pooled MAE/RMSE, outside-exposure and citywide totals. Citywide endpoints sum the forecast and actual over active cells before scoring by hour. If there are no matched cases, report the primary estimate as unavailable. With one block give the descriptive estimate without an interval. With very few blocks or dominant venues label intervals unstable and show counts and per-group estimates rather than asserting generalization.
5. **Freeze a demonstration rule.** Reserve the first chronologically eligible matched event, tie-breaking on event ID, then its first eligible post-expected-end hour. If this set is empty use the first eligible evaluation hour labeled as an ordinary example. Use shared demand scales and a symmetric actual-minus-forecast residual scale. Do not choose by error.
6. **Group sign-off before outcome access.** Record sign-off, timezone, exact weights/configuration hashes, predictors, exposure decisions, metrics, uncertainty and demonstration rule. Execute once. Log any technical failure and make only outcome-blind recovery changes. Report all prespecified metrics without post-test model selection or tuning.

Proposed model artifacts for the freeze:

| System | Candidate component | Artifact path | SHA-256 |
| --- | --- | --- | --- |
| B | hgb_calendar | `outputs/nyc_stage1/event_masked_pipeline_001/correction/hgb_calendar.joblib` (project-only, [retrieval instructions](../RELEASE_DEPENDENCIES.md)) | `83b6e99d408d3ff5fd29c7d9155c24ea207d34e8a47d446a3f968b0897ab79fa` |
| B | hgb_structured | `outputs/nyc_stage1/event_masked_pipeline_001/correction/hgb_structured.joblib` (project-only, [retrieval instructions](../RELEASE_DEPENDENCIES.md)) | `8339aee346455bd9e29c8159005c27c8bf7b1296e702ebf52804067004b25617` |
| B | main | `outputs/nyc_stage1/event_masked_pipeline_001/main/checkpoint.pt` (project-only, [retrieval instructions](../RELEASE_DEPENDENCIES.md)) | `18fe3a5bd2be3297c496cb86bda4e0df73601c54e7be36769e27a3a3062f809b` |
| C | Calendar booster | `outputs/nyc_stage1/event_masked_pipeline_002/stage2/hgb_calendar.joblib` (project-only, [retrieval instructions](../RELEASE_DEPENDENCIES.md)) | `8528cd66d38891113b2ac641d141d1d4faa8f2b9a955f0bf55c4e96cfe76286b` |
| C | Structured booster | `outputs/nyc_stage1/event_masked_pipeline_002/stage2/hgb_structured.joblib` (project-only, [retrieval instructions](../RELEASE_DEPENDENCIES.md)) | `587b5b84c81ec4bcbe5675b0f679cb40f0f199d4f2dde151eaf23b2f3fc09161` |
| A | CNN–LSTM reference | `outputs/nyc_stage1/spatial_resolution_001/cnn_lstm_1000m.pt` (project-only, [retrieval instructions](../RELEASE_DEPENDENCIES.md)) | `7da1cc25eef03854f9e911e243b1a23035cf8354a50bfbba40dfddd0eecb9d1e` |
| A | Calendar booster | `outputs/nyc_stage2/event_capacity_ablation_001/hgb_calendar_31.joblib` (project-only, [retrieval instructions](../RELEASE_DEPENDENCIES.md)) | `13980c5895a6e0a2917442a5682c50aece24a9eedb99f70e1b6628a075ff88e5` |
| A | Structured booster | `outputs/nyc_stage2/nonlinear_event_correction_001/1000m/hgb_structured.joblib` (project-only, [retrieval instructions](../RELEASE_DEPENDENCIES.md)) | `2d53d9e0b5b6e9bc39b545f5ca6a63c35bd02a6baff241ef72a9bb4f231e6b60` |
| C | CNN–LSTM reference | `outputs/nyc_team_handoff/final_verification_001/convergence/checkpoint.pt` (project-only, [retrieval instructions](../RELEASE_DEPENDENCIES.md)) | `9097229e725e7a4afdaa3631a1a990df86b534c457062b6d4a2dab446a93c9d2` |

Relevant configuration and input versions:

| Configuration | Source | SHA-256 |
| --- | --- | --- |
| A reference configuration | [experiment.json](../08_REFERENCE/project/outputs/nyc_stage1/spatial_resolution_001/experiment.json) | `8c912867176536d1f24e1e3371fa71153df325156bf086d860834b7323838fcb` |
| A calendar configuration | [metadata.json](../08_REFERENCE/project/outputs/nyc_stage2/event_capacity_ablation_001/metadata.json) | `efb88b542462bfee3373bb6f4b956892b34b19cc95960ac77833dc2b4a7f7ee7` |
| A structured configuration | [model_config.json](../08_REFERENCE/project/outputs/nyc_stage2/nonlinear_event_correction_001/1000m/model_config.json) | `a760851a1a3cb3bed1b33a988f49067377a6e190f18d4c3a13494d2f8d578cae` |
| B reference configuration | [config.json](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_001/main/config.json) | `9c065116583a64b76111976a511ae40972aeeea59aa9b480dc71f734fa488abc` |
| B booster configurations | [model_provenance.json](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_001/correction/model_provenance.json) | `5c17cc906995d20bad6e9067e98b3f0ad3c93badcad7cf5ed0b5ea8b33a40311` |
| C reference configuration | [config.json](../08_REFERENCE/project/outputs/nyc_team_handoff/final_verification_001/convergence/config.json) | `5561b3ba6ea66e31ccc1c7b9c13c702fd7d8e9332b608aecb94f418133af79f7` |
| C booster configurations | [models.json](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/stage2/models.json) | `fb90709980fcf56b50a0fd6051eb56be983a7e4780092ed03fd7827e86c48498` |
| Exposure catalog | [nyc_events_model_569.csv](../08_REFERENCE/project/inputs/events_model/nyc_events_model_569.csv) | `730435318222b81429850cac647d0c4e26f203ed3df45e16a2cf6b59ce1e25d2` |
| Geometry and known-by policy | [run_corrections.py](../08_REFERENCE/project/outputs/nyc_stage2/residual_correction_001/run_corrections.py) | `515c31cca7af98dba21d47ed0fff7b2894747a9d97ffd9f3d56d40eed4d55236` |
| CNN–LSTM definition | [model.py](../08_REFERENCE/project/repo/src/model.py) | `0488170930d1cc05445380552916dbdac48421b4cdb3b2647b6a498abe4009c2` |
| Lag and split eligibility | [demand.py](../08_REFERENCE/project/repo/src/demand.py) | `533045a66a3521fbaf2798fdd7e72962bc5886b24f8a522c54632da10f51c11f` |
| Forecast gating and shared feature/eval logic | [run_pipeline.py](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_001/run_pipeline.py) | `16f690a1e0e3e59956aa03f5d203f69d2936f02ee65ee7038e5f0d2943a73633` |
| Canonical scoring procedure | [fit_and_compare.py](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/scripts/fit_and_compare.py) | `7bd91af10b1ddd0bc27700cb97a979a4185aa06239b84bf0384ecbc73f6d9bae` |

[Candidate decision rationale](MODEL_SELECTION_AND_DECISION.md) · [Holdout status](TEST_SET_NOT_OPENED.md)
