# Reference source map

The `project/` subtree preserves the exact project-relative layout for the selected Python files and evidence. Archived JSON and SHA-256 records retain their original project paths, software versions and fingerprints. The [release manifest](../MANIFEST.sha256) applies to this extract. The archived manifests record a larger workstation experiment.

| Role | Included implementation |
|---|---|
| CNN–LSTM architecture, input sequences and fit | [Model](project/repo/src/model.py), [demand and eligibility](project/repo/src/demand.py), [training utilities](project/tools/nyc_cnn_lstm_training.py) |
| Station and distance utilities | [Preprocessing definitions](project/repo/src/citibike.py) |
| Event semantics, schedule features and loss | [Event geometry and as-of use](project/outputs/nyc_stage2/residual_correction_001/run_corrections.py), [masked target loss](project/outputs/nyc_stage1/event_masked_pipeline_001/mask_loss.py), [tiny synthetic loss test](project/outputs/nyc_stage1/event_masked_pipeline_001/test_masked_loss.py) |
| Protocol, epochs and frozen reference replay | [Canonical Stage 1 forward trainer](project/outputs/nyc_stage1/event_masked_pipeline_002/scripts/train_forward.py), [historical masked-fit implementation](project/outputs/nyc_stage1/event_masked_pipeline_001/train_masked.py), [forward-fold planner and export](project/outputs/nyc_stage2/residual_correction_001/build_forward_folds.py) |
| Sampling, feature blocks, boosting and gate | [Frozen nonlinear conventions](project/outputs/nyc_stage2/nonlinear_event_correction_001/run_nonlinear.py), [shared forecasting helpers](project/outputs/nyc_stage1/event_masked_pipeline_001/run_pipeline.py), [canonical training and scoring](project/outputs/nyc_stage1/event_masked_pipeline_002/scripts/fit_and_compare.py) |
| Evaluation, visualization and verification | [Matched-window helpers](project/outputs/nyc_stage2/residual_correction_comparison_001/run_comparison.py), [paired metric utilities](project/outputs/nyc_team_handoff/final_verification_001/scripts/analyze_saved.py), [figure source](project/outputs/nyc_stage1/event_masked_pipeline_002/scripts/make_figures.py), [system verification](project/outputs/nyc_stage1/event_masked_pipeline_002/scripts/verify_system.py) |
| Frozen configurations and schema | [Fit plan](project/outputs/nyc_stage1/event_masked_pipeline_002/fit_plan.json), [forward-fold provenance and full environment](project/outputs/nyc_stage1/event_masked_pipeline_002/forward_folds.json), [feature schema](project/outputs/nyc_stage1/event_masked_pipeline_002/stage2/feature_schema.json), [booster configuration](project/outputs/nyc_stage1/event_masked_pipeline_002/stage2/models.json) |
| Event schedule input | [569-record catalog](project/inputs/events_model/nyc_events_model_569.csv) |

For review of the fitted results, open the [editable notebook](nyc_final.ipynb) with its saved outputs, the [offline course report](COURSE_REPORT.html) or the [complete results chapter](../03_RESULTS/COMPLETE_RESULTS.md). For optional execution, first restore the files in [release dependencies](../RELEASE_DEPENDENCIES.md).
