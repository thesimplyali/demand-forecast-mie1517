# Inventory before changes

The original unmasked fit, the 25-cap masked fit, and the 50-cap convergence checkpoint are present. The longer-trained reference was located via the final verification manifest and protocol. Only its three forward folds and two residual models need new fitting, subject to checkpoint replay.

| Role | Workspace-relative path | Bytes | SHA-256 |
|---|---|---:|---|
| A reference | `outputs/nyc_stage1/spatial_resolution_001/cnn_lstm_1000m.pt` | 184961 | `7da1cc25eef03854f9e911e243b1a23035cf8354a50bfbba40dfddd0eecb9d1e` |
| A calendar | `outputs/nyc_stage2/event_capacity_ablation_001/hgb_calendar_31.joblib` | 149656 | `13980c5895a6e0a2917442a5682c50aece24a9eedb99f70e1b6628a075ff88e5` |
| A structured | `outputs/nyc_stage2/nonlinear_event_correction_001/1000m/hgb_structured.joblib` | 150182 | `2d53d9e0b5b6e9bc39b545f5ca6a63c35bd02a6baff241ef72a9bb4f231e6b60` |
| B reference | `outputs/nyc_stage1/event_masked_pipeline_001/main/checkpoint.pt` | 184885 | `18fe3a5bd2be3297c496cb86bda4e0df73601c54e7be36769e27a3a3062f809b` |
| B calendar | `outputs/nyc_stage1/event_masked_pipeline_001/correction/hgb_calendar.joblib` | 149341 | `83b6e99d408d3ff5fd29c7d9155c24ea207d34e8a47d446a3f968b0897ab79fa` |
| B structured | `outputs/nyc_stage1/event_masked_pipeline_001/correction/hgb_structured.joblib` | 150243 | `8339aee346455bd9e29c8159005c27c8bf7b1296e702ebf52804067004b25617` |
| C existing reference | `outputs/nyc_team_handoff/final_verification_001/convergence/checkpoint.pt` | 184885 | `9097229e725e7a4afdaa3631a1a990df86b534c457062b6d4a2dab446a93c9d2` |
| B OOS 2023Q4 | `outputs/nyc_stage1/event_masked_pipeline_001/folds/2023Q4/checkpoint.pt` | 184885 | `5f66a237400ad493df5e89d4a3096ea6ed37ff3f4d9f0279b98043c87a8a234d` |
| A OOS 2023Q4 | `outputs/nyc_stage2/residual_correction_001/folds/2023Q4/checkpoint.pt` | 184885 | `e7aa5ebb8fb3d9db998de51a8dcd35ade8328b3c0260c4046e8ab1507d75248a` |
| B OOS 2024Q1 | `outputs/nyc_stage1/event_masked_pipeline_001/folds/2024Q1/checkpoint.pt` | 184885 | `9b7d6ecfec6bf0c85544cb49a98a39bc1783e0086836af8af592e267ea822b15` |
| A OOS 2024Q1 | `outputs/nyc_stage2/residual_correction_001/folds/2024Q1/checkpoint.pt` | 184885 | `048b4235b246c1a45def8dbe10bc148cad51e7f3dd4a20aca48d3a95b3821913` |
| B OOS 2024Q2 | `outputs/nyc_stage1/event_masked_pipeline_001/folds/2024Q2/checkpoint.pt` | 184885 | `118e52510ef291da95348fc48eff11b490f73348e52437dacb65bb05c32633b7` |
| A OOS 2024Q2 | `outputs/nyc_stage2/residual_correction_001/folds/2024Q2/checkpoint.pt` | 184885 | `95c72e39879a44e426ee25b0cfadf8cf35f2dfc15ecf5c90cc9c4df2800c5ca0` |

- Grid and chronology use `repo/src/{demand,model}.py`, `tools/nyc_cnn_lstm_training.py`, and the existing 1,000 m demand artifact with a timestamp filter.
- Loss and fit reuse `event_masked_pipeline_001/{mask_loss,train_masked}.py`. Fold indices and exports use the established forward-fold planner. Exposure uses the existing event CSV, geometry and availability rules in `residual_correction_001/run_corrections.py`.
- Both residual models use the frozen sampling key archive and feature/sampling conventions from `nonlinear_event_correction_001` and capacity settings from `event_capacity_ablation_001`. The evaluation reuses `event_masked_pipeline_001/validation_predictions.npz` and `event_analysis_001/primary_cell_hour_errors.parquet`.
- The existing course notebook, report and historical handoffs document the previous results. Prior experiment manifests reference the listed model paths. The final handoff can point to canonical binaries by path and SHA-256.
