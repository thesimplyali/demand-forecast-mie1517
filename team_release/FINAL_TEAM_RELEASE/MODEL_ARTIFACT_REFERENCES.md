# Model artifact references

The table is the model artifact manifest. Weights remain in the original project; the ZIP contains no fitted weight or booster binaries. Request the required files separately, preserve the paths below relative to the original project root, and check both size and SHA-256 before use. C’s reference is the reused epoch-32 convergence checkpoint. Its three forward checkpoints regenerate Stage 2 labels. The event gate derives from the two existing boosters, with no extra model file. [Execution dependencies](RELEASE_DEPENDENCIES.md)

| System | Model | Canonical project-relative path | Bytes | SHA-256 | Role |
| --- | --- | --- | --- | --- | --- |
| B | hgb_calendar | `outputs/nyc_stage1/event_masked_pipeline_001/correction/hgb_calendar.joblib` | 149341 | `83b6e99d408d3ff5fd29c7d9155c24ea207d34e8a47d446a3f968b0897ab79fa` | superseded archive |
| B | hgb_structured | `outputs/nyc_stage1/event_masked_pipeline_001/correction/hgb_structured.joblib` | 150243 | `8339aee346455bd9e29c8159005c27c8bf7b1296e702ebf52804067004b25617` | superseded archive |
| B | 2023Q4 | `outputs/nyc_stage1/event_masked_pipeline_001/folds/2023Q4/checkpoint.pt` | 184885 | `5f66a237400ad493df5e89d4a3096ea6ed37ff3f4d9f0279b98043c87a8a234d` | superseded archive |
| B | 2024Q1 | `outputs/nyc_stage1/event_masked_pipeline_001/folds/2024Q1/checkpoint.pt` | 184885 | `9b7d6ecfec6bf0c85544cb49a98a39bc1783e0086836af8af592e267ea822b15` | superseded archive |
| B | 2024Q2 | `outputs/nyc_stage1/event_masked_pipeline_001/folds/2024Q2/checkpoint.pt` | 184885 | `118e52510ef291da95348fc48eff11b490f73348e52437dacb65bb05c32633b7` | superseded archive |
| B | main | `outputs/nyc_stage1/event_masked_pipeline_001/main/checkpoint.pt` | 184885 | `18fe3a5bd2be3297c496cb86bda4e0df73601c54e7be36769e27a3a3062f809b` | superseded archive |
| C | 2023Q4 forward CNN–LSTM | `outputs/nyc_stage1/event_masked_pipeline_002/folds/2023Q4/checkpoint.pt` | 184885 | `022a4d9fd38c5e7dd967fe3d4bd8c01ec12f083dcfc2f259f08dc1232534d663` | reproducibility |
| C | 2024Q1 forward CNN–LSTM | `outputs/nyc_stage1/event_masked_pipeline_002/folds/2024Q1/checkpoint.pt` | 184885 | `0202296b2ac585f20e13e37162f8425ac1f157688d27f4aa1cff8fe719430aec` | reproducibility |
| C | 2024Q2 forward CNN–LSTM | `outputs/nyc_stage1/event_masked_pipeline_002/folds/2024Q2/checkpoint.pt` | 184885 | `2e214c5c18fcfc2810d39b495b32e4a0df2d3ea188ed521e41b10d7a9d11dbf5` | reproducibility |
| C | Calendar booster | `outputs/nyc_stage1/event_masked_pipeline_002/stage2/hgb_calendar.joblib` | 149110 | `8528cd66d38891113b2ac641d141d1d4faa8f2b9a955f0bf55c4e96cfe76286b` | canonical masked |
| C | Structured booster | `outputs/nyc_stage1/event_masked_pipeline_002/stage2/hgb_structured.joblib` | 150036 | `587b5b84c81ec4bcbe5675b0f679cb40f0f199d4f2dde151eaf23b2f3fc09161` | canonical masked |
| Earlier | A · checkpoint | `outputs/nyc_stage1/hyperparameter_001/A/checkpoint.pt` | 184885 | `49552d70d2611ef4d3435f016e3fd35d768de018fa054d1ace45102fb9604046` | retained archive |
| Earlier | B · checkpoint | `outputs/nyc_stage1/hyperparameter_001/B/checkpoint.pt` | 111285 | `c40d86b02b7708eefca7b3a01b8d967aef518d8148ef58bacab7b4983baff459` | retained archive |
| Earlier | C · checkpoint | `outputs/nyc_stage1/hyperparameter_001/C/checkpoint.pt` | 118197 | `33d71d4c4226ffbd9e7ad80db8bf1e3fa0b3ff6ec3b9aac832e2cca56c543bef` | retained archive |
| A | Hyperparameter reference alias | `outputs/nyc_stage1/hyperparameter_001/reference/checkpoint.pt` | 184961 | `7da1cc25eef03854f9e911e243b1a23035cf8354a50bfbba40dfddd0eecb9d1e` | retained alias |
| A | CNN–LSTM reference | `outputs/nyc_stage1/spatial_resolution_001/cnn_lstm_1000m.pt` | 184961 | `7da1cc25eef03854f9e911e243b1a23035cf8354a50bfbba40dfddd0eecb9d1e` | canonical control |
| Earlier | reference_250m · checkpoint | `outputs/nyc_stage1/spatial_resolution_250m_001/reference_250m/checkpoint.pt` | 212725 | `2749d98171693ac2b920e7e6dd46bc8ca4748ba803b94918198c50fd1c896c15` | retained archive |
| A | Calendar booster | `outputs/nyc_stage2/event_capacity_ablation_001/hgb_calendar_31.joblib` | 149656 | `13980c5895a6e0a2917442a5682c50aece24a9eedb99f70e1b6628a075ff88e5` | canonical control |
| Earlier | 1000m · hgb_calendar | `outputs/nyc_stage2/nonlinear_event_correction_001/1000m/hgb_calendar.joblib` | 71194 | `c2c58d576dd4e7e792b2b4597b0eada15f9585e5f832ac3c4fc723edbbaf10a4` | retained archive |
| A | Structured booster | `outputs/nyc_stage2/nonlinear_event_correction_001/1000m/hgb_structured.joblib` | 150182 | `2d53d9e0b5b6e9bc39b545f5ca6a63c35bd02a6baff241ef72a9bb4f231e6b60` | canonical control |
| Earlier | 500m · hgb_calendar | `outputs/nyc_stage2/nonlinear_event_correction_001/500m/hgb_calendar.joblib` | 146955 | `88915f2edc03683d3a80fc2fe6fce66451a8d1cc2e53552aadf5eef0ab5febc0` | retained archive |
| Earlier | 500m · hgb_structured | `outputs/nyc_stage2/nonlinear_event_correction_001/500m/hgb_structured.joblib` | 148626 | `5b3486baf9a0db691bdeaf858fd32f276e4c6edd68169e181a6dd44cb4314664` | retained archive |
| A | 2023Q4 forward CNN–LSTM | `outputs/nyc_stage2/residual_correction_001/folds/2023Q4/checkpoint.pt` | 184885 | `e7aa5ebb8fb3d9db998de51a8dcd35ade8328b3c0260c4046e8ab1507d75248a` | retained archive |
| A | 2024Q1 forward CNN–LSTM | `outputs/nyc_stage2/residual_correction_001/folds/2024Q1/checkpoint.pt` | 184885 | `048b4235b246c1a45def8dbe10bc148cad51e7f3dd4a20aca48d3a95b3821913` | retained archive |
| A | 2024Q2 forward CNN–LSTM | `outputs/nyc_stage2/residual_correction_001/folds/2024Q2/checkpoint.pt` | 184885 | `95c72e39879a44e426ee25b0cfadf8cf35f2dfc15ecf5c90cc9c4df2800c5ca0` | retained archive |
| Earlier | 2023Q4 · checkpoint | `outputs/nyc_stage2/residual_correction_comparison_001/500m/folds/2023Q4/checkpoint.pt` | 190453 | `f572738da00d9a93099dd9bf8a8db52dfc06c8a534816c9a811adb8c96c49d62` | retained archive |
| Earlier | 2024Q1 · checkpoint | `outputs/nyc_stage2/residual_correction_comparison_001/500m/folds/2024Q1/checkpoint.pt` | 190453 | `1a241186cfef4650d6ff109f64e2e97525b84f261396bd9949704ef0d708da66` | retained archive |
| Earlier | 2024Q2 · checkpoint | `outputs/nyc_stage2/residual_correction_comparison_001/500m/folds/2024Q2/checkpoint.pt` | 190453 | `54a9f91b3b7c1b59dd008690339405f195abbb0e7f3509a45b1bbab6c08e718f` | retained archive |
| C | CNN–LSTM reference | `outputs/nyc_team_handoff/final_verification_001/convergence/checkpoint.pt` | 184885 | `9097229e725e7a4afdaa3631a1a990df86b534c457062b6d4a2dab446a93c9d2` | canonical masked |
| Earlier | cnn_lstm | `repo/results/baseline/cnn_lstm.pt` | 190229 | `7b890ada2ffb29d75b307dee8d142e84cbefebfeedfe6d76ddf1b0f753eaf857` | retained archive |

Status, purpose and earlier Ridge coefficients are documented in the [full model inventory](05_IMPLEMENTATION/MODEL_INVENTORY.md).
