# Storage consolidation

Scope covers checkpoint and joblib binaries in the stage outputs, handoffs and original 500 m baseline area. Sizes were measured after training, immediately before and after consolidation.

| Measure | Before | After |
|---|---:|---:|
| Model paths | 30 | 30 |
| Distinct files | 30 | 29 |
| Bytes over distinct files | 5,057,680 | 4,872,719 |
| Filesystem allocated bytes | 5,136,384 | 4,947,968 |

The verified alias at `outputs/nyc_stage1/hyperparameter_001/reference/checkpoint.pt` and canonical file `outputs/nyc_stage1/spatial_resolution_001/cnn_lstm_1000m.pt` have SHA-256 `7da1cc25eef03854f9e911e243b1a23035cf8354a50bfbba40dfddd0eecb9d1e`. Recorded action is **replaced redundant allocated copy with a hard link; both paths and hashes preserved**. This is the only removal of redundant storage. **184,961 payload bytes** were removed across distinct files. Unique artifacts deleted were zero. Historical B weights and all referenced earlier models are retained because of historical replay or reproducibility dependencies. No learned gate or extra convergence weight copies were produced.

[Machine-readable operation record](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/storage.json) · [Model inventory](MODEL_INVENTORY.md)
