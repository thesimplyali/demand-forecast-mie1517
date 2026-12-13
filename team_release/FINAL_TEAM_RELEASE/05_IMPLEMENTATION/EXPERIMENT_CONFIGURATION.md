# Final experiment configuration

- CNN–LSTM has width 32, hidden dimension 64, 44,545 parameters, six steps and lags 0, 24 and 168 hours per step.
- Adam 0.001, seed 0, batch sizes 32 train and 64 validation, 50-epoch maximum, patience 5, restore lowest full-support validation MSE. Training maxima are measured before the selection cutoffs.
- Target-loss mask and geometry retain the existing 1 km / start minus 2 h / expected end plus 3 h design with heuristic known-by eligibility.
- Boosting uses shared training rows at fixed capacity and the settings in [model configuration](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/stage2/models.json).
- Runtime environment is NVIDIA RTX A5000, driver 596.71, PyTorch 2.11.0+cu128, CUDA 12.8, cuDNN 91900. [Exact environment and input hashes](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/forward_folds.json)
- No hyperparameter search or post-development tuning was used in this run.

[Fit and timestamps](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/fit_plan.json) · [Feature names, data types and availability](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/stage2/feature_schema.json)
