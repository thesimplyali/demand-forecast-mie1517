# Model and artifact dependencies

| Consumer | Required inputs | Reproducibility role |
|---|---|---|
| System A inference | Original unmasked CNN–LSTM, exact matched-capacity calendar and structured boosters | Fixed scientific comparator. |
| System B inference and historical audit | Archived masked checkpoint, archived boosters and saved Q3/forward predictions | Reconstruct the 25-cap comparison and earlier notebooks. |
| System C inference | Reused epoch-32 checkpoint, same grid/scale and canonical calendar plus structured boosters | Generates all four strategies. |
| C Stage 2 refit | Three new forward checkpoints and residual Parquets, event features, fixed sampled keys and weights | Reconstruct forward errors and weighted dataset. |
| C forward fits | Source CNN–LSTM, original trainer and masking loss, same 1,000 m history, chronology and catalog | Changes cap only. |
| Notebook and package | Metrics, chronology, statistical artifacts, figures | Scientific reporting without fitting or model copies. |

- [Reused reference and checkpoint hash](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/reference_replay.json) · [Forward checkpoints and leakage guard](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/forward_folds.json)
- [Feature training data](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/stage2/dataset_provenance.json) · [New boosters](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/stage2/models.json)
- [Archived B dependencies](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_001/artifact_manifest.sha256) · [Convergence and prior verification archive](../08_REFERENCE/project/outputs/nyc_team_handoff/final_verification_001/artifact_manifest.sha256)
- [Inventory before changes](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/PRE_FLIGHT_INVENTORY.md)

Old notebook and HTML bytes are retained in the report archive. Their two former report paths are used for the new canonical course report. All model paths that earlier artifacts reference still resolve, including the deduplicated hyperparameter reference alias. [Model inventory](MODEL_INVENTORY.md)
