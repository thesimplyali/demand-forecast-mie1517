# Event masking and prediction gating

The original CNN–LSTM trains on all eligible active targets. It aims to forecast general demand and has no explicit schedule inputs. The masked variant tests a different assignment of forecasting work. The network learns from ordinary target errors, and a correction model can use a schedule when it is informative.

For each training cell-hour let A be the training-active indicator and E the eligible event exposure. The optimizer averages normalized squared forecast error with weight `A × (1−E)`. The denominator is the number of retained eligible entries in the batch. For example, when one of four active targets is exposed, the three retained squared errors sum and divide by three. Masked outputs have zero direct gradients. A batch with no retained entries skips the optimizer update. The selection objective and validation use the full established active support.

The main fit excluded 11,755 of 3,185,559 active optimizer entries (0.369%). Original counts, hours and histories stay intact. Demand observed during an event may enter a later legal history window and affect a forecast. The mask changes target-loss support, not the grid or the next-hour definition.

At inference, a second-stage **gate** takes the raw structured residual correction minus the raw calendar correction and adds that difference to baseline demand only at exposed cells. It clips the resulting forecast at zero. Unexposed cells preserve their CNN–LSTM forecast exactly. The gate is a calculation on two fitted boosters and uses no extra model file. [Mask counts and gradient checks](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/verification.json)
