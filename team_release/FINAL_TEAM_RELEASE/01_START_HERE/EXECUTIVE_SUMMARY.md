# Executive summary

We forecast hourly counts of started Citi Bike trips on a 1,000 m lattice. A CNN encodes local neighborhoods and a recurrent model uses observed recent, daily and weekly demand. A second stage uses weighted tabular gradient boosting to predict errors of the first stage from earlier chronological forecasts.

We compared **A**, the original unmasked pipeline, **B**, the archived 25-cap masked pipeline, and **C**, the canonical longer-trained masked pipeline. Masking excludes direct squared-loss terms on 0.369% of active optimizer targets near scheduled events and preserves all valid observations and input histories. The selected C reference is epoch 32 of the original convergence study. We reused it and regenerated three forward folds before refitting both boosters on the same row keys, labels and weights.

Adding events to C's calendar booster changed matched-event MAE by **-0.562 [-0.903, -0.310]** and RMSE by **-1.737 [-2.521, -0.886]** departures per active cell-hour. The bracketed range is a paired 95% week-block interval, conditional on development data and this schedule catalog. This estimate specifically compares a shared baseline and shared calendar features. It separates event information from the ordinary benefit of residual correction.

C’s matched-event MAE was **9.019** for the CNN–LSTM, **8.756** with calendar correction and **8.193** with structured correction. The incremental reductions were **6.42% MAE** and **10.32% RMSE**.

Structured matched-event MAE/RMSE across A, B and C was **7.982/13.128**, **8.122/14.184** and **8.193/15.085**. The lowest matched-event MAE among the twelve variants was 7.982 (A structured). Lowest pooled MAE was 5.116 (C calendar). The local and pooled objectives can favor different forecasts. A remains a required control for the cost and benefit of masking.

The development results support the incremental predictive value of structured-event features in the event-masked two-stage system. They do not establish that masking itself improves forecasting relative to the original unmasked system.

The evaluation is developmental, since July–September 2024 served checkpoint selection and comparisons. Event schedules use heuristic availability, and 43 of 56 matched events are at Yankee Stadium. We propose matched-event MAE for the within-C scientific comparison. An operational candidate and the freeze require group approval before one reserved-quarter evaluation.

[Complete results](../03_RESULTS/COMPLETE_RESULTS.md) · [What remains](PROJECT_STATUS_AND_REMAINING_WORK.md)
