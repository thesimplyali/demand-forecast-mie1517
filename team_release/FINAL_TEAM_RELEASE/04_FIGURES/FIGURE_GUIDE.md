# Figure guide

- [Training demand heatmap](demand_heatmap.png) and [original architecture](cnn_lstm_architecture.png) introduce the problem.
- [Mask geometry and timeline](mask_geometry_and_timeline.png) explains local target exclusions.
- [Learning curves](stage1_learning.png) mark each selected checkpoint. [Forward residuals](forward_residuals.png) show the scale and tail of the new labels.
- [Complete-system comparison](complete_comparison.png) displays pooled and event-local errors. [Event ablation](event_information.png) uses paired intervals and labels sample counts.
- [Citywide totals](citywide_comparison.png) use departures per hour. [Fixed development maps](fixed_validation_maps.png) use a previously selected validation hour with consistent scales.

The development maps illustrate error patterns. The reserved demonstration awaits an authorized holdout run.
