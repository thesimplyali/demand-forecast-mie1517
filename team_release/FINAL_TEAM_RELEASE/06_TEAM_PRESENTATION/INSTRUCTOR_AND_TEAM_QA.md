# Likely questions

1. **Departures or arrivals?** Departures at the observed start station. Arrivals would count trip ends in a separate target.
2. **Why a grid?** It gives the CNN a consistent neighborhood structure and lets forecasts be compared after aggregating resolutions.
3. **What does the LSTM process?** Six chronological per-cell CNN embeddings with previous-day/week demand channels.
4. **What is an epoch?** One pass through the optimizer examples. The saved checkpoint can be earlier than the last pass.
5. **Why extend 25 to 50?** The archived main fit chose its final epoch. The diagnostic reached a lower selection loss later with unchanged patience.
6. **What is actually masked?** Direct optimizer loss for active exposed targets. Source demand and lag relationships are preserved.
7. **Why temporary CNN–LSTMs?** Their later unseen periods provide realistic forward residuals for Stage 2.
8. **Why a booster?** The CNN–LSTM already models space and history; the remaining calibration is a small tabular prediction task.
9. **How can calendar help?** Clock and seasonal context can distinguish different expected errors at the same baseline demand.
10. **What changes when we add events?** The design matrix adds schedule, phase and geometry columns; rows, weights, targets and boosting capacity are shared.
11. **How is event gating different?** It adjusts final forecast values only in exposed cells. Optimizer masking changes the earlier learning signal.
12. **Why 1 km and −2/+3 h?** Inherited local exposure assumptions cover plausible before/after travel windows. They remain fixed in the controlled comparison.
13. **Why might MAE and RMSE disagree?** RMSE emphasizes large misses. Many small reductions in absolute errors can coexist with a few larger misses.
14. **Why might A lead locally?** It can learn from event targets too. The comparison reports errors, and one setup cannot identify mechanisms.
15. **Are event schedules demonstrably known in advance?** The primary policy estimates availability; the strict dated policy has zero eligible exposures.
16. **What does the interval mean?** It reflects paired performance over resampled development weeks for fixed forecasts, conditional on coverage and grouping.
17. **Is the catalog an LLM feature?** The predictors are explicit structured fields. Text descriptions have no learned role here.
18. **What remains?** Agree on the frozen protocol and run the authorized held-out evaluation once. [Protocol draft](../07_FINAL_EVALUATION/HELDOUT_EVALUATION_PROTOCOL_DRAFT.md)
