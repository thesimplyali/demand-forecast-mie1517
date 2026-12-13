# Slide text and speaker notes

## 1. Predict one hour of NYC departures
**Slide text** · One-hour-ahead started rentals · 2023–2024 · 29 × 16 final grid  
**Speaker 1** · Explain count targets, station-to-cell mapping and common support. Point to the training demand heatmap. [Demand figure](../04_FIGURES/demand_heatmap.png)

## 2. Space, recent time, daily and weekly context
**Slide text** · CNN neighborhoods → shared LSTM → next grid  
**Speaker 1** · For a target at 18:00, finish observed history at 17:00. Daily and weekly channels use earlier dates. [Architecture](../04_FIGURES/cnn_lstm_architecture.png)

## 3. Mask training targets, then learn forward residuals
**Slide text** · 0.369% excluded · Three forward fits · Same rows for both boosters  
**Speaker 2** · Removal applies to the squared-loss entries. Event demand can reappear as historical input. Use one fold to explain why labels are frozen. Explain the local gate briefly. [Mask geometry](../04_FIGURES/mask_geometry_and_timeline.png)

## 4. What did event features add?
**Slide text** · C calendar 8.756 → C structured 8.193 matched-event MAE · A, B and C reported  
**Speaker 3** · Read the paired week interval from the chart. Explain fixed capacity and within-baseline interpretation. Mention that the data are development validation and that the matched cases are concentrated. [Incremental effect](../04_FIGURES/event_information.png) · [System comparison](../04_FIGURES/complete_comparison.png)

## 5. Reserved unseen forecast demonstration
**Slide text** · Target hour pending protocol approval · Actual / forecast / signed residual  
**Speaker 4** · After authorization, use a frozen selection rule and fixed demand and diverging error scales. Show at least one minute. The saved July–September map is an illustrative development figure. [Draft protocol](../07_FINAL_EVALUATION/HELDOUT_EVALUATION_PROTOCOL_DRAFT.md)

## 6. Decision and limitations
**Slide text** · Freeze the primary event comparison · A and C retained · Availability is heuristic  
**Speaker 4** · State the provisional operating candidate, the distinct C event comparison, and the single-evaluation plan.
