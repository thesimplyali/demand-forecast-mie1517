# Chronological training and forward predictions

The main fit learns from the January 2023–June 2024 prefix. July–September 2024 is development validation. October–December 2024 remains reserved. An active cell has at least one observed departure among the eligible earlier optimization targets. Each fit scales departures by its earlier period’s maximum and undoes that scaling before scoring. Historical channels for rolling one-hour-ahead forecasts can use observations already available at that forecast origin.

| Forward model | Optimization period | Checkpoint-selection tail | New forecast labels |
|---|---|---|---|
| 2023Q4 | January–August 2023 | September 2023 | October–December 2023 |
| 2024Q1 | January–November 2023 | December 2023 | January–March 2024 |
| 2024Q2 | January 2023–February 2024 | March 2024 | April–June 2024 |

Training or checkpoint selection on a target would bias its residual. The three temporary model fits provide nine consecutive months of forward forecast support with each target strictly after both the optimizer and selection periods. They use the same network and mask rule as the reference. Each fold has its own earlier-only scale and active mask. The earlier 25-cap fits supplied System B labels. The 50-cap fits supply new System C labels. [Training journals and checkpoints](../05_IMPLEMENTATION/MODEL_INVENTORY.md)

The main longer-trained reference hit epoch 32 within a 37-epoch run after the archived 25-cap fit selected its last epoch. The fuller budget probes whether the cap was limiting, with the original selection criterion and early-stopping rule retained. Extra epochs improve pooled Stage 1 MSE on development, and the event-local effect must be checked separately. [Convergence results](../03_RESULTS/CONVERGENCE_RESULTS.csv)
