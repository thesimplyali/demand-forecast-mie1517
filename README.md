# Beyond the Routine: LLM-Informed Event-Aware Bike-Share Forecasting

MIE1517 (Fall 2026), Team 5. Hourly bike-share departures per grid cell in New York, Chicago and Toronto, with a
frozen CNN-LSTM for routine demand and a small residual adapter that corrects it after events, using event features
extracted by open LLMs.

**Start with the report:** [`final_report/MIE1517_Team5_Final_Report.ipynb`](final_report/MIE1517_Team5_Final_Report.ipynb)
(or the `.html` next to it). It runs on a CPU in about 2 minutes and trains nothing.

| Folder | What |
|---|---|
| `final_report/` | the report, its helpers, saved results and trained adapters, and the LLM features companion (Part C) |
| `event_adapter/` | stage 2: the adapter code, the Colab notebooks used for training and the one-time test, and the processed data |
| `baseline_handoff/` | the stage 1 specification: grids, stations and the event mask used to train the baselines |
| `src/`, `0*_*.ipynb` | trip cleaning and the event catalogs for the three cities |
| `data/events/` | the event catalogs |
