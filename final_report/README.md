# Final report: Beyond the Routine (MIE1517 Team 5)

LLM-informed, event-aware bike-share forecasting in New York, Chicago and Toronto.

Open **`MIE1517_Team5_Final_Report.ipynb`** (or the exported `MIE1517_Team5_Final_Report.html`).

## Run it

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace MIE1517_Team5_Final_Report.ipynb
```

Or open it in Jupyter and choose *Run All*. It runs on a laptop CPU in about 2 minutes. It trains nothing: it loads
the frozen baselines and the 180 trained adapters and runs them.

The notebook needs the folders next to it in the repository (or in the submission zip):

| Path | What |
|---|---|
| `../event_adapter/` | stage 2 code; `data_test/` holds the processed inputs of all 9 setups (demand grids, weather, event listings, LLM features, frozen baselines) |
| `../src/citibike.py` | trip cleaning, used on the raw sample in section 2.2 |
| `report_utils.py` | the notebook's helpers: figures, tables and live inference |
| `results/final_test/` | the Colab GPU run: scores, saved predictions, training logs and the trained adapters (`*/adapters/llm_seed*.pt`) |
| `results/baselines/` | the training logs of the 9 stage 1 baselines |
| `results/llm/` | example LLM answers and two figures from Part C |
| `samples/` | one evening of raw Citi Bike trips (28 October 2024) and the station table |
| `figures/` | every figure in the report (written by the notebook) |
| `part_c_llm_features/` | the companion notebook on the LLM features (Part C), with its code and saved answers |
| `tools/plain_checkpoints.py` | rewrote the adapter files' metadata as plain Python so they load with `weights_only=True` on any torch version (weights unchanged) |

If the data is downloaded separately instead, unzip it so that `final_report/data/MANIFEST.csv` exists; the notebook
looks there first.

## What was trained where

- Stage 1 baselines: Colab GPU, trained by the team from the specification in `../baseline_handoff/` (grids,
  stations, event mask); model code in `../event_adapter/m1cw/`.
- LLM features: one RTX A5000, 3 h 47 min (`part_c_llm_features/scripts/run_extraction.py`).
- Stage 2 adapters and the one-time test: Colab GPU (`../event_adapter/colab_final_test.ipynb`).

## Submission zip

```bash
python tools/make_submission_zip.py
```

writes `MIE1517_Team5_final_report.zip` one folder up, with this folder, the code and the processed data it needs.
