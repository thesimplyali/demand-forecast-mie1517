# Part C: event features extracted by open LLMs

MIE1517 final project, Team 5 ("Beyond the Routine: LLM-Informed Event-Aware Bike-Share Forecasting"). Part C by Iman Jebellat.

Open **`Part_C_LLM_event_features.ipynb`** (or the exported `Part_C_LLM_event_features.html`). It runs top to bottom on a CPU in about a minute, because it reads the saved LLM answers.

## Folder

| Path | What |
|---|---|
| `Part_C_LLM_event_features.ipynb` | the report: data, model, pilot, full run, qualitative results, new data, related work, discussion |
| `data/events/` | the 1,999 pre-event listings (input) |
| `data/pilot_events.csv` | the 108 pilot events (the notebook redraws and checks them) |
| `data/new_events.csv` | three listings from autumn 2025, for section 7 |
| `eventfeat/` | the package: feature wording (`schema.py`), prompts, LLM back-ends, parsing, cache, aggregation, ICC, checks, figures |
| `results/pilot/cache.jsonl` | every pilot answer (2,256) |
| `results/full/` | every full-run answer (11,994), the run log and the feature tables for stage 2 |
| `scripts/run_extraction.py` | the full run (3 models, all events; 3 h 47 min on an RTX A5000) |
| `scripts/run_new_events.py` | the main model on new listings (a few minutes on a GPU) |
| `notebooks/` | the Colab notebooks used for the pilot and the full run, kept as run |
| `tests/` | tests with a fake LLM (`python -m pytest -q tests`) |
| `figures/` | the five figures of the report |

## Running the LLMs

Install PyTorch with CUDA, then `pip install -r requirements.txt`.

    python scripts/run_new_events.py          # section 7: new events (GPU)
    python scripts/run_extraction.py          # the full run again, into results/rerun/

Or set `RUN_LLM = True` in the first cell of the notebook on a GPU (e.g. Colab). A re-run on another GPU or number format gives slightly different answers (section 5 of the report), so the saved answers in `results/` are the reference.

## Files for stage 2

- `results/full/features_V1_Qwen3.5-9B.csv`: eight encoded features per `event_id` (main table).
- `results/full/features_V3_panel.csv`: three-model median, spread between models (`__sd`), number of models (`__n`, always 3).
