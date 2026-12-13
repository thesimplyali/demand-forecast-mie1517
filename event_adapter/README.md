# Post-event adapter on the frozen baselines (3 cities x 3 grid sizes)

Each setup (New York, Chicago or Toronto; 500 m, 1 km or 2 km cells) has two frozen baselines, both trained with
the M1-CW recipe (CNN-LSTM with calendar and weather inputs) by the team:

- **baseline**: trained with the event mask, so it never fitted event cell-hours. This is the adapter's base.
- **baseline + event flag**: the same model with one more input per cell, the 0/1 event mask for the target hour,
  trained on all cell-hours.

A small adapter learns a correction to the baseline's forecast in the hours around the end of an event, from the
baseline's last LSTM hidden state and a set of event inputs per cell. The comparison is actual demand vs the baseline
vs the baseline + event flag vs the LLM adapter.

```
final forecast = act(z + window * delta) * active
```

- `act`: the baseline's own output activation. New York uses ReLU. Chicago and Toronto use Softplus: their demand is
  sparse and a ReLU output collapsed to zero during the team's training.
- `z`: the baseline's head output before `act`. `act(z) * active` is the baseline's own forecast.
- `delta`: the adapter's output, from [hidden state (64 channels), event inputs] through a 3x3 conv and two 1x1 convs.
  The 3x3 conv lets a cell see its neighbours. The last layer starts at zero, so an untrained adapter returns the
  baseline exactly.
- `window`: 1 on post-event cell-hours, 0 elsewhere. A post-event cell-hour is:
  - a cell whose centre is within 1 km of a point venue, or the cell that contains it;
  - a target-hour midpoint from 1 hour before to 3 hours after the expected end;
  - an event known by the forecast origin.

  Outside the window the forecast is the baseline's, unchanged.

These cell-hours lie inside the event mask the baseline was trained with, so it never fitted them.

The adapter only runs on the smallest block of cells that holds every venue's cells, plus a margin of one cell. With
a 3x3 receptive field and a loss only on window cells, this gives exactly the same result as the full grid, and it
keeps the 500 m grids fast.

## Data splits

| period | role |
|---|---|
| Jan 2023 – Mar 2024 | adapter training |
| Apr – Jun 2024 | choosing the number of epochs (early stopping); then the adapter is refit on Jan 2023 – Jun 2024 for that many epochs |
| Jul – Sep 2024 | validation, scored once at the end; never used for any choice |
| Oct – Dec 2024 | reserved test quarter: not in `data/`; refused without `--final-test` |

## Input sets

The sets are nested, so each comparison changes one thing. The default run trains `llm` only.

| variant | channels (New York / Chicago / Toronto) | adds |
|---|---|---|
| `timing` | 18 / 21 / 17 | in window, hour from expected end (-1, 0, +1, +2), distance to venue, containing cell, event type (one per league or show in that city), hour of day, weekend, number of events |
| `venue` | 23 / 28 / 22 | venue one-hot, postseason |
| `llm` | 31 / 36 / 30 | LLM panel: log attendance, log total attendance of overlapping events, high stakes, attendance spread across the 3 LLMs, log attendance by phase |

- If several events cover a cell-hour, the event with the latest expected end supplies the inputs. The number of
  events and the total attendance count all of them.
- In doubleheaders, game 2 is listed a few minutes after game 1. It gets no post-event window of its own, so the
  crowd is counted once.

## Folder

```
event_adapter/
  train_adapter.py         training and evaluation of one setup (--city, --cell)
  make_figures.py          figures and tables for one setup: actual vs the two baselines vs the LLM adapter
  summarize_runs.py        one table and one figure across the 9 setups
  prepare_data.py          builds data/ from the two baseline releases (already done)
  colab_multicity.ipynb    the Colab notebook (validation runs of all 9 setups)
  colab_final_test.ipynb   the one-time final test on October – December 2024
  check_test_package.py    checks data_test/ without opening the test quarter
  adapter/                 cities.py (venues, event types, weather station, holidays, release checks),
                           data.py (inputs, mask, window), model.py (baselines, adapter), metrics.py (scores,
                           bootstrap), report.py (summary tables)
  m1cw/                    the team's M1-CW code, unchanged
  tests/test_adapter.py    checks that need no training
  data/
    MANIFEST.csv           every file with its source and checksum
    <city>/                events.csv, llm_panel_features.csv (median of 3 LLMs), weather.csv
    <city>/<500m|1km|2km>/ demand.npz (Jan 2023 – Sep 2024), baseline.pt, flag.pt, and each one's example
                           forecast from the release (fixture_*.npz, used by the checks)
  data_test/                the same layout through December 2024, for the final test only
```

Weather stations: Central Park (New York), Chicago Midway, Toronto Billy Bishop. Toronto's reports carry no
precipitation amount, so its baselines use 0/1 "precipitation reported" from the weather codes. Toronto's calendar
uses Ontario holidays.

## Run in Colab

1. Upload `event_adapter_v5.zip` to a folder named `MIE1517` at the top of your Google Drive, so the file is at
   `MyDrive/MIE1517/event_adapter_v5.zip`. The notebook extracts it every time it runs. That replaces the code and
   `data/` and keeps `outputs/`.
2. Open `colab_multicity.ipynb` in Colab (File > Upload notebook).
3. Runtime > Change runtime type > T4 GPU.
4. Run all cells. The notebook:
   - mounts Drive and extracts the zip;
   - runs the checks;
   - does a short smoke run;
   - trains the 9 setups, 20 seeds each, skipping the ones already finished;
   - makes the figures and the summary across setups;
   - downloads them as `multicity_results.zip`, without the trained adapters.

From a terminal in this folder the same steps are:

```bash
python tests/test_adapter.py
python train_adapter.py --city chicago --cell 1000
python make_figures.py outputs/chicago_1000
python summarize_runs.py outputs
```

## Checks built into each run

The first lines of `log.txt` confirm, and the run stops if any fails:
- both checkpoints use the same grid, active cells and weather scaling;
- the active cells and the scale match the demand data;
- the rebuilt event mask matches the one the baselines were trained with (number of masked training cell-hours);
- both baselines' validation MAE on all active cell-hours matches the release within 0.002.

`python train_adapter.py --city <city> --cell <cell> --dry-run` builds and checks every input and runs both frozen
baselines, without training.

## Outputs (`outputs/<city>_<cell>/`)

| file | content |
|---|---|
| `summary.md` | the main tables |
| `post_event_contrasts.csv` | MAE change and 95% interval: flag vs baseline, the adapter vs each baseline; as one adapter and as the seed-averaged forecast |
| `post_event_scores.csv` | scores overall and by phase, league and venue, for both baselines, every seed and the seed-averaged forecast |
| `full_grid_scores.csv` | scores on all active validation cell-hours |
| `epoch_selection.csv` | epochs chosen per seed, holdout loss vs the baseline |
| `post_event_predictions_validation.csv.gz` | one row per validation post-event cell-hour: actual, baseline, flag, every adapter |
| `training_history.csv` | train and holdout loss per epoch |
| `adapters/*.pt` | the trained adapters |
| `run_info.json`, `log.txt` | counts, checks and settings |
| `figures/` | from `make_figures.py` |

`summarize_runs.py outputs` writes `summary_all.md`, `summary_all.csv` and `summary_all.png` to `outputs/`. Two
scores:
- **per cell-hour**, as the adapter was trained. MAE shrinks with the cell size, so compare grid sizes through the
  percent change against the baseline.
- **venue area**: departures summed over an event's window cells, per hour.

How to read the changes: a negative change means the candidate has the lower error. "One trained adapter" averages
the change over seeds, and its interval resamples event dates and seeds. "Seed-averaged forecast" averages the 20
seeds' forecasts first, and its interval resamples event dates only.

## Final test (once)

The test quarter (October – December 2024) is scored once, for all models, after everything is fixed on validation
and the team agrees. Run `colab_final_test.ipynb`: set `TEAM_AGREED = True` (and `VARIANTS`, if the team wants the
timing-only adapter as well), then run all cells. For each setup it retrains the adapter with exactly the validated
recipe and scores it on validation and on the test quarter:

```bash
python check_test_package.py
python train_adapter.py --data data_test --final-test --city nyc --cell 1000 --out outputs/final_test/nyc_1000
python make_figures.py outputs/final_test/nyc_1000 --split test --data data_test
python summarize_runs.py outputs/final_test --split test
```

- **`data_test/`**: the same layout as `data/`, through December 2024. `check_test_package.py` confirms that
  everything before October 2024 is identical to `data/` and that the test inputs are complete, without scoring
  anything on the test quarter.
- **Weather:** the team's IEM query with the end date moved to 2025-01-01. Each file starts with the release file
  byte for byte (`data_test/weather_acquisition.json`).
- **Test hours:** 2,189 target hours. The team's rule drops 19 hours whose target or inputs touch the 3 November 2024
  clock change.
- **Test events:** 68 (New York), 46 (Chicago) and 45 (Toronto) venue events, mostly NBA and NHL, so the test also
  checks arena events that validation barely had.
- **Results:** `test_summary.md` and the other `test_*` files per setup, and `summary_all_test.*` across setups. The
  files without the prefix are validation from the same runs; they should match the earlier validation runs.
- **Guard:** without `--final-test`, any demand file that reaches October 2024 is refused.

## Limitations to state in the report

- **Validation is one summer quarter:** baseball is 72–81% of the validation venue events in each city (New York
  43 of 60, Chicago 77 of 95, Toronto 40 of 52). There are no NBA games, conventions or shows, and at most two NHL
  games per city, so the results say little about winter arena events.
- **Similar signals:** the LLM attendance is close to what venue and league already tell, and high_stakes is close
  to the postseason flag.
- **Possible knowledge of outcomes:** the LLMs may know actual 2023–24 attendance from their training data.
- **Missing events:** the catalogs have no concerts, so post-concert crowds are not in the window.
- **Training labels are in-sample:** the adapter learns from the baseline's hidden state on training-period hours
  that the baseline never fitted, because they were masked.
- **GPU nondeterminism:** cuDNN runs in deterministic mode, but small differences between GPU types are possible.
