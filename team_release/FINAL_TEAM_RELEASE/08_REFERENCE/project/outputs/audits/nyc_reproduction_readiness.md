# NYC CNN–LSTM reproduction readiness

The 500 m baseline is ready for checkpoint replay once the WSL Python environment is set up. The recovered weights match the source at the tensor-key and shape level, and scoring the saved predictions against the transferred validation targets reproduces **MAE 2.581 and RMSE 4.955 departures per active cell-hour**. A fresh PyTorch forward pass is pending. This audit inspected files and recomputed validation metrics without installing software, training, evaluating held-out forecasts, or changing the repository.

## Verified repository, data and model

- **Checkout.** `repo/` is clean on `pouyan-nyc-baseline` at `f4ba1a5`. The five requested `src/` modules, both Colab notebooks, `progress_report.ipynb`, its pipeline figure and all four `results/baseline/` artifacts are present. This supersedes the missing-source and missing-core-data findings in the earlier audits. `outputs/audits/nyc_initial_audit.md` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md)) · `outputs/audits/nyc_event_data_audit.md` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md)) · `outputs/audits/nyc_experiment_plan.md` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md))
- **Demand.** All six core files in `data/processed/citibike/` opened. The decoded matrix contains 17,544 consecutive, unique, timezone-naive NYC local-hour labels from `2023-01-01 00:00` to `2024-12-31 23:00`, and 1,856 ordered `int32` cell columns (`0…1855`). It contains 79,050,896 nonnegative integer departures and zero nulls. The two cleaning CSVs total 79,051,050 kept trips. The 154-trip difference is consistent with the earlier out-of-window explanation. Trip-level attribution requires the monthly files, which are absent from this checkout. [Demand aggregation](../../repo/src/demand.py) · `repo/progress_report.ipynb` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md))
- **Grid and stations.** The JSON reconstructs the approximate 500 m, 58 × 32 lat/lon grid. All 2,347 unique station IDs and shared attributes match between the station and station-grid tables. Recomputing `Grid.locate` matches every stored row, column and `cell_id = row * 32 + col`, starting at the south edge. The 796 occupied cells match the 796 train-active cells in these files. All other cells have zero departures. The transferred station medians and grid bounds use observations from both years, which introduces geographic look-ahead for prospective evaluation. [Grid and station source](../../repo/src/citibike.py) · `repo/01_citibike_preprocessing.ipynb` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md))

| Baseline detail | Recovered behavior |
|---|---|
| Inputs and horizon | For target hour `t`, sequence steps are `s=t−6,…,t−1`. Channels are the grids at `s`, `s−24` and `s−168`. Target-relative lags are 1–6, 25–30 and 169–174 hours on the local index. The forecast origin is the start of hour `t`, after observations through `t−1` are available. |
| Architecture | Three shared spatial Conv2d layers per step, `3→32→32→32`, each 3 × 3, stride 1 and followed by ReLU. Padding is `1,1,2` and dilation `1,1,2`. The CNN sees a 9 × 9 cell footprint. A shared one-layer, unidirectional LSTM (`32→64`) runs over the six encodings independently for each cell. Its last output feeds a `64→1` 1 × 1 convolution, ReLU and the cell mask. Output shape is `B × 1 × 58 × 32`. |
| Parameters | **44,545 trainable** = 19,392 CNN + 25,088 LSTM + 65 head. The binary `[1,1,58,32]` mask is a checkpoint buffer. |
| Scaling and loss | Divide inputs and targets by **310**, verified as the maximum over all hours before July 2024. Multiply continuous, nonnegative forecasts by 310 to return to departures. The mask is any departure in the valid training target rows. Inactive forecasts are zero. Loss is normalized squared error summed across active cells and divided by `batch_size × active_cells`, with validation aggregated by sample count. |
| Fitting | Adam at `0.001`, training batch 32 with shuffle, validation batch 64 without shuffle, two loader workers, `torch.manual_seed(0)`, 25-epoch cap and patience 5 on strict validation-loss improvement. Restore the lowest-validation-loss weights. The notebook uses all valid training targets with no event filter. |

[Model source](../../repo/src/model.py) · [Split and metrics source](../../repo/src/demand.py) · `repo/colab_train_baseline.ipynb` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md))

The verified local target intervals are `[2023-01-01, 2024-07-01)` for train, `[2024-07-01, 2024-10-01)` for validation and `[2024-10-01, 2025-01-01)` for test. There are **12,897 / 2,208 / 2,189** eligible targets. The first target is `2023-01-08 06:00`. The source skips the first 174 rows and excludes any sample whose target or any input lands on `2023-03-12 02:00`, `2023-11-05 01:00`, `2024-03-10 02:00` or `2024-11-03 01:00`. Both spring labels have zero counts and the fall labels contain merged repeated-hour departures. The source keeps the original index, permits prior-split history and checks referenced clock labels. Near DST, local index steps can differ from elapsed hours even when sampled labels pass. Preserve this rule for replay. Any UTC-aware revision needs offset-aware trip timestamps and a separate experiment. [Target selection](../../repo/src/demand.py)

## Verified artifacts and remaining runtime check

- **Weights and history.** ZIP integrity, tensor metadata and raw mask storage were checked without executing the pickle. All keys and shapes match the recovered `CNNLSTM`, including 3 input channels, width 32, hidden size 64 and the exact 796-cell data-derived mask. The file is a CUDA-tagged float32 state dict containing model parameters and the mask. History reaches the 25-epoch cap and records the minimum validation loss at **epoch 24** (`0.0002554429967` scaled MSE). The saved predictions imply `0.0002554430018` under the same mask and scale. The config and history fit the original training notebook. The tuning notebook tries six configurations across history length, paired widths and learning rate, with a 20-epoch cap and patience 4. It selects on validation MAE and overwrites `results/baseline/` with its winner. No tuning results CSV is present. The supplied artifacts provide an inference checkpoint. Exact training resumption would need optimizer state, and the original Colab package versions and GPU model are unrecorded. `repo/results/baseline/config.json` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md)) · `repo/results/baseline/history.csv` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md)) · `repo/colab_tune_baseline.ipynb` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md))
- **Predictions and metrics.** `val_predictions.npz` has finite, nonnegative float32 `predictions` of shape `(2208,1856)` and int64 `positions` exactly matching validation indices `13128…15335`. Inactive predictions are zero. It stores predictions in departures and positions only. Actuals are looked up from the demand table, scores are displayed by the progress notebook, and residuals have no supplied artifact. `repo/results/baseline/val_predictions.npz` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md)) · `repo/progress_report.ipynb` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md))

| Validation forecast | MAE | RMSE |
|---|---:|---:|
| Zero | 8.112 | 18.284 |
| Last hour | 3.515 | 7.455 |
| Same hour last week | 3.247 | 6.971 |
| Training hour-of-week average | 3.661 | 8.326 |
| Saved CNN–LSTM | **2.581** | **4.955** |

Scores above were recomputed from saved predictions and the decoded Parquet, in departures per active cell-hour. WSL lacks the dependencies for `torch.load`, a strict runtime load and a fresh forward pass. These are the remaining checks for checkpoint replay.

## Event integration checks

The authoritative CSV and Parquet agree row for row after parsing, with **527 unique IDs, 25 fields, 521 sports/venue rows and six area events**. IDs, categories, titles, locations, coordinates, all three timestamps, descriptions and provenance fields are populated. Missing fields are limited to optional sports metadata (`stage`, `home_team`, `away_team`: six each, `round` and `game_number`: 482 each, `national_tv`: 353) and `attendance` (all 527). Timestamps are timezone-naive New York local time. Every row satisfies `known_by < start_time < expected_end_time`. Starts are inside the demand period. The last expected end meets the exclusive study boundary at `2025-01-01 00:00`.

All coordinate pairs are finite and map to seven cells inside the grid. Two area representatives land in cells without mapped stations, one on each waterfront. Area points represent neighborhoods, so use a fixed physical support rule and clip derived windows to available hours. The event dataset is sparse by design, mainly scheduled sports with typical game durations, plus six area events. `03_nyc_events.ipynb` filters for usable end times and derives venue coverage using both years. Many `known_by` values are proxies (473 use a season rule and 45 use a one-day rule), and expected end times are estimates. Use `known_by <= forecast_origin` and an allowlist of schedule-known fields for Stage 2. Treat retrospective text, actual end, attendance, scores, and future comparison weeks as unavailable unless field-level availability is established. Track uncovered or unknown exposure in interpretation. `progress_report.ipynb` uses the older `sports_events.parquet` and fixed 3 × 3 blocks for descriptive comparisons. New event features should join the current table by aligned time and physical support. `repo/data/events/nyc_events_model.csv` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md)) · `repo/03_nyc_events.ipynb` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md)) · `repo/src/events.py` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md))

## WSL environment and exact replay command

**Verified.** Ubuntu 24.04.5 x86-64 under WSL2 has `/usr/bin/python3` 3.12.3. No Conda, Mamba or uv was found on PATH or in the usual local installation directories. This interpreter has `venv` without `ensurepip`, and lacks pip, NumPy, pandas, PyArrow, PyTorch, Jupyter and matplotlib. The audit decoded these Parquet files and inspected the archives using the standard library. `nvidia-smi` sees the A5000 with 24,564 MiB VRAM and driver 596.71. The WSL CUDA driver API initializes and enumerates one device, reporting CUDA 13.2 driver support. PyTorch CUDA runtime behavior remains unverified.

**Proposed setup for the next phase.** Use a Linux-side Python 3.12 venv. Ubuntu's `python3.12-venv` supplies the missing pip bootstrap and requires normal `sudo` access. Use the CPython 3.12 CUDA 12.8 wheel, which supplies the runtime dependencies through pip and uses the existing Windows driver. These pins are a proposed replay environment. Record the full resolved package list and CUDA/cuDNN versions at the first successful run. `https://download.pytorch.org/whl/cu128/torch/` (external reference address) · `https://docs.nvidia.com/cuda/wsl-user-guide/index.html` (external reference address)

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends python3.12-venv
/usr/bin/python3.12 -m venv "$HOME/.venvs/mie1517-nyc"
nyc_python="$HOME/.venvs/mie1517-nyc/bin/python"
"$nyc_python" -m pip install 'numpy==2.2.6' 'pandas==2.3.3' 'pyarrow==26.0.1'
"$nyc_python" -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
"$nyc_python" -m pip check
"$nyc_python" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda").item())'
# Add the report and event-helper dependencies when starting the notebook.
"$nyc_python" -m pip install jupyterlab ipykernel nbconvert matplotlib requests
```

Run this exact validation-only command after setup. It scores the saved arrays and then loads the checkpoint strictly with a CPU map location, checks the saved mask, and uses the existing `predict` helper in evaluation mode with gradients disabled. It compares the replay at the report's three-decimal precision and prints elementwise drift for backend diagnosis. It reads from `repo/` and prints to stdout.

```bash
cd /mnt/d/2026-12-01_MIE1517_NYC/repo
"$HOME/.venvs/mie1517-nyc/bin/python" -B - <<'PY'
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.citibike import Grid
from src.demand import TEST_START, VAL_START, active_cells, reference_forecasts, results_table, split_positions, target_positions
from src.model import CNNLSTM, DemandSequences, predict

core = Path('data/processed/citibike')
run = Path('results/baseline')
config = json.loads((run / 'config.json').read_text())
shape = Grid(**json.loads((core / 'grid_500m.json').read_text())).shape
assert shape == (58, 32)
demand = pd.read_parquet(core / 'hourly_demand_2023_2024.parquet')
demand = demand.loc[demand.index < TEST_START]
values = demand.to_numpy(dtype=np.float32)
assert np.array_equal(demand.columns.astype(int), np.arange(np.prod(shape)))
seq_len, scale = config['seq_len'], config['scale']
assert float(values[demand.index < VAL_START].max()) == scale
split = split_positions(demand.index, target_positions(demand.index, seq_len=seq_len))
train, val = split['train'], split['val']
active = active_cells(demand, train)
actual = values[val]
with np.load(run / 'val_predictions.npz', allow_pickle=False) as saved:
    np.testing.assert_array_equal(saved['positions'], val)
    stored = saved['predictions']
assert stored.shape == actual.shape and active.sum() == 796
scores = results_table({**reference_forecasts(demand, val, train), 'CNN-LSTM saved': stored}, actual, active)
print(scores)
assert tuple(scores.loc['CNN-LSTM saved']) == (2.581, 4.955)

model = CNNLSTM(active_mask=active.reshape(shape))
assert sum(p.numel() for p in model.parameters()) == config['parameters']
state = torch.load(run / 'cnn_lstm.pt', map_location='cpu', weights_only=True)
assert torch.equal(state['mask'], model.mask)
model.load_state_dict(state, strict=True)
device = torch.device('cuda:0')
assert torch.cuda.is_available()
loader = DataLoader(DemandSequences(values.reshape(-1, *shape), val, scale, seq_len),
                    batch_size=64, shuffle=False, num_workers=2)
replayed = predict(model.to(device), loader, device, scale)
assert replayed.shape == stored.shape and np.isfinite(replayed).all()
replay_score = results_table({'CNN-LSTM replay': replayed}, actual, active)
print(replay_score)
delta = np.abs(replayed[:, active] - stored[:, active])
print('Absolute replay difference (departures). Mean:', delta.mean(), 'p99:', np.quantile(delta, .99), 'max:', delta.max())
assert tuple(replay_score.iloc[0]) == tuple(scores.loc['CNN-LSTM saved'])
PY
```

## Proposed experiment order

1. **Replay the 500 m anchor.** Confirm the strict load, validation alignment and both metrics on CUDA. Save the source commit, data/checkpoint hashes, environment and metric outputs in a new versioned directory under `outputs/`. Reuse the recovered checkpoint as the first anchor. Schedule an original-settings refit later only if the team needs a repeatability estimate or a matched new-training comparison.
2. **Compare nested resolutions.** Start with 500 m and 1,000 m. Sum exact 2 × 2 blocks to make the 29 × 16 coarse grid. Add 250 m (116 × 64) only after the 24 cleaned months or station-hour departures arrive. Fix the origin, effective outer edges, angular scaling, station assignment and time support. Verify equal hourly citywide counts. Match architecture, temporal inputs, optimizer, seed and fit budget across grids. The 9-cell CNN footprint covers different physical distances at each scale, so report effective context and compute. Rank by MAE and report RMSE on a shared 1,000 m lattice and a fixed training-defined support after aggregating predictions and targets. Also publish native-cell MAE/RMSE, weekly-baseline skill, active counts and citywide error/bias. These expose spatial detail lost through aggregation.
3. **Constrain tuning.** On the chosen grid, keep the reference configuration and try at most three one-factor alternatives such as learning rate `3e-4`, CNN width `16` and LSTM hidden size `32`. Use the same target manifest, training-derived scale/mask and validation metrics. If history length is studied, intersect eligible target timestamps across candidates first. Record runtime, peak memory and seed, and repeat the selected configuration with extra seeds if budget allows.
4. **Prepare Stage 2.** Keep Stage 1 training on all valid hours. Build a derived table with event flags and near-start/near-end features, for example `[scheduled_start−1h, expected_end+2h)` over a fixed 1 km neighborhood after the origin-time availability filter. Document how the radius is rasterized and reused across resolutions. Union overlapping support and retain contributing IDs. Compare frozen Stage 1, a simple structured event correction and any text model on identical windows and eligible hours. Report all-hour and event-subset scores with denominators and interpret differences as predictive associations.
5. **Freeze and export.** Version the checkpoint, training-only scaler, support, grid/target manifests, run config and evaluation settings. Store validation forecasts from the June 2024 cutoff fit and generate Stage 2 training residuals from forward blocks (fit through Dec 2023 → Jan–Mar 2024, fit through Mar 2024 → Apr–Jun 2024). Index by run, checkpoint, split, forecast origin, target hour and cell ID. Include fit cutoff, actual, prediction, `residual = actual − prediction`, validity, active mask, event support and prediction kind. Fit each scaler and mask on its own training data. Version the residual sign and nonnegative postprocessing with the combined model. Set corrections to zero outside event support if ordinary-hour forecasts are to be preserved.
6. **Open the held-out block after freeze.** Confirm Oct–Dec 2024 forecasting outcomes were unused in selection or demonstration. The saved progress notebook already includes full-period descriptive demand plots. Freeze both stages and score once against the same controls, support, windows and split-specific denominators. If earlier forecast testing consumed the block, agree on an unused block before claiming a never-tested demonstration. Preselect one complete week (e.g. Oct 7–13) and a cell by training activity. Reveal actuals after showing predictions and pair examples with whole-block metrics. `outputs/audits/nyc_experiment_plan.md` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md))

## Notebook and six-minute video

Start `outputs/nyc_report/nyc_final.ipynb` alongside the replay and update it when each experiment is logged. Proposed walkthrough order is problem and motivation with one illustration, Citi Bike data and shared links, preprocessing and grid map, descriptive plots, illustrated CNN–LSTM, chronological protocol and DST, baseline replay with references and learning curve, resolution study, hyperparameter study, event data and Stage 2, held-out execution, then scientific discussion, limitations and cited related work. Use reusable Python modules for compute and load versioned metrics, predictions and figures by run ID. Keep the default notebook path executable with the saved checkpoint and a small held-out demo sample. Use the same result files for notebook and video figures, with consistent units, cell masks, labels, map scales and residual signs.

The final-report handout calls for an organized Jupyter walkthrough, quantitative and qualitative results, a new-data example, cited related work and scientific discussion. Submit `.html` or `.zip` with everything needed to run the code, a GitHub or Colab link and a separate shared full-data link. The proposed package includes the executed notebook, HTML export, source, environment lock, model and grid/scaler manifests and small demo sample with sufficient history. Test it from a clean kernel. Submit as a group on Quercus. The handout allows up to 24 hours late with a 20% deduction. The rubric gives equal weight to results, discussion, organization and reproducibility. `inputs/course/final_report_handout.pdf` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md))

The video handout caps the prerecording at six minutes, requires equal speaking shares, and allocates at least one minute to a demonstration on never-tested data, under 30 seconds each to problem and pipeline, under one minute to results and at least two minutes to discussion. Plan a **5:56 cut, 89 seconds per member**, and reserve 2–4 minutes separately for questions. Aim for under 300 MB and submit via Quercus by the schedule. The handout specifies no late video and a 10% overtime penalty. `inputs/course/presentation_handout.pdf` (project-only, [retrieval instructions](../../../../RELEASE_DEPENDENCIES.md))

| Speaker | Time | Material |
|---|---|---|
| 1 | 0:00–1:29 | Problem and data (25 s), pipeline/architecture/split diagram (25 s), begin frozen model demo (39 s). |
| 2 | 1:29–2:58 | Finish demo with actuals, residual map and trace (35 s), then quantitative and qualitative results (54 s). |
| 3 | 2:58–4:27 | Discuss resolution, support, runtime and what matching targets revealed. |
| 4 | 4:27–5:56 | Discuss event-feature availability, error patterns, residual corrections and lessons. |

## Decisions for the team

- Confirm access to the 24 cleaned months or station-hour counts, and whether to reuse the legacy footprint with a disclosed limitation or rebuild a training-only/ex-ante map for the prospective study. The 500 m versus 1,000 m legacy comparison is feasible with current data.
- Agree on primary common-grid validation MAE, the minimum gain that justifies coarser detail, the tuning budget and the Stage 2 event footprint and feature availability policy. The recommended defaults are short tuning, fixed physical support, all-valid-hour Stage 1 and forward residuals.
- Confirm prior test exposure, select the demo by a predeclared rule, and assign notebook, experiment and four speaking owners. Obtain Quercus dates from the team schedule.

## Single most useful next implementation task

Implement the validation-only replay above as `tools/nyc_validate_baseline.py` in the workspace outside `repo/`. Make its default operation verify the saved scores, strict checkpoint load and GPU replay on validation only. Have it write a fresh JSON report with scores, replay differences, environment and input hashes. After the environment setup and script implementation, run:

```bash
cd /mnt/d/2026-12-01_MIE1517_NYC
"$HOME/.venvs/mie1517-nyc/bin/python" -B tools/nyc_validate_baseline.py \
  --repo ./repo --device cuda:0 --output ./outputs/audits/nyc_baseline_replay_001.json
```
