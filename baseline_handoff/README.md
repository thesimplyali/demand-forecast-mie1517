# Baselines for 3 cities x 3 grid sizes

Cities: NYC, Chicago, Toronto. Grids: 500 m, 1 km, 2 km. Every run uses the M1-CW code and recipe; only the
city inputs change.

## Runs

| model | what changes from M1-CW | runs |
|---|---|---|
| **masked** | nothing (event mask in the loss, as M1-CW) | 8 (NYC 1 km is M1-CW itself, don't retrain) |
| **flag** | one more input, `event_flag`: a 0/1 value **per cell** for the target hour, appended after the CNN like the calendar and weather inputs (13 inputs). Trained on all active cell-hours: **no mask** | 9 |
| unmasked (optional) | no mask, no flag | 9 |

- `event_flag` is the mask array itself: 1 where the masked model drops the cell-hour from the loss.
- The unmasked run shows whether a gain comes from the flag or just from training on event hours.

## Grid: `grids.json`

- For each city and size: `origin_lat`, `origin_lng`, `dlat`, `dlng`, `shape`.
- Cell id = `row * W + col`. Rows run south to north and columns west to east. A station is in row
  `floor((lat - origin_lat) / dlat)` and column `floor((lng - origin_lng) / dlng)`.
- Same rule as NYC: the station bounding box, padded by 250 m, with 500 m cells.
- 1 km and 2 km cells are 2x2 and 4x4 blocks of the 500 m grid (same origin), so the grids nest exactly.
- NYC 1 km is M1-CW's grid to the last digit. NYC 500 m is the existing `grid_500m.json`.
- `venue_cells` lists the cells each venue masks, so you can check your mask.

| | 500 m | 1 km | 2 km |
|---|---|---|---|
| NYC | 58 x 32 | 29 x 16 | 15 x 8 |
| Chicago | 94 x 54 | 47 x 27 | 24 x 14 |
| Toronto | 47 x 71 | 24 x 36 | 12 x 18 |

- Every venue has stations within 1 km at every size.
- At 2 km each venue masks exactly 1 cell, the one that contains it.
- Chicago 500 m is the largest grid, about 11 times the cells of NYC 1 km.

## Demand

- Departures per cell per hour, local time. The hours run from 2023-01-01 00:00 to 2024-12-31 23:00: 17,544
  hours, the same hour lattice as NYC.
- Save each grid like `demand_1km_2023_2024.npz`, with keys `hours` (datetime64) and `grids` (T x H x W, float32).
- Station tables (one coordinate per station) are in `stations/`.

**Chicago (Divvy):**
- Count only trips with a `start_station_id`. 11–23% of trips each month are dockless e-bikes, whose coordinates
  are rounded to 0.01°. NYC is all station-based.
- Drop `rideable_type == "electric_scooter"`. Scooters appear only in September 2024: 144k trips, 18% of that
  month, inside validation.

**Toronto:**
- 70 station IDs in the 2023–24 trips have no coordinates in `station_information.json`. That feed is from
  December 2026, and these stations were retired before then.
- They hold 5.8% of trip ends, mostly downtown; one is on Ontario Place Blvd, near BMO Field.
- The Wayback Machine has a 2024-04-13 copy of
  `tor.publicbikesystem.net/ube/gbfs/v1/en/station_information`; take their coordinates from it. If some are still
  missing, drop them and note how many trips that removes.

## Weather

Use the same 4 fields and the same IEM ASOS query as M1-CW, with only the station changed:
- Chicago: `MDW` (Midway).
- Toronto: `CYTZ` (Billy Bishop, downtown).

**Toronto rain:** Canadian reports carry no precipitation amount. IEM returns `p01i = 0.00` every hour, even
during the 16 July 2024 flood. Replace that column with a 0/1 "precipitation reported" value:
- 1 when the report's `wxcodes` contain RA, DZ, SN, SG, PL, GR, GS, IC or UP.
- Use the same as-of rule as the other weather fields.

## Calendar

- Chicago: observed US federal holidays, as in NYC.
- Toronto: Ontario public holidays, from the `holidays` package (`holidays.CA(subdiv="ON")`).

## Recipe (unchanged)

- **Inputs:** 6 recent steps of (t, t-24 h, t-168 h).
- **Scale:** the largest cell-hour count before July 2024, per city and grid.
- **Active cells:** cells with positive departures over the training targets.
- **Training targets:** January 2023 – June 2024, with the same DST exclusions as M1-CW.
- **Early stopping:** on full-active MSE over July–September 2024; at most 50 epochs, patience 5.
- **Optimiser:** seed 0, Adam 1e-3, batch 32.

**Mask:** `event_mask.py` builds it for any grid.
- Only venue events count.
- A cell is masked when it contains the venue or its centre is within 1 km of it.
- The target-hour midpoint must be in [start - 2 h, expected end + 3 h).
- The event must be known at the forecast origin (`known_by` <= origin).
- **Check it first:** on NYC 1 km it gives exactly M1-CW's 11,755 masked training entries.

**Events:** use the files in `events/`. The NYC file is the one M1-CW used (sha256 `730435318222b814...`). The
copy committed on the git branch is older and differs.

**October – December 2024:** no scoring, no predictions, no tuning. The test runs once at the end, for every model
together.

## Deliver, one folder per run (e.g. `chicago_1000_flag/`)

- **Checkpoint:** in M1-CW's format, with the keys `state_dict`, `config`, `features`, `weather_scaler`,
  `target_transform`, `grid`, `active_cell_ids` and `temporal`. Copy `grid` from `grids.json`.
- **Demand:** the `.npz` it was trained on, covering all of 2023–24.
- **Training record:** `training.json` and `history.csv`, with:
  - the best epoch;
  - the number of masked training entries;
  - the validation MAE over active cells.
- **Once per city:** the weather CSV and its acquisition notes.
- **Flag model:** the changed model code, so its forecasts can be rebuilt.
