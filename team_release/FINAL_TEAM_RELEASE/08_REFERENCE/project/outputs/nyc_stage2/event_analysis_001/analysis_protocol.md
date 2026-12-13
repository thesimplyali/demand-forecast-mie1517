# NYC event-localized baseline errors

This analysis uses the team’s 569-row event CSV, the frozen 500 m validation replay and the saved 1,000 m validation comparisons. It uses New York local clock labels from July 1 through September 30, 2024. The held-out comparison and any correction model remain future work.

## Quality and placement

The `outputs/nyc_stage2/event_analysis_001/data_quality.json` (project-only, [retrieval instructions](../../../../../RELEASE_DEPENDENCIES.md)) records missing fields, date ranges, coordinate and venue checks, timing contradictions and event IDs for flagged rows. All 569 anchors are inside the legacy rectangle at both resolutions. Venue coordinates are consistent within each point venue. The file has 14 route and six area records whose points provide approximate anchors. Neither coverage near those points nor the points themselves establish where activity occurred along a route or across an area. Source links and timestamps were screened structurally. Their historical claims were not independently verified. In particular, all 67 validation starts have heuristic `known_by` bases, and sports ends use typical durations. The last New Year's Eve record ends exactly at the study data boundary. Sports-only fields are sparse and attendance is empty throughout.

The maps use the stored 500 m origin and degree increments and the documented twofold 1,000 m lattice. Row zero is at the southwest edge and cell IDs are row-major. The recorded containing cell uses half-open bounds. Local support uses training-active cells with centers no farther than the buffer radius by haversine distance, plus the active containing cell if needed. A fixed distance gives a consistent physical rule, with a coarser approximation to its boundary at 1,000 m.

## Event and control windows

The primary window spans two hours before scheduled start through three hours after expected end. An hourly bin is included when its midpoint lies inside the half-open window. Its midpoint assigns it to before start, during the scheduled event or at/after expected end. Entire nominal windows must fit within validation. Only point venues with active cells on both lattices enter the case cohort. Route and area anchors still contribute approximate exclusion buffers in control screening.

Same-place control windows shift each case by one or two local weeks in either direction. This preserves weekday and time of day. A control is excluded if any of its cells and hours overlap a listed event's local window on either lattice or if any of the nominal window falls outside validation. Event windows that overlap another listed event are retained and flagged. Controls may recur across matched sets, and unlisted events or uncertain footprints may still contaminate them. The sensitivity runs use 500 m and 1,500 m radii and shorter `(1 h before, 2 h after)` and longer `(3 h before, 4 h after)` windows. Each scenario repeats the same matching rules and records accepted shifts. Scenario changes can change the matched controls.

## Scoring and uncertainty

Signed error is actual minus forecast. Each event contributes one mean signed error, MAE and MSE per model and phase. Within each event, available matched controls have equal weight and use the same cells and phase-specific hours. Across events, event means have equal weight. Reported RMSE is the square root of the mean of the event-level MSEs. Observation counts include event-linked reuse. The [coverage summary](coverage.json) also reports distinct cell-hours. Direct and summed models use identical coarse actuals, cells, hours and matching. Native 500 m errors are in a different unit of support, and native detail is reported separately. The absolute-error distribution is summarized by percentiles of the event-level MAEs.

Intervals are the 2.5th and 97.5th percentiles from 2,000 event-start-week block bootstrap draws of event minus control MAE, provided five weeks are available. Group rows require at least five matched events. Week blocks address event dependence partially. Control reuse, shared venues, limited event coverage and seasonal confounding remain. Treat the intervals and differences as descriptive. The matched sample is sports only and concentrated at Yankee Stadium. League and venue effects are entangled.

## Reproduce

From the workspace root, use the project Python. The scripts require the original inputs and prior validation artifacts at the paths recorded in `outputs/nyc_stage2/event_analysis_001/metadata.json` (project-only, [retrieval instructions](../../../../../RELEASE_DEPENDENCIES.md)).

```bash
~/.venvs/mie1517-nyc/bin/python -B outputs/nyc_stage2/event_analysis_001/run_analysis.py \
  --output outputs/nyc_stage2/event_analysis_002
~/.venvs/mie1517-nyc/bin/python -B outputs/nyc_stage2/event_analysis_001/make_figures.py \
  --output outputs/nyc_stage2/event_analysis_002
```
