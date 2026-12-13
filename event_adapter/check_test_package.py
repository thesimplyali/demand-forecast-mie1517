"""Check data_test/ before the one-time final test, without opening the test quarter.

    python check_test_package.py            # compares data_test/ with data/

Confirms that everything before October 2024 is identical to data/ (so the validation runs carry over), and that the
October-December 2024 inputs are complete: hours, events with LLM signals, weather coverage and post-event windows.
No model is run on a test hour and no test-quarter demand value enters any number printed here.
"""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "m1cw"), str(HERE)]

import numpy as np
import pandas as pd

from adapter import data as D
from adapter.cities import CELLS, CITIES, EXPECTED, label
from adapter.model import load_baseline
from train_adapter import END_OF_DATA, SEQ_LEN, paths


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--data-test", type=Path, default=HERE / "data_test")
    args = ap.parse_args()
    rows = []
    for city in CITIES:
        old, new = paths(args.data, city, 1000), paths(args.data_test, city, 1000)
        ev_old, ev_new = pd.read_csv(old["events"]), pd.read_csv(new["events"])
        before = ev_new[pd.to_datetime(ev_new["start_time"]) < D.TEST_START].reset_index(drop=True)
        assert before.equals(ev_old), f"{city}: events before October differ from data/"
        llm_new = pd.read_csv(new["llm"])
        assert llm_new[llm_new["event_id"].isin(ev_old["event_id"])].reset_index(drop=True).equals(pd.read_csv(old["llm"]))
        assert set(llm_new["event_id"]) == set(ev_new["event_id"]), f"{city}: events without LLM signals"
        assert new["weather"].read_bytes().startswith(old["weather"].read_bytes()), f"{city}: weather before October differs"

        for cell in CELLS:
            po, pn = paths(args.data, city, cell), paths(args.data_test, city, cell)
            for key in ("baseline", "flag", "fixture_baseline", "fixture_flag"):
                assert sha(po[key]) == sha(pn[key]), f"{city} {cell}: {key} differs from data/"
            _, meta, _, _ = load_baseline(pn["baseline"])
            grid = D.Grid(meta["grid"])
            hours_old, grids_old = D.load_demand(po["demand"], grid.shape)
            hours, grids = D.load_demand(pn["demand"], grid.shape, allow_test=True)
            assert hours.max() == END_OF_DATA - pd.Timedelta(hours=1), f"{city} {cell}: demand stops at {hours.max()}"
            n = len(hours_old)
            assert hours[:n].equals(hours_old) and np.array_equal(grids[:n], grids_old), \
                f"{city} {cell}: demand before October differs from data/"
            split = D.splits(hours)
            # 2208 hours minus 19 whose target or inputs touch the 3 November 2024 clock change (the team's rule)
            assert len(split["test"]) == 2189, len(split["test"])
            ev = D.load_events(city, grid, pn["events"], pn["llm"], until=END_OF_DATA)
            mask = D.exposure_mask(hours, ev, grid)
            active = np.zeros(grid.n, bool)
            active[meta["active_cell_ids"]] = True
            assert mask[split["train"]][:, active].sum() == EXPECTED[(city, cell)]["masked_entries"]
            crop = D.Crop(grid, np.concatenate(ev["cells"].to_list()))
            pos, _, window, owner = D.post_event_inputs(city, hours, ev, split["test"], crop)
            w = window & crop(active.reshape(grid.shape))
            _, raw = D.external_inputs(city, hours, pn["weather"], meta["weather_scaler"])
            steps = np.unique(pos[:, None] + np.arange(-SEQ_LEN, 0))
            all_steps = np.unique(split["test"][:, None] + np.arange(-SEQ_LEN, 0))
            fallback = float(np.isnan(raw[steps]).mean())
            assert fallback < 0.05, f"{city} {cell}: {fallback:.1%} of test weather inputs fall back to the median"
            rows.append({"city": city, "grid": label(cell), "test events (venue)": int((ev["start_time"] >= D.TEST_START).sum()),
                         "test events with a window": int(len(np.unique(owner[w]))),
                         "test post-event cell-hours": int(w.sum()),
                         "weather fallback, window hours": f"{fallback:.1%}",
                         "weather fallback, all test hours": f"{float(np.isnan(raw[all_steps]).mean()):.1%}"})
            print(f"{city} {label(cell)}: ok", flush=True)
    print("\nEverything before October 2024 is identical to data/. Test quarter inputs:\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
