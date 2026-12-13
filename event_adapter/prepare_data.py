"""Build data/ (everything before October 2024) from the two baseline releases, the event catalogs and the LLM panel.

    python prepare_data.py --release1 MULTICITY_BASELINES_RELEASE --release2 MULTICITY_BASELINES_REPAIRED_RELEASE_002 \
        --events ../baseline_handoff/events --panel features_V3_panel.csv

With --final-test it builds data_test/ instead: the same files through December 2024, for the one-time test. The
releases' weather ends in September 2024, so --weather gives each city's file from the same query run to the end of
2024; its rows before October 2024 must be byte-identical to the release file.

    python prepare_data.py ... --final-test --weather nyc_asos.csv mdw_asos.csv cytz_asos.csv

Release 1 holds the NYC baselines (ReLU output) and the weather of all three cities; release 2 holds the Chicago and
Toronto baselines retrained with a Softplus output. Layout written:

    data/<city>/events.csv, llm_panel_features.csv, weather.csv
    data/<city>/<500m|1km|2km>/demand.npz, baseline.pt, flag.pt, fixture_baseline.npz, fixture_flag.npz
"""
import argparse
import csv
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

TEST_START = pd.Timestamp("2024-10-01")
END_OF_DATA = pd.Timestamp("2025-01-01")
CITIES, CELLS = ("nyc", "chicago", "toronto"), (500, 1000, 2000)
LABEL = {500: "500m", 1000: "1km", 2000: "2km"}
WEATHER = {"nyc": "central_park_asos.csv", "chicago": "chicago_asos.csv", "toronto": "toronto_asos.csv"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release1", type=Path, required=True)
    ap.add_argument("--release2", type=Path, required=True)
    ap.add_argument("--events", type=Path, required=True, help="folder with <city>_events_model.csv")
    ap.add_argument("--panel", type=Path, required=True, help="LLM panel features (median of 3 LLMs) per event")
    ap.add_argument("--out", type=Path, help="default: data/, or data_test/ with --final-test")
    ap.add_argument("--final-test", action="store_true", help="keep October-December 2024 (builds data_test/)")
    ap.add_argument("--weather", type=Path, nargs=3, metavar=("NYC", "CHICAGO", "TORONTO"),
                    help="with --final-test: each city's weather through 2024")
    args = ap.parse_args()
    assert args.final_test == (args.weather is not None), "--final-test and --weather go together"
    end = END_OF_DATA if args.final_test else TEST_START
    args.out = args.out or Path(__file__).resolve().parent / ("data_test" if args.final_test else "data")
    inventory = {r["run"]: r for r in csv.DictReader(open(args.release2 / "MODEL_INVENTORY.csv"))}
    panel = pd.read_csv(args.panel)
    manifest = []

    for city in CITIES:
        cdir = args.out / city
        cdir.mkdir(parents=True, exist_ok=True)
        ev = pd.read_csv(args.events / f"{city}_events_model.csv")
        ev = ev[pd.to_datetime(ev["start_time"]) < end]
        ev.to_csv(cdir / "events.csv", index=False)
        llm = panel[panel["event_id"].isin(ev["event_id"])]
        assert set(llm["event_id"]) == set(ev["event_id"]) and not llm["event_id"].duplicated().any()
        llm.to_csv(cdir / "llm_panel_features.csv", index=False)
        weather = args.release1 / "weather" / WEATHER[city]
        if args.final_test:
            release = weather.read_bytes()
            weather = args.weather[CITIES.index(city)]
            assert weather.read_bytes().startswith(release), f"{weather} does not extend the release file"
        last = pd.to_datetime(pd.read_csv(weather, usecols=["valid"])["valid"]).max()
        if args.final_test:
            assert last >= END_OF_DATA - pd.Timedelta(hours=2), f"{weather} stops at {last}"
        else:
            assert last < TEST_START, f"{weather} reaches the test quarter"
        shutil.copyfile(weather, cdir / "weather.csv")
        manifest += [(f"{city}/events.csv", len(ev)), (f"{city}/llm_panel_features.csv", len(llm)),
                     (f"{city}/weather.csv", f"to {last}, sha256 {sha(weather)[:16]}")]

        for cell in CELLS:
            gdir = cdir / LABEL[cell]
            gdir.mkdir(exist_ok=True)
            release = args.release1 if city == "nyc" else args.release2
            with np.load(release / "demand" / city / f"demand_{LABEL[cell]}_2023_2024.npz", allow_pickle=False) as f:
                hours, grids = pd.DatetimeIndex(f["hours"]), f["grids"]
            keep = hours < end
            np.savez_compressed(gdir / "demand.npz", hours=hours[keep].to_numpy(), grids=grids[keep])
            for mode in ("masked", "flag"):
                run = f"{city}_{cell}_{mode}"
                name = "baseline" if mode == "masked" else "flag"
                if city == "nyc":
                    folder = args.release1 / run
                    ckpt = folder / ("model1_calendar_weather_best.pt" if run == "nyc_1000_masked" else "checkpoint.pt")
                    fixture = folder / "inference_example.npz"
                else:
                    ckpt, fixture = args.release2 / inventory[run]["checkpoint"], args.release2 / inventory[run]["fixture"]
                    assert sha(ckpt) == inventory[run]["checkpoint_sha256"]
                with np.load(fixture) as f:
                    assert pd.Timestamp(f["target_hour"][0]) < TEST_START
                shutil.copyfile(ckpt, gdir / f"{name}.pt")
                shutil.copyfile(fixture, gdir / f"fixture_{name}.npz")
                manifest.append((f"{city}/{LABEL[cell]}/{name}.pt", f"{run}, sha256 {sha(ckpt)[:16]}"))
            manifest.append((f"{city}/{LABEL[cell]}/demand.npz", f"{int(keep.sum())} hours, grid {grids.shape[1:]}"))

    pd.DataFrame(manifest, columns=["file", "content"]).to_csv(args.out / "MANIFEST.csv", index=False)
    print(pd.DataFrame(manifest, columns=["file", "content"]).to_string(index=False))


if __name__ == "__main__":
    main()
