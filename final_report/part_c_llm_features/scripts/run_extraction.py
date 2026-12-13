"""Part C full run: LLM features for all ~2,000 events.

This is the script that made results/full/ (run on an RTX A5000, about 3 h 47 min).

Usage (from any folder):
    python scripts/run_extraction.py              # normal run
    python scripts/run_extraction.py --batch 4    # smaller batches if memory is short
    python scripts/run_extraction.py --four-bit   # load every model in 4 bits

Paths are relative to the repository: events from data/events/, the eventfeat
package from the repository root. Results go to results/rerun/ (so the saved
results in results/full/ are never overwritten) and results/rerun.zip. Every
answer is saved as soon as it is made, so if the run stops, start the same
command again and finished work is skipped.
"""
import argparse
import gc
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "events"

CSV_FILES = ["chicago_events_model.csv", "nyc_events_model.csv", "toronto_events.csv"]
RUN_DIR = ROOT / "results" / "rerun"
EXPECTED_PROMPT_VERSION = "7d42af2b17"   # the version used in the pilot

# Order matters: if the run is cut short, the most useful models are done first.
MODELS = [
    "Qwen/Qwen3.5-9B",                 # main feature table
    "google/gemma-4-E4B-it",           # panel; agrees best with Qwen in the pilot
    "microsoft/Phi-4-mini-instruct",   # panel; adds least, so last
]
BIG_MODELS = {"Qwen/Qwen3.5-9B", "google/gemma-4-E4B-it"}   # need 4 bits on a 16 GB card


class Tee:
    """Print to the screen and to a log file at the same time."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=None, help="prompts per GPU batch")
    ap.add_argument("--four-bit", action="store_true", help="load all models in 4 bits")
    args = ap.parse_args()

    for stream in (sys.__stdout__, sys.__stderr__):
        try:   # a Windows console cannot print every character; never crash on that
            stream.reconfigure(errors="backslashreplace")
        except Exception:
            pass
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    log = open(RUN_DIR / "run_log.txt", "a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    sys.stderr = Tee(sys.__stderr__, log)
    print(f"\n===== run started {time.strftime('%Y-%m-%d %H:%M:%S')} =====")

    # ---- inputs -----------------------------------------------------------
    missing = [f for f in CSV_FILES if not (DATA / f).exists()]
    if missing or not (ROOT / "eventfeat").is_dir():
        sys.exit(f"Missing: {missing or ''} in data/events/ "
                 f"{'' if (ROOT / 'eventfeat').is_dir() else 'and the eventfeat/ folder'}")

    import pandas as pd
    import torch
    from eventfeat import aggregate, prompts, reliability, runner, sanity
    from eventfeat.backends import HFBackend

    events = pd.concat([pd.read_csv(DATA / f) for f in CSV_FILES], ignore_index=True)
    assert events.event_id.notna().all() and events.event_id.is_unique, "bad event_id"
    pv = prompts.prompt_version()
    print(f"events: {len(events)} | prompt version: {pv}")
    if pv != EXPECTED_PROMPT_VERSION:
        sys.exit("The eventfeat code differs from the pilot's. Do not edit it; "
                 "use the files exactly as sent.")

    # ---- GPU settings -----------------------------------------------------
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible to PyTorch. Install the CUDA build of torch "
                 "(see HOW_TO_RUN.txt).")
    props = torch.cuda.get_device_properties(0)
    gpu_gb = props.total_memory / 1e9
    dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    default_batch = args.batch or (8 if gpu_gb >= 22 else 4)
    print(f"GPU: {props.name}, {gpu_gb:.0f} GB | dtype {dtype} | batch {default_batch}")
    import transformers
    print(f"torch {torch.__version__} | transformers {transformers.__version__}")

    cache = runner.Cache(str(RUN_DIR / "cache.jsonl"))
    print("answers already saved:", len(cache))

    def load(model_id, batch, four_bit):
        m = HFBackend(model_id, dtype=dtype, batch_size=batch, load_in_4bit=four_bit)
        # device_map="auto" silently moves layers to the CPU when the GPU is full,
        # which makes the run many times slower. Catch that and switch to 4 bits.
        dev_map = getattr(m.model, "hf_device_map", None) or {}
        offloaded = [k for k, v in dev_map.items() if str(v) in ("cpu", "disk")]
        if offloaded and not four_bit:
            print(f"{model_id} does not fit on the GPU; reloading in 4 bits")
            m.close()
            del m
            gc.collect()
            torch.cuda.empty_cache()
            return load(model_id, batch, True)
        if offloaded:
            print(f"WARNING: {model_id} is partly on the CPU even in 4 bits; it will be slow")
        print(f"loaded {model_id}: {m.info()}")
        return m

    def write_tables():
        """Feature tables from whatever is finished so far."""
        recs = aggregate.records_frame(cache, pv)
        long = aggregate.long_values(recs[recs.event_id.isin(set(events.event_id))])
        done = []
        for model_id in MODELS:
            t = aggregate.single(long, model_id)
            if len(t):
                t.to_csv(RUN_DIR / f"features_V1_{model_id.split('/')[-1]}.csv")
                done.append(model_id)
                print(f"{model_id}: {len(t)} of {len(events)} events")
        if len(done) >= 2:
            aggregate.over_models(long, done).to_csv(RUN_DIR / "features_V3_panel.csv")
        main_table = aggregate.single(long, MODELS[0])
        if len(main_table):
            look = (events.set_index("event_id")[["city", "category", "venue", "title"]]
                    .join(main_table, how="inner"))
            look.insert(4, "attendance_people", aggregate.attendance_people(look))
            look.to_csv(RUN_DIR / "features_readable.csv")
        return done

    def run_model(model_id):
        t0 = time.time()
        batch = default_batch
        four_bit = args.four_bit or (gpu_gb < 22 and model_id in BIG_MODELS)
        while True:
            m = load(model_id, batch, four_bit)
            try:
                print(runner.run_answers(m, events, cache, tag="greedy"))
                break
            except torch.cuda.OutOfMemoryError:
                # Saved answers stay saved; retry the rest with less memory.
                print(f"out of GPU memory at batch {batch}")
                if batch > 1:
                    batch //= 2
                elif not four_bit:
                    four_bit = True
                else:
                    raise
                print(f"retrying {model_id} with batch {batch}, 4-bit {four_bit}")
            finally:
                m.close()
                del m
                gc.collect()
                torch.cuda.empty_cache()
        print(f"{model_id} finished in {(time.time() - t0) / 3600:.2f} h")
        write_tables()

    # ---- the run ----------------------------------------------------------
    for model_id in MODELS:
        print(f"\n===== {model_id} =====")
        run_model(model_id)

    # ---- checks and one zip -----------------------------------------------
    print("\n===== checks =====")
    done = write_tables()
    recs = aggregate.records_frame(cache, pv)
    recs = recs[recs.event_id.isin(set(events.event_id))]
    print(reliability.validity_summary(recs).to_string())
    long = aggregate.long_values(recs)
    if len(done) >= 2:
        g = long[(long.tag == "greedy") & (long.stage == "answer") & long.model.isin(done)]
        agree = reliability.reliability_table(g, by="model")
        agree.to_csv(RUN_DIR / "agreement_models.csv", index=False)
        print(agree.round(3).to_string(index=False))
    names = ["V1_" + done[0].split("/")[-1]] + (["V3_panel"] if len(done) >= 2 else [])
    for name in names:
        t = pd.read_csv(RUN_DIR / f"features_{name}.csv", index_col="event_id")
        c = sanity.run_checks(events, t)
        c.to_csv(RUN_DIR / f"sanity_{name}.csv", index=False)
        print(f"\n{name}: {(c.result == 'pass').sum()} pass, {(c.result == 'FAIL').sum()} fail")
        print(c[c.result == "FAIL"][["check", "value", "expected"]].to_string(index=False))

    sys.stdout.flush()
    out = shutil.make_archive(str(ROOT / "results" / "rerun"), "zip", RUN_DIR)
    print(f"\nDONE. Send this file: {out}")


if __name__ == "__main__":
    main()
