"""Apply the frozen extractor to brand-new event listings (report section 7).

Runs the main model (Qwen3.5-9B, greedy, prompt version 7d42af2b17) on the
events in data/new_events.csv, or on another CSV with the same columns.
Needs a CUDA GPU. Takes a few minutes, most of it downloading the model.

    python scripts/run_new_events.py                  # bf16 on a 22 GB+ GPU, else 4-bit
    python scripts/run_new_events.py --four-bit       # force 4-bit (e.g. Colab T4)
    python scripts/run_new_events.py --csv my_events.csv

Answers go to results/new_events/cache.jsonl (finished events are skipped on a
re-run) and the feature table to results/new_events/features_V1_Qwen3.5-9B.csv.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL = "Qwen/Qwen3.5-9B"
EXPECTED_PROMPT_VERSION = "7d42af2b17"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "new_events.csv"))
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "new_events"))
    args = ap.parse_args()

    import pandas as pd
    import torch
    from eventfeat import aggregate, prompts, runner
    from eventfeat.backends import HFBackend

    if prompts.prompt_version() != EXPECTED_PROMPT_VERSION:
        sys.exit("eventfeat differs from the version used for the report; do not edit it.")
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible to PyTorch.")

    events = pd.read_csv(args.csv)
    assert events.event_id.is_unique, "event_id must be unique"
    known_by = pd.to_datetime(events.known_by)
    assert (known_by < pd.to_datetime(events.start_time)).all(), "known_by must be before the start"

    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    four_bit = args.four_bit or gpu_gb < 22
    dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    print(f"GPU {torch.cuda.get_device_name(0)}, {gpu_gb:.0f} GB | 4-bit {four_bit} | {dtype}")

    out = Path(args.out)
    cache = runner.Cache(str(out / "cache.jsonl"))
    backend = HFBackend(MODEL, dtype=dtype, batch_size=8, load_in_4bit=four_bit)
    print(runner.run_answers(backend, events, cache, tag="greedy"))
    backend.close()

    recs = aggregate.records_frame(cache, EXPECTED_PROMPT_VERSION)
    recs = recs[recs.event_id.isin(set(events.event_id))]
    table = aggregate.single(aggregate.long_values(recs), MODEL)
    table.to_csv(out / "features_V1_Qwen3.5-9B.csv")
    for r in recs.sort_values(["event_id", "group"]).itertuples():
        print(f"{r.event_id} [{r.group}] {r.reasoning}\n    {r.values}")


if __name__ == "__main__":
    main()
