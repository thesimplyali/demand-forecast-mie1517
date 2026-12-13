"""Zip the report with everything it needs to run: this folder, the stage 2 code with the processed data, and the
preprocessing code. Writes MIE1517_Team5_final_report.zip next to final_report/."""
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "MIE1517_Team5_final_report.zip"
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", "outputs", ".pytest_cache"}
SKIP_FILES = {".DS_Store"}

PARTS = [
    "final_report",
    "event_adapter/adapter", "event_adapter/m1cw", "event_adapter/tests", "event_adapter/data_test",
    "event_adapter/train_adapter.py", "event_adapter/make_figures.py", "event_adapter/summarize_runs.py",
    "event_adapter/prepare_data.py", "event_adapter/check_test_package.py", "event_adapter/colab_final_test.ipynb",
    "event_adapter/colab_multicity.ipynb", "event_adapter/README.md", "event_adapter/requirements.txt",
    "src", "baseline_handoff", "01_citibike_preprocessing.ipynb", "02_sports_events.ipynb", "03_nyc_events.ipynb",
    "04_chicago_events.ipynb", "05_toronto_events.ipynb", "README.md", "requirements.txt",
]


def files(path):
    if path.is_file():
        yield path
        return
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.name not in SKIP_FILES and not SKIP_DIRS & set(p.relative_to(REPO).parts):
            yield p


def main():
    n = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for part in PARTS:
            for f in files(REPO / part):
                z.write(f, Path("MIE1517_Team5") / f.relative_to(REPO))
                n += 1
    print(f"{OUT.name}: {n} files, {OUT.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
