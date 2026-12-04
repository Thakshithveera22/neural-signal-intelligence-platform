"""Create small synthetic EEG recordings to smoke test the pipeline offline.

The signals are artificial. Scores obtained on them say nothing about real EEG.
"""
from pathlib import Path
import argparse
import sys

import numpy as np
import pyedflib

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from neurosignal.config import get_paths, load_config

SFREQ = 256
CHANNELS = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1"]


def write_recordings(output: Path, n_records: int = 4, seconds: int = 300, seed: int = 0) -> list[Path]:
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    summary, files = [], []
    for i in range(n_records):
        data = rng.normal(0, 20, (len(CHANNELS), seconds * SFREQ))
        start = 100 + 10 * i
        t = np.arange(40 * SFREQ) / SFREQ
        data[:, start * SFREQ:(start + 40) * SFREQ] += 120 * np.sin(2 * np.pi * 4 * t)
        path = output / f"synthetic_{i + 1:02d}.edf"
        writer = pyedflib.EdfWriter(str(path), len(CHANNELS))
        writer.setSignalHeaders([
            {"label": name, "dimension": "uV", "sample_frequency": SFREQ, "physical_min": -500, "physical_max": 500,
             "digital_min": -32768, "digital_max": 32767, "transducer": "", "prefilter": ""}
            for name in CHANNELS
        ])
        writer.writeSamples(list(np.clip(data, -500, 500)))
        writer.close()
        files.append(path)
        summary.append(f"File Name: {path.name}\nNumber of Seizures in File: 1\n"
                       f"Seizure 1 Start Time: {start} seconds\nSeizure 1 End Time: {start + 40} seconds\n")
    (output / "synthetic-summary.txt").write_text("\n".join(summary), encoding="utf-8")
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=4)
    args = parser.parse_args()
    for file in write_recordings(get_paths(load_config()).raw_data / "synthetic", args.records):
        print(file)
