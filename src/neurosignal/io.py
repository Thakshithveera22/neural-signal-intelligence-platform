"""EEG loading and annotation parsing."""
from __future__ import annotations

from pathlib import Path
import re
import pandas as pd
import mne


def load_edf(path: str | Path, preload: bool = True, max_channels: int | None = None) -> mne.io.BaseRaw:
    """Load an EDF recording using MNE and optionally limit channels for fast demos."""
    path = Path(path)
    raw = mne.io.read_raw_edf(path, preload=preload, verbose="ERROR")
    raw.pick_types(eeg=True, exclude=[])
    if max_channels is not None and len(raw.ch_names) > max_channels:
        raw.pick(raw.ch_names[:max_channels])
    return raw


def parse_chbmit_summary(summary_path: str | Path) -> pd.DataFrame:
    """Parse CHB-MIT summary files into seizure intervals.

    Returns columns: file, seizure_index, start_seconds, end_seconds.
    """
    text = Path(summary_path).read_text(errors="ignore")
    blocks = re.split(r"File Name:\s*", text)[1:]
    rows: list[dict] = []
    for block in blocks:
        lines = block.splitlines()
        file_name = lines[0].strip()
        n_match = re.search(r"Number of Seizures in File:\s*(\d+)", block)
        n = int(n_match.group(1)) if n_match else 0
        for idx in range(1, n + 1):
            s = re.search(rf"Seizure {idx} Start Time:\s*(\d+)\s*seconds", block)
            e = re.search(rf"Seizure {idx} End Time:\s*(\d+)\s*seconds", block)
            if s and e:
                rows.append({
                    "file": file_name,
                    "seizure_index": idx,
                    "start_seconds": int(s.group(1)),
                    "end_seconds": int(e.group(1)),
                })
    return pd.DataFrame(rows, columns=["file", "seizure_index", "start_seconds", "end_seconds"])


def find_record_files(raw_root: str | Path) -> list[Path]:
    """Find EDF files under the raw dataset folder."""
    return sorted(Path(raw_root).glob("**/*.edf"))
