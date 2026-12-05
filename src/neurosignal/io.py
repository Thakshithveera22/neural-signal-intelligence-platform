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
    raw.pick("eeg", exclude=[])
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
        # Some subjects number their seizures ("Seizure 1 Start Time"), others such as chb01 do not.
        starts = re.findall(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds", block)
        ends = re.findall(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds", block)
        if len(starts) != n or len(ends) != n:
            raise ValueError(f"{file_name}: summary lists {n} seizures but {len(starts)} starts and {len(ends)} ends were found.")
        for idx, (start, end) in enumerate(zip(starts, ends, strict=True), 1):
            rows.append({"file": file_name, "seizure_index": idx, "start_seconds": int(start), "end_seconds": int(end)})
    return pd.DataFrame(rows, columns=["file", "seizure_index", "start_seconds", "end_seconds"])


def find_record_files(raw_root: str | Path) -> list[Path]:
    """Find EDF files under the raw dataset folder."""
    return sorted(Path(raw_root).glob("**/*.edf"))
