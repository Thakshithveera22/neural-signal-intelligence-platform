"""Dataset download helpers for CHB-MIT EEG files."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import requests
from tqdm import tqdm

from .config import get_paths, PROJECT_ROOT


def download_file(url: str, destination: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a file with streaming and skip if it already exists."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already exists: {destination}")
        return destination
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(destination, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=destination.name) as bar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    return destination


def download_chbmit_records(records_csv: str | Path = "configs/records_chbmit.csv") -> list[Path]:
    """Download EDF files and summary text files listed in records_chbmit.csv."""
    records_path = PROJECT_ROOT / records_csv
    records = pd.read_csv(records_path)
    paths = get_paths()
    downloaded: list[Path] = []
    for row in records.itertuples(index=False):
        subject_dir = paths.raw_data / row.subject
        edf_dest = subject_dir / f"{row.record}.edf"
        summary_dest = subject_dir / f"{row.subject}-summary.txt"
        downloaded.append(download_file(row.edf_url, edf_dest))
        downloaded.append(download_file(row.summary_url, summary_dest))
    return downloaded
