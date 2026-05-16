"""Stage 01: download a CHB-MIT EEG subset.

What: Downloads EDF and summary files listed in configs/records_chbmit.csv.
Why: Raw EEG data and seizure annotations are required before preprocessing.
Expected outputs: data/raw/chbmit/<subject>/*.edf and summary text files.
Next dependency: scripts/run_preprocessing.py
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from neurosignal.downloader import download_chbmit_records

if __name__ == "__main__":
    files = download_chbmit_records()
    print("Downloaded or verified files:")
    for f in files:
        print(f" - {f}")
