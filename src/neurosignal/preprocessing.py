"""EEG signal preprocessing and epoching."""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import mne

from .io import load_edf, parse_chbmit_summary


def preprocess_raw(raw: mne.io.BaseRaw, low_freq: float = 0.5, high_freq: float = 40.0,
                   notch_freq: float = 60.0, target_sfreq: float | None = 256) -> mne.io.BaseRaw:
    """Filter, notch-filter, and optionally resample EEG."""
    raw = raw.copy()
    raw.filter(l_freq=low_freq, h_freq=high_freq, verbose="ERROR")
    raw.notch_filter(freqs=[notch_freq], verbose="ERROR")
    if target_sfreq and abs(raw.info["sfreq"] - target_sfreq) > 1e-6:
        raw.resample(target_sfreq, verbose="ERROR")
    return raw


def create_epochs(raw: mne.io.BaseRaw, epoch_seconds: float = 10.0, overlap: float = 0.5) -> tuple[np.ndarray, pd.DataFrame]:
    """Segment continuous EEG into overlapping windows.

    Returns array shaped (n_epochs, n_channels, n_times) and metadata.
    """
    sfreq = float(raw.info["sfreq"])
    data = raw.get_data()
    win = int(epoch_seconds * sfreq)
    step = max(1, int(win * (1 - overlap)))
    epochs = []
    rows = []
    for start in range(0, data.shape[1] - win + 1, step):
        end = start + win
        epochs.append(data[:, start:end].astype("float32"))
        rows.append({
            "epoch_id": len(rows),
            "start_sample": start,
            "end_sample": end,
            "start_seconds": start / sfreq,
            "end_seconds": end / sfreq,
            "sfreq": sfreq,
            "n_channels": data.shape[0],
        })
    return np.stack(epochs), pd.DataFrame(rows)


def assign_seizure_labels(epoch_meta: pd.DataFrame, annotations: pd.DataFrame, file_name: str) -> pd.DataFrame:
    """Label an epoch as seizure if it overlaps an annotated seizure interval."""
    meta = epoch_meta.copy()
    meta["label_seizure"] = 0
    intervals = annotations[annotations["file"] == file_name]
    for row in intervals.itertuples(index=False):
        overlap = (meta["start_seconds"] < row.end_seconds) & (meta["end_seconds"] > row.start_seconds)
        meta.loc[overlap, "label_seizure"] = 1
    return meta


def save_preprocessed_record(edf_path: str | Path, summary_path: str | Path, output_dir: str | Path,
                             low_freq: float = 0.5, high_freq: float = 40.0, notch_freq: float = 60.0,
                             target_sfreq: float = 256, epoch_seconds: float = 10.0,
                             overlap: float = 0.5, max_channels: int | None = 23) -> dict:
    """Run preprocessing for one EDF file and save independent artifacts."""
    edf_path = Path(edf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = load_edf(edf_path, preload=True, max_channels=max_channels)
    raw_clean = preprocess_raw(raw, low_freq, high_freq, notch_freq, target_sfreq)
    epochs, meta = create_epochs(raw_clean, epoch_seconds, overlap)
    annotations = parse_chbmit_summary(summary_path)
    meta = assign_seizure_labels(meta, annotations, edf_path.name)
    base = edf_path.stem
    epochs_path = output_dir / f"{base}_epochs.npy"
    meta_path = output_dir / f"{base}_metadata.csv"
    ann_path = output_dir / f"{base}_annotations.csv"
    channels_path = output_dir / f"{base}_channels.json"
    np.save(epochs_path, epochs)
    meta.to_csv(meta_path, index=False)
    annotations.to_csv(ann_path, index=False)
    channels_path.write_text(json.dumps(raw_clean.ch_names, indent=2), encoding="utf-8")
    return {
        "epochs": str(epochs_path),
        "metadata": str(meta_path),
        "annotations": str(ann_path),
        "channels": str(channels_path),
        "n_epochs": int(epochs.shape[0]),
        "n_channels": int(epochs.shape[1]),
        "n_times": int(epochs.shape[2]),
    }
