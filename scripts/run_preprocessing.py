"""Stage 02: preprocess EEG files.

What: Loads EDF, filters signal, creates epochs, assigns seizure labels.
Why: Machine learning needs clean, fixed-length windows with labels.
Expected outputs: *_epochs.npy, *_metadata.csv, *_annotations.csv, *_channels.json.
Next dependency: scripts/run_feature_engineering.py
"""
from pathlib import Path
import sys
import json
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from neurosignal.config import load_config, get_paths
from neurosignal.io import find_record_files
from neurosignal.preprocessing import save_preprocessed_record

if __name__ == "__main__":
    cfg = load_config()
    paths = get_paths(cfg)
    signal_cfg = cfg["signal"]
    edf_files = find_record_files(paths.raw_data)
    if not edf_files:
        raise SystemExit("No EDF files found. Run scripts/download_chbmit_subset.py first.")
    manifests = []
    for edf in edf_files:
        summary_candidates = list(edf.parent.glob("*-summary.txt"))
        if not summary_candidates:
            print(f"Skipping {edf}: no summary file found.")
            continue
        manifest = save_preprocessed_record(
            edf_path=edf,
            summary_path=summary_candidates[0],
            output_dir=paths.processed_data,
            low_freq=signal_cfg["low_freq"],
            high_freq=signal_cfg["high_freq"],
            notch_freq=signal_cfg["notch_freq"],
            target_sfreq=signal_cfg["sample_rate"],
            epoch_seconds=signal_cfg["epoch_seconds"],
            overlap=signal_cfg["overlap"],
            max_channels=signal_cfg["max_channels"],
        )
        manifests.append(manifest)
        print(json.dumps(manifest, indent=2))
    (paths.processed_data / "preprocessing_manifest.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")
