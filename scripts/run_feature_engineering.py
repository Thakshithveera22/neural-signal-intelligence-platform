"""Stage 03: extract neural biomarkers.

What: Converts EEG epochs into temporal, spectral, entropy, and ratio features.
Why: Models need compact interpretable biomarkers instead of raw time series.
Expected outputs: data/features/<record>_features.csv.
Next dependency: scripts/run_model_training.py
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from neurosignal.config import load_config, get_paths
from neurosignal.features import extract_features_from_epochs, CognitiveStateEstimator

if __name__ == "__main__":
    cfg = load_config()
    paths = get_paths(cfg)
    generated = []
    for epochs_path in sorted(paths.processed_data.glob("*_epochs.npy")):
        base = epochs_path.name.replace("_epochs.npy", "")
        meta_path = paths.processed_data / f"{base}_metadata.csv"
        ch_path = paths.processed_data / f"{base}_channels.json"
        if not meta_path.exists():
            continue
        epochs = np.load(epochs_path)
        metadata = pd.read_csv(meta_path)
        channels = json.loads(ch_path.read_text(encoding="utf-8")) if ch_path.exists() else None
        features = extract_features_from_epochs(epochs, metadata, cfg["features"]["bands"], channels)
        proxy = features.apply(CognitiveStateEstimator.score_row, axis=1, result_type="expand")
        features = pd.concat([features, proxy], axis=1)
        features.insert(0, "recording", base)
        out = paths.features / f"{base}_features.csv"
        features.to_csv(out, index=False)
        generated.append(str(out))
        print(f"Saved features: {out} shape={features.shape}")
    if generated:
        all_df = pd.concat([pd.read_csv(p) for p in generated], ignore_index=True)
        all_path = paths.features / "all_features.csv"
        all_df.to_csv(all_path, index=False)
        print(f"Saved combined feature table: {all_path} shape={all_df.shape}")
    else:
        raise SystemExit("No preprocessed epoch files found. Run preprocessing first.")
