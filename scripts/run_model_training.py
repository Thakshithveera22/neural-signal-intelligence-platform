"""Stage 04: train seizure and anomaly models.

What: Trains Random Forest seizure classifier and Isolation Forest anomaly detector.
Why: Supervised seizure probability and unsupervised abnormal-pattern scoring are core platform outputs.
Expected outputs: models/seizure_model.joblib, feature_columns.json, metrics.json, anomaly_model.joblib.
Next dependency: scripts/run_evaluation.py
"""
from pathlib import Path
import sys
import json
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from neurosignal.config import load_config, get_paths
from neurosignal.models import train_seizure_model, train_anomaly_model

if __name__ == "__main__":
    cfg = load_config()
    paths = get_paths(cfg)
    features_csv = paths.features / "all_features.csv"
    if not features_csv.exists():
        raise SystemExit("Missing all_features.csv. Run feature engineering first.")
    metrics = train_seizure_model(
        features_csv=features_csv,
        model_dir=paths.models,
        random_state=cfg["model"]["random_state"],
        test_size=cfg["model"]["test_size"],
        n_estimators=cfg["model"]["n_estimators"],
        max_depth=cfg["model"]["max_depth"],
        class_weight=cfg["model"]["class_weight"],
    )
    anomaly_path = train_anomaly_model(features_csv, paths.models)
    print(json.dumps(metrics, indent=2))
    print(f"Saved anomaly model: {anomaly_path}")
