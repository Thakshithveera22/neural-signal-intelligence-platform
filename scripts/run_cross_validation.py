"""Leave-one-recording-out evaluation.

Run after feature engineering. Writes models/cv_metrics.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from neurosignal.config import get_paths, load_config
from neurosignal.models import leave_one_recording_out

if __name__ == "__main__":
    cfg = load_config()
    paths = get_paths(cfg)
    features_csv = paths.features / "all_features.csv"
    if not features_csv.exists():
        raise SystemExit("Missing all_features.csv. Run feature engineering first.")
    model = cfg["model"]
    result = leave_one_recording_out(features_csv, model["random_state"], model["n_estimators"],
                                     model["max_depth"], model["class_weight"])
    paths.models.mkdir(parents=True, exist_ok=True)
    (paths.models / "cv_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
