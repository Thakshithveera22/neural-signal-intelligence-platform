"""Stage 07: run inference and store results.

What: Applies trained seizure model to feature table and stores predictions in SQLite.
Why: Dashboard, API, and reports need persistent prediction records.
Expected outputs: outputs/predictions/latest_predictions.csv and outputs/neurosignal.sqlite.
Next dependency: dashboard/API/reporting.
"""
from pathlib import Path
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from neurosignal.config import load_config, get_paths
from neurosignal.models import predict_feature_rows
from neurosignal.features import CognitiveStateEstimator
from neurosignal.database import save_predictions

if __name__ == "__main__":
    cfg = load_config()
    paths = get_paths(cfg)
    df = pd.read_csv(paths.features / "all_features.csv")
    preds = predict_feature_rows(df, paths.models)
    proxy = preds.apply(CognitiveStateEstimator.score_row, axis=1, result_type="expand")
    for col in proxy.columns:
        preds[col] = proxy[col].values
    out = paths.predictions / "latest_predictions.csv"
    preds.to_csv(out, index=False)
    n = save_predictions(preds, paths.database)
    print(f"Saved {n} predictions to {paths.database}")
    print(f"Prediction CSV: {out}")
