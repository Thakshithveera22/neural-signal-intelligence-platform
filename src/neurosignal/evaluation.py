"""Model evaluation and visualization."""
from __future__ import annotations

from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay

from .models import load_model, load_split, split_xy


def evaluate_model(features_csv: str | Path, model_dir: str | Path, figures_dir: str | Path, output_json: str | Path) -> dict:
    """Evaluate the saved model on the held-out rows only and save plots."""
    df = pd.read_csv(features_csv).iloc[load_split(model_dir)["test"]]
    X, y = split_xy(df)
    model, columns = load_model(model_dir)
    X = X.reindex(columns=columns)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    ConfusionMatrixDisplay.from_predictions(y, pred)
    plt.title("Confusion Matrix - Seizure Detection")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    if y.nunique() > 1:
        RocCurveDisplay.from_predictions(y, proba)
        plt.title("ROC Curve - Seizure Detection")
        plt.tight_layout()
        plt.savefig(figures_dir / "roc_curve.png", dpi=160)
        plt.close()

        PrecisionRecallDisplay.from_predictions(y, proba)
        plt.title("Precision-Recall Curve - Seizure Detection")
        plt.tight_layout()
        plt.savefig(figures_dir / "precision_recall_curve.png", dpi=160)
        plt.close()

    result = {
        "evaluated_on": "held-out test rows",
        "n_rows": int(len(df)),
        "positive_rate": float(y.mean()),
        "mean_seizure_probability": float(proba.mean()),
        "max_seizure_probability": float(proba.max()),
        "figures": [str(p) for p in figures_dir.glob("*.png")],
    }
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
