"""Machine learning training and inference."""
from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def split_xy(df: pd.DataFrame, label_col: str = "label_seizure") -> tuple[pd.DataFrame, pd.Series]:
    """Split feature table into X and y."""
    drop_cols = [label_col, "epoch_id", "start_seconds", "end_seconds"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    y = df[label_col].astype(int)
    return X, y


def train_seizure_model(features_csv: str | Path, model_dir: str | Path,
                        random_state: int = 42, test_size: float = 0.25,
                        n_estimators: int = 300, max_depth: int | None = 10,
                        class_weight: str | dict = "balanced") -> dict:
    """Train a seizure detection model and save artifacts."""
    df = pd.read_csv(features_csv)
    X, y = split_xy(df)
    if y.nunique() < 2:
        raise ValueError("Training data contains only one class. Add more records or ensure seizure annotations overlap windows.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1,
        )),
    ])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)) if len(set(y_test)) > 1 else None,
        "average_precision": float(average_precision_score(y_test, proba)),
        "classification_report": classification_report(y_test, pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "positive_rate": float(y.mean()),
    }
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_dir / "seizure_model.joblib")
    (model_dir / "feature_columns.json").write_text(json.dumps(list(X.columns), indent=2), encoding="utf-8")
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"y_true": y_test.values, "y_pred": pred, "seizure_probability": proba}).to_csv(
        model_dir / "test_predictions.csv", index=False
    )
    return metrics


def train_anomaly_model(features_csv: str | Path, model_dir: str | Path) -> Path:
    """Train unsupervised anomaly detector on non-seizure windows."""
    df = pd.read_csv(features_csv)
    X, y = split_xy(df)
    X_ref = X[y == 0] if (y == 0).any() else X
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", IsolationForest(contamination="auto", random_state=42)),
    ])
    pipe.fit(X_ref)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "anomaly_model.joblib"
    joblib.dump(pipe, path)
    return path


def load_model(model_dir: str | Path):
    """Load trained seizure model and feature columns."""
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / "seizure_model.joblib")
    columns = json.loads((model_dir / "feature_columns.json").read_text(encoding="utf-8"))
    return model, columns


def predict_feature_rows(df: pd.DataFrame, model_dir: str | Path) -> pd.DataFrame:
    """Predict seizure probability for feature rows."""
    model, columns = load_model(model_dir)
    X = df.reindex(columns=columns)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    out = df.copy()
    out["seizure_probability"] = proba
    out["predicted_seizure"] = pred
    return out
