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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def split_xy(df: pd.DataFrame, label_col: str = "label_seizure") -> tuple[pd.DataFrame, pd.Series]:
    """Split feature table into X and y."""
    drop_cols = [label_col, "recording", "epoch_id", "start_seconds", "end_seconds"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    y = df[label_col].astype(int)
    return X, y


def leakage_free_split(df: pd.DataFrame, test_size: float = 0.25, random_state: int = 42,
                       block_seconds: float = 120.0) -> tuple[np.ndarray, np.ndarray, str]:
    """Split epochs so overlapping windows never appear on both sides.

    Whole recordings are held out when possible. Otherwise contiguous time blocks
    are held out and training windows that overlap a test window are removed.
    """
    y = df["label_seizure"].astype(int).to_numpy()
    recording = df["recording"].astype(str).to_numpy() if "recording" in df else np.full(len(df), "single")
    start = df["start_seconds"].to_numpy(float)
    end = df["end_seconds"].to_numpy(float)
    blocks = np.array([f"{r}:{int(s // block_seconds)}" for r, s in zip(recording, start, strict=True)])
    n_splits = max(2, round(1 / test_size))
    for groups, strategy in ((recording, "held-out recordings"), (blocks, "held-out time blocks")):
        if len(np.unique(groups)) < n_splits:
            continue
        folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        for train, test in folds.split(df, y, groups):
            keep = np.ones(len(train), dtype=bool)
            for name in np.unique(recording[test]):
                held = test[recording[test] == name]
                same = recording[train] == name
                overlaps = (start[train][:, None] < end[held]) & (end[train][:, None] > start[held])
                keep &= ~(same & overlaps.any(axis=1))
            train = train[keep]
            if len(np.unique(y[train])) == 2 and len(np.unique(y[test])) == 2:
                return train, test, strategy
    raise ValueError("Cannot build a leakage free split with both classes on each side. Add more seizure recordings.")


def _seizure_pipeline(random_state: int, n_estimators: int, max_depth: int | None, class_weight: str | dict) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, class_weight=class_weight,
                                       random_state=random_state, n_jobs=-1)),
    ])


def train_seizure_model(features_csv: str | Path, model_dir: str | Path,
                        random_state: int = 42, test_size: float = 0.25,
                        n_estimators: int = 300, max_depth: int | None = 10,
                        class_weight: str | dict = "balanced") -> dict:
    """Train a seizure detection model and save artifacts."""
    df = pd.read_csv(features_csv)
    X, y = split_xy(df)
    if y.nunique() < 2:
        raise ValueError("Training data contains only one class. Add more records or ensure seizure annotations overlap windows.")
    train, test, strategy = leakage_free_split(df, test_size, random_state)
    pipe = _seizure_pipeline(random_state, n_estimators, max_depth, class_weight)
    pipe.fit(X.iloc[train], y.iloc[train])
    y_test = y.iloc[test]
    proba = pipe.predict_proba(X.iloc[test])[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    metrics = {
        "split_strategy": strategy,
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "average_precision": float(average_precision_score(y_test, proba)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "positive_rate": float(y.mean()),
    }
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_dir / "seizure_model.joblib")
    (model_dir / "feature_columns.json").write_text(json.dumps(list(X.columns), indent=2), encoding="utf-8")
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (model_dir / "split.json").write_text(
        json.dumps({"train": train.tolist(), "test": test.tolist()}), encoding="utf-8")
    pd.DataFrame({"row": test, "y_true": y_test.values, "y_pred": pred, "seizure_probability": proba}).to_csv(
        model_dir / "test_predictions.csv", index=False
    )
    return metrics


def load_split(model_dir: str | Path) -> dict:
    return json.loads((Path(model_dir) / "split.json").read_text(encoding="utf-8"))


def train_anomaly_model(features_csv: str | Path, model_dir: str | Path) -> Path:
    """Train an unsupervised anomaly detector on non-seizure training windows."""
    df = pd.read_csv(features_csv).iloc[load_split(model_dir)["train"]]
    X, y = split_xy(df)
    X_ref = X[y == 0] if (y == 0).any() else X
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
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


def leave_one_recording_out(features_csv: str | Path, random_state: int = 42, n_estimators: int = 300,
                            max_depth: int | None = 10, class_weight: str | dict = "balanced",
                            threshold: float = 0.5) -> dict:
    """Hold out each recording in turn and report window level results per recording.

    A false alarm is a non-seizure window predicted as seizure. Overlapping windows are
    counted separately, so the hourly rate is window based, not event based.
    """
    df = pd.read_csv(features_csv)
    X, y = split_xy(df)
    recording = df["recording"].astype(str).to_numpy()
    if len(np.unique(recording)) < 2:
        raise ValueError("Leave-one-recording-out needs at least two recordings.")
    folds, all_y, all_p = [], [], []
    for name in np.unique(recording):
        test = recording == name
        if y[~test].nunique() < 2:
            raise ValueError(f"Training data without {name} has only one class.")
        pipe = _seizure_pipeline(random_state, n_estimators, max_depth, class_weight)
        pipe.fit(X[~test], y[~test])
        proba = pipe.predict_proba(X[test])[:, 1]
        pred = proba >= threshold
        truth = y[test].to_numpy().astype(bool)
        negatives = int((~truth).sum())
        hours = float(df.loc[test, "end_seconds"].max()) / 3600
        folds.append({
            "recording": name,
            "windows": int(test.sum()),
            "seizure_windows": int(truth.sum()),
            "sensitivity": float(pred[truth].mean()) if truth.any() else None,
            "specificity": float((~pred[~truth]).mean()) if negatives else None,
            "false_alarm_windows_per_hour": float(pred[~truth].sum() / hours),
            "roc_auc": float(roc_auc_score(truth, proba)) if truth.any() and negatives else None,
            "average_precision": float(average_precision_score(truth, proba)) if truth.any() else None,
        })
        all_y.append(truth)
        all_p.append(proba)
    truth, proba = np.concatenate(all_y), np.concatenate(all_p)
    pred = proba >= threshold
    return {
        "method": "leave-one-recording-out",
        "threshold": threshold,
        "folds": folds,
        "pooled": {
            "windows": int(len(truth)),
            "seizure_windows": int(truth.sum()),
            "sensitivity": float(pred[truth].mean()),
            "specificity": float((~pred[~truth]).mean()),
            "precision": float(truth[pred].mean()) if pred.any() else None,
            "roc_auc": float(roc_auc_score(truth, proba)),
            "average_precision": float(average_precision_score(truth, proba)),
        },
    }
