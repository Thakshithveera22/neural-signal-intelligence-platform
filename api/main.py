"""FastAPI backend for Neural Signal Intelligence."""
from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from neurosignal.config import get_paths, load_config
from neurosignal.features import CognitiveStateEstimator
from neurosignal.models import predict_feature_rows
from neurosignal.database import load_predictions, save_predictions
from neurosignal.reporting import generate_pdf_report

app = FastAPI(title="Neural Signal Intelligence API", version="1.0.0")
paths = get_paths(load_config())


class FeaturePayload(BaseModel):
    features: dict = Field(..., description="One feature row keyed by feature name.")


class CognitivePayload(BaseModel):
    features: dict = Field(..., description="Bandpower features for cognitive proxy scoring.")


@app.get("/health")
def health():
    return {"status": "ok", "service": "neural-signal-intelligence"}


@app.get("/metadata")
def metadata():
    model_exists = (paths.models / "seizure_model.joblib").exists()
    return {
        "model_available": model_exists,
        "database": str(paths.database),
        "warning": "Cognitive states are proxy scores unless trained with true cognitive labels.",
    }


@app.post("/predict/features")
def predict_features(payload: FeaturePayload):
    df = pd.DataFrame([payload.features])
    pred = predict_feature_rows(df, paths.models)
    cognitive = CognitiveStateEstimator.score_row(pred.iloc[0])
    for k, v in cognitive.items():
        pred[k] = v
    save_predictions(pred, paths.database)
    return pred.iloc[0].to_dict()


@app.post("/analytics/cognitive-state")
def cognitive_state(payload: CognitivePayload):
    return CognitiveStateEstimator.score_row(payload.features)


@app.get("/predictions")
def predictions(limit: int = 100):
    return load_predictions(paths.database, limit=limit).to_dict(orient="records")


@app.post("/reports/pdf")
def report_pdf(limit: int = 100):
    preds = load_predictions(paths.database, limit=limit)
    figures = list(paths.figures.glob("*.png")) + list(paths.explanations.glob("*.png"))
    pdf_path = paths.reports / "api_generated_eeg_report.pdf"
    generate_pdf_report(preds, pdf_path, figures=figures[:4])
    return {"report_path": str(pdf_path)}
