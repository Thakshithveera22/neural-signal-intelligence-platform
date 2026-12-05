"""FastAPI backend for Neural Signal Intelligence."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import sys
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from neurosignal.config import get_paths, load_config
from neurosignal.features import CognitiveStateEstimator
from neurosignal.models import load_model, predict_feature_rows
from neurosignal.database import load_predictions, save_predictions
from neurosignal.reporting import generate_pdf_report

app = FastAPI(title="Neural Signal Intelligence API", version="1.0.0")
paths = get_paths(load_config())


@app.middleware("http")
async def require_api_key(request: Request, call_next):
    """When API_KEY is set, every route except /health needs it in the X-API-Key header."""
    key = os.getenv("API_KEY", "")
    if key and request.url.path != "/health":
        sent = request.headers.get("x-api-key", "")
        if not secrets.compare_digest(sent.encode(), key.encode()):
            return JSONResponse({"detail": "Missing or invalid API key"}, status_code=401)
    return await call_next(request)


class FeaturePayload(BaseModel):
    features: dict[str, float] = Field(..., description="One feature row keyed by feature name.")


class CognitivePayload(BaseModel):
    features: dict[str, float] = Field(..., description="Bandpower features for cognitive proxy scoring.")


def _records(df: pd.DataFrame) -> list[dict]:
    """Convert to JSON safe records (NaN becomes null)."""
    return json.loads(df.to_json(orient="records"))


@app.get("/health")
def health():
    return {"status": "ok", "service": "neural-signal-intelligence"}


@app.get("/metadata")
def metadata():
    model_exists = (paths.models / "seizure_model.joblib").exists()
    return {
        "model_available": model_exists,
        "warning": "Cognitive states are proxy scores unless trained with true cognitive labels.",
    }


@app.post("/predict/features")
def predict_features(payload: FeaturePayload):
    if not (paths.models / "seizure_model.joblib").exists():
        raise HTTPException(503, "No trained model. Run the training pipeline first.")
    _, columns = load_model(paths.models)
    known = {k: v for k, v in payload.features.items() if k in columns}
    if len(known) < len(columns) / 2:
        raise HTTPException(422, f"Provide at least half of the {len(columns)} model features; got {len(known)}.")
    pred = predict_feature_rows(pd.DataFrame([known]).reindex(columns=columns), paths.models)
    for k, v in CognitiveStateEstimator.score_row(pred.iloc[0].fillna(0.0)).items():
        pred[k] = v
    save_predictions(pred, paths.database)
    return _records(pred)[0]


@app.post("/analytics/cognitive-state")
def cognitive_state(payload: CognitivePayload):
    return CognitiveStateEstimator.score_row(payload.features)


@app.get("/predictions")
def predictions(limit: int = Query(100, ge=1, le=1000)):
    return _records(load_predictions(paths.database, limit=limit))


@app.post("/reports/pdf")
def report_pdf(limit: int = Query(100, ge=1, le=1000)):
    preds = load_predictions(paths.database, limit=limit)
    figures = list(paths.figures.glob("*.png")) + list(paths.explanations.glob("*.png"))
    pdf_path = paths.reports / "api_generated_eeg_report.pdf"
    generate_pdf_report(preds, pdf_path, figures=figures[:4])
    return FileResponse(pdf_path, media_type="application/pdf", filename=pdf_path.name)
