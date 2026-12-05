from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT)]

from make_synthetic_data import write_recordings
from neurosignal.evaluation import evaluate_model
from neurosignal.features import CognitiveStateEstimator, extract_features_from_epochs
from neurosignal.io import parse_chbmit_summary
from neurosignal.models import leakage_free_split, leave_one_recording_out, load_split, predict_feature_rows, train_anomaly_model, train_seizure_model
from neurosignal.preprocessing import save_preprocessed_record

BANDS = {"delta": [0.5, 4], "theta": [4, 8], "alpha": [8, 13], "beta": [13, 30], "gamma": [30, 40]}


def table(recordings, epochs=60):
    rows = []
    for r in range(recordings):
        for i in range(epochs):
            rows.append({"recording": f"r{r}", "epoch_id": i, "start_seconds": i * 5.0, "end_seconds": i * 5.0 + 10,
                         "label_seizure": int(i % 24 < 6), "f": float(i)})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("recordings", [1, 5])
def test_split_never_shares_overlapping_windows(recordings):
    df = table(recordings, epochs=144)
    train, test, strategy = leakage_free_split(df)
    assert not set(train) & set(test)
    for t in df.iloc[test].itertuples():
        other = df.iloc[train]
        clash = (other.recording == t.recording) & (other.start_seconds < t.end_seconds) & (other.end_seconds > t.start_seconds)
        assert not clash.any()
    if recordings > 1:
        assert strategy == "held-out recordings"
        assert not set(df.recording.iloc[train]) & set(df.recording.iloc[test])


def test_split_fails_clearly_without_enough_positives():
    df = table(1)
    df["label_seizure"] = 0
    df.loc[0, "label_seizure"] = 1
    with pytest.raises(ValueError, match="leakage free"):
        leakage_free_split(df)


def test_end_to_end(tmp_path):
    files = write_recordings(tmp_path / "raw", n_records=4)
    tables = []
    for edf in files:
        out = save_preprocessed_record(edf, edf.parent / "synthetic-summary.txt", tmp_path / "processed")
        epochs = np.load(out["epochs"])
        features = extract_features_from_epochs(epochs, pd.read_csv(out["metadata"]), BANDS)
        features.insert(0, "recording", edf.stem)
        tables.append(features)
    csv = tmp_path / "features.csv"
    pd.concat(tables, ignore_index=True).to_csv(csv, index=False)
    metrics = train_seizure_model(csv, tmp_path / "model", n_estimators=30)
    train_anomaly_model(csv, tmp_path / "model")
    assert metrics["split_strategy"] == "held-out recordings"
    result = evaluate_model(csv, tmp_path / "model", tmp_path / "figures", tmp_path / "eval.json")
    assert result["n_rows"] == len(load_split(tmp_path / "model")["test"]) == metrics["n_test"]
    assert "seizure_probability" in predict_feature_rows(pd.read_csv(csv), tmp_path / "model")


def test_cognitive_scores_in_range():
    scores = CognitiveStateEstimator.score_row({"global_theta_rel_power_mean": 0.2, "global_beta_rel_power_mean": 0.2})
    assert all(0 <= v <= 1 for v in scores.values())


def test_api_validation():
    from api.main import app

    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/predictions?limit=0").status_code == 422
    assert client.post("/predict/features", json={"features": {"x": 1}}).status_code in {422, 503}


def test_leave_one_recording_out(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for recording in ("a", "b", "c"):
        for i in range(40):
            label = int(10 <= i < 20)
            rows.append({"recording": recording, "epoch_id": i, "start_seconds": i * 5.0, "end_seconds": i * 5.0 + 10,
                         "label_seizure": label, "feature": label * 3 + rng.normal(), "noise": rng.normal()})
    path = tmp_path / "features.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    result = leave_one_recording_out(path, n_estimators=20)
    assert [f["recording"] for f in result["folds"]] == ["a", "b", "c"]
    assert result["pooled"]["windows"] == 120
    assert result["pooled"]["roc_auc"] > 0.8


@pytest.mark.parametrize("label", ["Seizure", "Seizure 1"])
def test_summary_parser_reads_both_chbmit_formats(tmp_path, label):
    path = tmp_path / "summary.txt"
    path.write_text("File Name: a.edf\nNumber of Seizures in File: 0\n\n"
                    f"File Name: b.edf\nNumber of Seizures in File: 1\n{label} Start Time: 2996 seconds\n{label} End Time: 3036 seconds\n")
    rows = parse_chbmit_summary(path)
    assert rows[["file", "start_seconds", "end_seconds"]].values.tolist() == [["b.edf", 2996, 3036]]


def test_summary_parser_rejects_missing_times(tmp_path):
    path = tmp_path / "summary.txt"
    path.write_text("File Name: b.edf\nNumber of Seizures in File: 1\n")
    with pytest.raises(ValueError):
        parse_chbmit_summary(path)
