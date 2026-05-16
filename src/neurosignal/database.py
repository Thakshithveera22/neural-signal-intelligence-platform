"""SQLite database integration."""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
from sqlalchemy import create_engine, text


def get_engine(db_path: str | Path):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{db_path}", future=True)


def initialize_database(db_path: str | Path) -> None:
    """Create database tables for metadata, predictions, and reports."""
    engine = get_engine(db_path)
    with engine.begin() as conn:
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS eeg_metadata (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file TEXT,
            subject TEXT,
            n_channels INTEGER,
            sample_rate REAL,
            duration_seconds REAL,
            created_at TEXT
        )
        """))
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            epoch_id INTEGER,
            start_seconds REAL,
            end_seconds REAL,
            seizure_probability REAL,
            predicted_seizure INTEGER,
            attention_proxy REAL,
            memory_workload_proxy REAL,
            fatigue_proxy REAL,
            cognitive_stress_proxy REAL,
            brainwave_anomaly_proxy REAL,
            created_at TEXT
        )
        """))
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_path TEXT,
            report_type TEXT,
            created_at TEXT
        )
        """))


def save_predictions(df: pd.DataFrame, db_path: str | Path) -> int:
    """Append predictions to the database."""
    initialize_database(db_path)
    out = df.copy()
    out["created_at"] = datetime.now(timezone.utc).isoformat()
    keep = [c for c in ["epoch_id", "start_seconds", "end_seconds", "seizure_probability", "predicted_seizure",
                        "attention_proxy", "memory_workload_proxy", "fatigue_proxy", "cognitive_stress_proxy",
                        "brainwave_anomaly_proxy", "created_at"] if c in out.columns]
    engine = get_engine(db_path)
    out[keep].to_sql("predictions", engine, if_exists="append", index=False)
    return len(out)


def load_predictions(db_path: str | Path, limit: int = 100) -> pd.DataFrame:
    """Load recent predictions from SQLite."""
    initialize_database(db_path)
    engine = get_engine(db_path)
    return pd.read_sql(f"SELECT * FROM predictions ORDER BY id DESC LIMIT {int(limit)}", engine)


def save_report_record(report_path: str | Path, db_path: str | Path, report_type: str = "cognitive_eeg") -> None:
    initialize_database(db_path)
    engine = get_engine(db_path)
    row = pd.DataFrame([{
        "report_path": str(report_path),
        "report_type": report_type,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }])
    row.to_sql("reports", engine, if_exists="append", index=False)
