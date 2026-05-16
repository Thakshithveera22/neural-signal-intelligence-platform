"""Project configuration utilities."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ProjectPaths:
    raw_data: Path
    processed_data: Path
    features: Path
    models: Path
    reports: Path
    figures: Path
    predictions: Path
    explanations: Path
    database: Path


def load_config(config_path: str | Path = "configs/default.yaml") -> dict:
    """Load YAML configuration with paths relative to project root."""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_paths(config: dict | None = None) -> ProjectPaths:
    """Return strongly typed project paths and create folders."""
    cfg = config or load_config()
    p = cfg["paths"]
    paths = ProjectPaths(
        raw_data=PROJECT_ROOT / p["raw_data"],
        processed_data=PROJECT_ROOT / p["processed_data"],
        features=PROJECT_ROOT / p["features"],
        models=PROJECT_ROOT / p["models"],
        reports=PROJECT_ROOT / p["reports"],
        figures=PROJECT_ROOT / p["figures"],
        predictions=PROJECT_ROOT / p["predictions"],
        explanations=PROJECT_ROOT / p["explanations"],
        database=PROJECT_ROOT / p["database"],
    )
    for folder in [paths.raw_data, paths.processed_data, paths.features, paths.models,
                   paths.reports, paths.figures, paths.predictions, paths.explanations,
                   paths.database.parent]:
        folder.mkdir(parents=True, exist_ok=True)
    return paths
