"""Stage 05: evaluate model.

What: Generates confusion matrix, ROC, and precision-recall plots.
Why: Biomedical models require transparent performance diagnostics.
Expected outputs: outputs/figures/*.png and outputs/predictions/evaluation_summary.json.
Next dependency: scripts/run_explainability.py
"""
from pathlib import Path
import sys
import json
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from neurosignal.config import load_config, get_paths
from neurosignal.evaluation import evaluate_model

if __name__ == "__main__":
    cfg = load_config()
    paths = get_paths(cfg)
    result = evaluate_model(paths.features / "all_features.csv", paths.models, paths.figures, paths.predictions / "evaluation_summary.json")
    print(json.dumps(result, indent=2))
