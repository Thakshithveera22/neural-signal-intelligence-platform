"""Stage 06: explain model decisions.

What: Saves feature importance, permutation importance, and SHAP summary when available.
Why: Biomedical AI needs interpretability, not black-box predictions alone.
Expected outputs: outputs/explanations/*.csv, *.png, explainability_summary.json.
Next dependency: scripts/generate_report.py
"""
from pathlib import Path
import sys
import json
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from neurosignal.config import load_config, get_paths
from neurosignal.explainability import save_feature_importance

if __name__ == "__main__":
    cfg = load_config()
    paths = get_paths(cfg)
    summary = save_feature_importance(paths.features / "all_features.csv", paths.models, paths.explanations)
    print(json.dumps(summary, indent=2))
