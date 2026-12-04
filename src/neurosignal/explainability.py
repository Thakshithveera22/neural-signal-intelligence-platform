"""Explainable AI helpers."""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

from .models import load_model, load_split, split_xy


def save_feature_importance(features_csv: str | Path, model_dir: str | Path, output_dir: str | Path, top_n: int = 30) -> dict:
    """Save model feature importance, permutation importance, and SHAP summary when possible."""
    df = pd.read_csv(features_csv).iloc[load_split(model_dir)["test"]]
    X, y = split_xy(df)
    model, columns = load_model(model_dir)
    X = X.reindex(columns=columns)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clf = model.named_steps["clf"]
    importances = getattr(clf, "feature_importances_", np.zeros(len(columns)))
    fi = pd.DataFrame({"feature": columns, "importance": importances}).sort_values("importance", ascending=False)
    fi.to_csv(output_dir / "feature_importance.csv", index=False)

    top = fi.head(top_n).iloc[::-1]
    plt.figure(figsize=(10, max(6, top_n * 0.25)))
    plt.barh(top["feature"], top["importance"])
    plt.title("Top Feature Importances")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=160)
    plt.close()

    perm = permutation_importance(model, X.sample(min(len(X), 500), random_state=42),
                                  y.sample(min(len(y), 500), random_state=42), n_repeats=5, random_state=42)
    pi = pd.DataFrame({"feature": columns, "permutation_importance_mean": perm.importances_mean,
                       "permutation_importance_std": perm.importances_std}).sort_values("permutation_importance_mean", ascending=False)
    pi.to_csv(output_dir / "permutation_importance.csv", index=False)

    shap_status = "not_run"
    try:
        import shap
        transformed = model.named_steps["scaler"].transform(model.named_steps["imputer"].transform(X.head(500)))
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(transformed)
        values = shap_values[1] if isinstance(shap_values, list) and len(shap_values) > 1 else shap_values
        shap.summary_plot(values, pd.DataFrame(transformed, columns=columns), show=False, max_display=top_n)
        plt.tight_layout()
        plt.savefig(output_dir / "shap_summary.png", dpi=160, bbox_inches="tight")
        plt.close()
        shap_status = "saved"
    except Exception as exc:
        shap_status = f"skipped: {exc}"

    summary = {
        "feature_importance_csv": str(output_dir / "feature_importance.csv"),
        "feature_importance_png": str(output_dir / "feature_importance.png"),
        "permutation_importance_csv": str(output_dir / "permutation_importance.csv"),
        "shap_status": shap_status,
    }
    (output_dir / "explainability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
