"""Streamlit dashboard for EEG analytics."""
from __future__ import annotations

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import joblib

# ---------------------------------------------------------------------
# Project path setup
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from neurosignal.config import get_paths, load_config
from neurosignal.database import load_predictions

# ---------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Neural Signal Intelligence",
    layout="wide",
)

paths = get_paths(load_config())

features_dir = ROOT / "data" / "features"
processed_dir = ROOT / "data" / "processed"
outputs_dir = ROOT / "outputs"
explain_dir = ROOT / "outputs" / "explanations"
figures_dir = ROOT / "outputs" / "figures"
reports_dir = ROOT / "outputs" / "reports"
models_dir = ROOT / "models"

st.sidebar.title("Neural Signal Intelligence")

page = st.sidebar.radio(
    "Navigate",
    [
        "How It Works",
        "Dashboard",
        "Manual Input Prediction",
    ],
)

st.sidebar.divider()
st.sidebar.caption("AI-powered EEG analytics research prototype")


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------
def load_feature_table() -> pd.DataFrame | None:
    """Load the main feature table if available."""
    all_features = features_dir / "all_features.csv"

    if all_features.exists():
        return pd.read_csv(all_features)

    feature_files = sorted(features_dir.glob("*_features.csv"))

    if feature_files:
        return pd.read_csv(feature_files[0])

    return None


def load_model_and_columns():
    """Load trained seizure model and expected feature columns."""
    model_path = models_dir / "seizure_model.joblib"
    columns_path = models_dir / "feature_columns.json"

    if not model_path.exists() or not columns_path.exists():
        return None, None

    model = joblib.load(model_path)

    with open(columns_path, "r", encoding="utf-8") as f:
        columns = json.load(f)

    return model, columns


# ---------------------------------------------------------------------
# PAGE 1: HOW IT WORKS
# ---------------------------------------------------------------------
if page == "How It Works":
    st.title("AI-Powered Neural Signal Intelligence Platform")

    st.markdown(
        """
        This platform processes EEG brain signals and converts them into
        machine-learning-ready biomarkers. It supports seizure-risk analytics,
        brainwave analysis, cognitive proxy monitoring, explainable AI, and
        PDF reporting.

        This is a research prototype, not a clinical diagnostic system.
        """
    )

    st.divider()

    st.header("1. What the Platform Does")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Signal Processing")
        st.write(
            """
            - Loads EEG recordings
            - Applies filtering
            - Splits EEG into epochs
            - Saves clean time-series arrays
            """
        )

    with c2:
        st.subheader("Feature Engineering")
        st.write(
            """
            - Delta, theta, alpha, beta, gamma power
            - Spectral ratios
            - Entropy features
            - Cognitive proxy scores
            """
        )

    with c3:
        st.subheader("AI Analytics")
        st.write(
            """
            - Seizure probability
            - Prediction analytics
            - Model evaluation
            - Explainability outputs
            """
        )

    st.divider()

    st.header("2. End-to-End Workflow")

    workflow = pd.DataFrame(
        {
            "Stage": [
                "1. Dataset Download",
                "2. Preprocessing",
                "3. Feature Engineering",
                "4. Model Training",
                "5. Evaluation",
                "6. Explainability",
                "7. Inference and Database Storage",
                "8. Report Generation",
            ],
            "Script": [
                "scripts/download_chbmit_subset.py",
                "scripts/run_preprocessing.py",
                "scripts/run_feature_engineering.py",
                "scripts/run_model_training.py",
                "scripts/run_evaluation.py",
                "scripts/run_explainability.py",
                "scripts/run_inference_and_store.py",
                "scripts/generate_report.py",
            ],
            "Output": [
                "data/raw/",
                "data/processed/",
                "data/features/all_features.csv",
                "models/seizure_model.joblib",
                "outputs/figures/",
                "outputs/explanations/",
                "database predictions",
                "outputs/reports/",
            ],
        }
    )

    st.dataframe(workflow, use_container_width=True)

    st.divider()

    st.header("3. Run Order")

    st.code(
        """
python scripts/download_chbmit_subset.py
python scripts/run_preprocessing.py
python scripts/run_feature_engineering.py
python scripts/run_model_training.py
python scripts/run_evaluation.py
python scripts/run_explainability.py
python scripts/run_inference_and_store.py
python scripts/generate_report.py
streamlit run app/dashboard.py
        """,
        language="powershell",
    )

    st.divider()

    st.header("4. Scientific Limitation")

    st.warning(
        """
        The CHB-MIT dataset supports seizure detection, but it does not provide
        real labels for attention, memory workload, fatigue, or stress.

        Those values in this app are proxy scores derived from EEG spectral
        biomarkers. Do not present them as clinically validated mental-state labels.
        """
    )

    st.divider()

    st.header("5. Current Artifact Status")

    status_rows = []

    checks = {
        "Raw EEG data": ROOT / "data" / "raw",
        "Processed epochs": ROOT / "data" / "processed",
        "Feature tables": ROOT / "data" / "features",
        "Trained models": ROOT / "models",
        "Explainability outputs": ROOT / "outputs" / "explanations",
        "Reports": ROOT / "outputs" / "reports",
    }

    for name, folder in checks.items():
        exists = folder.exists()
        file_count = len(list(folder.rglob("*"))) if exists else 0

        status_rows.append(
            {
                "Artifact": name,
                "Folder": str(folder),
                "Exists": exists,
                "File Count": file_count,
            }
        )

    st.dataframe(pd.DataFrame(status_rows), use_container_width=True)


# ---------------------------------------------------------------------
# PAGE 2: DASHBOARD
# ---------------------------------------------------------------------
elif page == "Dashboard":
    st.title("Neural Signal Intelligence Dashboard")

    st.caption(
        "EEG analytics, prediction monitoring, feature-domain brainwave "
        "visualization, explainability, and report access."
    )

    with st.sidebar:
        st.header("Artifacts")

        feature_files = sorted(features_dir.glob("*_features.csv"))
        all_features = features_dir / "all_features.csv"

        if all_features.exists() and all_features not in feature_files:
            feature_files.insert(0, all_features)

        epoch_files = sorted(processed_dir.glob("*_epochs.npy"))
        meta_files = sorted(processed_dir.glob("*_metadata.csv"))

        selected_features = st.selectbox(
            "Feature table",
            [str(p) for p in feature_files] or [""],
        )

        selected_epochs = st.selectbox(
            "Epoch array",
            [str(p) for p in epoch_files] or [""],
        )

        selected_meta = st.selectbox(
            "Epoch metadata",
            [str(p) for p in meta_files] or [""],
        )

    # -----------------------------------------------------------------
    # Prediction analytics
    # -----------------------------------------------------------------
    st.subheader("Prediction Analytics")

    try:
        preds = load_predictions(paths.database, limit=500)
    except Exception as exc:
        st.warning(f"Could not load saved predictions: {exc}")
        preds = pd.DataFrame()

    if preds.empty:
        st.info("No saved predictions yet. Run inference script or call the API.")
    else:
        c1, c2, c3 = st.columns(3)

        c1.metric("Rows", len(preds))

        if "seizure_probability" in preds.columns:
            c2.metric(
                "Mean seizure probability",
                f"{preds['seizure_probability'].mean():.3f}",
            )
        else:
            c2.metric("Mean seizure probability", "n/a")

        if "predicted_seizure" in preds.columns:
            c3.metric(
                "Predicted seizure windows",
                int(preds["predicted_seizure"].sum()),
            )
        else:
            c3.metric("Predicted seizure windows", "n/a")

        if "seizure_probability" in preds.columns:
            fig = px.line(
                preds.reset_index(),
                x="index",
                y="seizure_probability",
                title="Seizure Probability Over Saved Predictions",
            )
            st.plotly_chart(fig, use_container_width=True)

        proxy_cols = [
            c
            for c in [
                "attention_proxy",
                "memory_workload_proxy",
                "fatigue_proxy",
                "cognitive_stress_proxy",
                "brainwave_anomaly_proxy",
            ]
            if c in preds.columns
        ]

        if proxy_cols:
            fig = px.line(
                preds.reset_index(),
                x="index",
                y=proxy_cols,
                title="Cognitive Proxy Scores",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(preds.head(100), use_container_width=True)

    st.divider()

    # -----------------------------------------------------------------
    # Feature-domain analytics
    # -----------------------------------------------------------------
    st.subheader("Feature-Domain Brainwave Analytics")

    if selected_features:
        try:
            df = pd.read_csv(selected_features)

            st.write(f"Loaded feature table: `{selected_features}`")
            st.write(f"Shape: `{df.shape[0]} rows x {df.shape[1]} columns`")

            band_cols = [
                c
                for c in df.columns
                if c.startswith("global_") and "rel_power_mean" in c
            ]

            if band_cols:
                heatmap_data = df[band_cols].head(200).T

                fig = px.imshow(
                    heatmap_data,
                    aspect="auto",
                    title="Brainwave Relative-Power Heatmap",
                )
                st.plotly_chart(fig, use_container_width=True)

                fig = px.line(
                    df[band_cols].reset_index(),
                    x="index",
                    y=band_cols,
                    title="Bandpower Trends",
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No global relative-power brainwave columns found.")

            proxy_cols = [
                c
                for c in [
                    "attention_proxy",
                    "memory_workload_proxy",
                    "fatigue_proxy",
                    "cognitive_stress_proxy",
                    "brainwave_anomaly_proxy",
                ]
                if c in df.columns
            ]

            if proxy_cols:
                fig = px.line(
                    df[proxy_cols].reset_index(),
                    x="index",
                    y=proxy_cols,
                    title="Cognitive Proxy Trends",
                )
                st.plotly_chart(fig, use_container_width=True)

            label_cols = [
                c
                for c in df.columns
                if "label" in c.lower()
                or "seizure" in c.lower()
                or "target" in c.lower()
            ]

            if label_cols:
                st.write("Detected label columns:")
                st.dataframe(df[label_cols].head(20), use_container_width=True)

            st.dataframe(df.head(50), use_container_width=True)

        except Exception as exc:
            st.error(f"Could not load feature table: {exc}")
    else:
        st.info("Run feature engineering to populate feature tables.")

    st.divider()

    # -----------------------------------------------------------------
    # EEG waveform viewer
    # -----------------------------------------------------------------
    st.subheader("EEG Waveform Viewer")

    if selected_epochs and selected_meta:
        try:
            epochs = np.load(selected_epochs, mmap_mode="r")
            meta = pd.read_csv(selected_meta)

            idx = st.slider("Epoch index", 0, max(0, len(epochs) - 1), 0)

            epoch = epochs[idx]
            sfreq = float(meta.iloc[idx]["sfreq"])
            t = np.arange(epoch.shape[1]) / sfreq

            fig = go.Figure()

            max_channels = min(epoch.shape[0], 8)
            offset = np.std(epoch) if np.std(epoch) > 0 else 1.0

            for ch in range(max_channels):
                fig.add_trace(
                    go.Scatter(
                        x=t,
                        y=epoch[ch] + ch * offset,
                        mode="lines",
                        name=f"ch{ch}",
                    )
                )

            fig.update_layout(
                title=f"EEG Epoch {idx}",
                xaxis_title="Seconds",
                yaxis_title="Amplitude + offset",
            )

            st.plotly_chart(fig, use_container_width=True)

            st.write("Epoch metadata:")
            st.dataframe(meta.iloc[[idx]], use_container_width=True)

        except Exception as exc:
            st.error(f"Could not load EEG waveform: {exc}")
    else:
        st.info("Run preprocessing to populate epoch arrays.")

    st.divider()

    # -----------------------------------------------------------------
    # Explainability outputs
    # -----------------------------------------------------------------
    st.subheader("Explainability Outputs")

    st.write("Explainability folder being checked:")
    st.code(str(explain_dir))

    if not explain_dir.exists():
        st.error("Explainability folder does not exist.")
        st.info("Expected folder: outputs/explanations")
    else:
        png_files = sorted(explain_dir.glob("*.png"))
        csv_files = sorted(explain_dir.glob("*.csv"))

        st.write("PNG files found:")
        st.code([p.name for p in png_files])

        st.write("CSV files found:")
        st.code([p.name for p in csv_files])

        if not png_files and not csv_files:
            st.warning(
                "No explainability artifacts found. Run: "
                "`python scripts/run_explainability.py`"
            )

        for img in png_files:
            st.image(
                str(img),
                caption=img.name,
                use_container_width=True,
            )

        for csv_file in csv_files:
            try:
                st.write(f"Explainability data: `{csv_file.name}`")
                exp_df = pd.read_csv(csv_file)
                st.dataframe(exp_df.head(50), use_container_width=True)

                numeric_cols = exp_df.select_dtypes(include="number").columns.tolist()

                if len(exp_df.columns) >= 2 and numeric_cols:
                    feature_col = exp_df.columns[0]
                    value_col = numeric_cols[0]
                    top_df = exp_df.head(30)

                    fig = px.bar(
                        top_df,
                        x=value_col,
                        y=feature_col,
                        orientation="h",
                        title=f"Top Explainability Values from {csv_file.name}",
                    )
                    fig.update_layout(yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(fig, use_container_width=True)

            except Exception as exc:
                st.error(f"Could not load {csv_file.name}: {exc}")

    st.divider()

    # -----------------------------------------------------------------
    # Reports
    # -----------------------------------------------------------------
    st.subheader("Generated Reports")

    report_files = sorted(reports_dir.glob("*.pdf"))

    if report_files:
        for report in report_files:
            st.write(f"PDF report found: `{report.name}`")

            with open(report, "rb") as f:
                st.download_button(
                    label=f"Download {report.name}",
                    data=f,
                    file_name=report.name,
                    mime="application/pdf",
                )
    else:
        st.info("No PDF reports found yet. Run `python scripts/generate_report.py`.")


# ---------------------------------------------------------------------
# PAGE 3: MANUAL INPUT PREDICTION
# ---------------------------------------------------------------------
elif page == "Manual Input Prediction":
    st.title("Manual EEG Biomarker Input Prediction")

    st.markdown(
        """
        This page lets you manually provide EEG biomarker values and generate
        a seizure-risk prediction.

        The correct way to use this page is not to type random numbers.
        Use it to test how the model responds when biomarkers such as theta,
        alpha, beta, gamma power, or cognitive proxy values change.
        """
    )

    st.warning(
        """
        This is a model demonstration interface. It is not a medical diagnostic tool.
        """
    )

    model, columns = load_model_and_columns()

    if model is None or columns is None:
        st.error(
            "Model files not found. Run `python scripts/run_model_training.py` first."
        )
    else:
        st.success("Model loaded successfully.")

        feature_df = load_feature_table()

        if feature_df is not None:
            st.subheader("Option 1: Predict from an Existing EEG Feature Row")

            row_idx = st.slider(
                "Select row from feature table",
                0,
                max(0, len(feature_df) - 1),
                0,
            )

            selected_row = feature_df.iloc[[row_idx]].copy()

            st.write("Selected row preview:")
            st.dataframe(selected_row.head(1), use_container_width=True)

            if st.button("Predict Selected Row"):
                X = selected_row.reindex(columns=columns, fill_value=0)

                if hasattr(model, "predict_proba"):
                    prob = float(model.predict_proba(X)[0, 1])
                else:
                    pred = int(model.predict(X)[0])
                    prob = float(pred)

                pred_label = int(prob >= 0.5)

                c1, c2 = st.columns(2)

                c1.metric("Seizure Probability", f"{prob:.3f}")
                c2.metric("Predicted Class", pred_label)

                if prob >= 0.7:
                    st.error("High model-predicted seizure risk.")
                elif prob >= 0.4:
                    st.warning("Moderate model-predicted seizure risk.")
                else:
                    st.success("Low model-predicted seizure risk.")

        st.divider()

        st.subheader("Option 2: Manual Input Values")

        st.markdown(
            """
            The full model may contain hundreds of EEG features. For
            beginner-friendly testing, this form shows the most interpretable
            global and proxy features if they exist. Missing model features are
            filled with zero.
            """
        )

        preferred_features = [
            "global_delta_rel_power_mean",
            "global_theta_rel_power_mean",
            "global_alpha_rel_power_mean",
            "global_beta_rel_power_mean",
            "global_gamma_rel_power_mean",
            "theta_beta_ratio",
            "alpha_beta_ratio",
            "slow_fast_ratio",
            "attention_proxy",
            "memory_workload_proxy",
            "fatigue_proxy",
            "cognitive_stress_proxy",
            "brainwave_anomaly_proxy",
        ]

        visible_features = [c for c in preferred_features if c in columns]

        if not visible_features:
            visible_features = columns[:20]

        default_values = {}

        if feature_df is not None:
            for col in visible_features:
                if col in feature_df.columns and pd.api.types.is_numeric_dtype(feature_df[col]):
                    default_values[col] = float(feature_df[col].median())
                else:
                    default_values[col] = 0.0
        else:
            for col in visible_features:
                default_values[col] = 0.0

        manual_values = {}

        with st.form("manual_prediction_form"):
            st.write("Enter EEG biomarker values:")

            cols_ui = st.columns(2)

            for i, feature in enumerate(visible_features):
                with cols_ui[i % 2]:
                    manual_values[feature] = st.number_input(
                        feature,
                        value=float(default_values.get(feature, 0.0)),
                        step=0.01,
                        format="%.6f",
                    )

            submitted = st.form_submit_button("Run Manual Prediction")

        if submitted:
            input_row = pd.DataFrame([{col: 0.0 for col in columns}])

            for feature, value in manual_values.items():
                input_row.loc[0, feature] = value

            if hasattr(model, "predict_proba"):
                prob = float(model.predict_proba(input_row)[0, 1])
            else:
                pred = int(model.predict(input_row)[0])
                prob = float(pred)

            pred_label = int(prob >= 0.5)

            st.subheader("Prediction Result")

            c1, c2 = st.columns(2)

            c1.metric("Seizure Probability", f"{prob:.3f}")
            c2.metric("Predicted Class", pred_label)

            if prob >= 0.7:
                st.error("High model-predicted seizure risk.")
            elif prob >= 0.4:
                st.warning("Moderate model-predicted seizure risk.")
            else:
                st.success("Low model-predicted seizure risk.")

            st.write("Manual input used:")
            st.dataframe(pd.DataFrame([manual_values]), use_container_width=True)

        st.divider()

        st.subheader("Model Feature Information")

        st.write(f"Model expects `{len(columns)}` features.")

        with st.expander("Show all model feature names"):
            st.write(columns)