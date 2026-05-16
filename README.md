# AI-Powered Neural Signal Intelligence and Cognitive State Analysis Platform

## Project Overview
This repository is a complete, modular, Google Colab-compatible neuroscience AI platform for EEG signal processing, brainwave analytics, seizure detection, neural biomarker discovery, explainable AI, backend APIs, dashboarding, database logging, and PDF report generation.

The default dataset workflow uses the **CHB-MIT Scalp EEG Database** because it is publicly accessible through PhysioNet and includes annotated seizure intervals. The code is written so the same pipeline can be adapted to the TUH EEG Corpus when institutional access and storage are available.

> Important scientific boundary: CHB-MIT contains seizure annotations, not direct labels for attention, memory workload, fatigue, or stress. This platform therefore implements seizure detection as supervised learning and implements attention/workload/fatigue/stress as transparent spectral-biomarker proxy scores. Do not present those proxy scores as clinical ground truth.

## Neuroscience Background
Electroencephalography (EEG) measures electrical activity from scalp electrodes. Neural oscillations are often summarized by frequency bands:

- Delta: 0.5-4 Hz, commonly associated with deep sleep and slow cortical activity.
- Theta: 4-8 Hz, associated with drowsiness, memory processes, and cognitive control.
- Alpha: 8-13 Hz, associated with relaxed wakefulness and cortical idling patterns.
- Beta: 13-30 Hz, associated with active cognition and sensorimotor activity.
- Gamma: 30-40+ Hz, associated with fast cortical processing, though scalp gamma is vulnerable to muscle artifact.

Seizure detection uses abnormal temporal and spectral patterns. In this project, EEG windows are transformed into engineered biomarkers such as bandpower, entropy, Hjorth parameters, line length, and spectral ratios. These features feed machine learning models and explainability modules.

## Problem Statement
Clinical EEG is long, noisy, multichannel, and difficult to inspect manually at scale. The goal is to build a research-grade but beginner-friendly platform that turns raw EEG files into interpretable predictions, visualizations, reports, and API responses.

## Objectives
1. Load large EEG recordings from CHB-MIT or compatible EDF datasets.
2. Clean and filter EEG signals.
3. Segment EEG into independent time windows.
4. Extract signal-processing and frequency-domain biomarkers.
5. Train a supervised seizure detection model.
6. Estimate cognitive proxy states from spectral features.
7. Explain model decisions with feature importance and SHAP.
8. Serve predictions through FastAPI.
9. Visualize signals and analytics in Streamlit.
10. Store predictions, metadata, and reports in SQLite.
11. Generate professional PDF reports.

## Dataset Information
### Primary dataset: CHB-MIT Scalp EEG Database
The default downloader fetches a small reproducible subset from PhysioNet, starting with `chb01/chb01_03.edf` and its summary file. You can expand to additional patients by adding records to `configs/records_chbmit.csv`.

### Alternative dataset: TUH EEG Corpus
TUH EEG is much larger and more clinically diverse. It often requires account-based access, larger storage, and stricter preprocessing conventions. Use this repository's EDF loading, preprocessing, feature engineering, and modeling modules as a starting point.

## EEG Workflow
1. **Download dataset subset**: `scripts/download_chbmit_subset.py`
2. **Preprocess EEG**: `scripts/run_preprocessing.py`
3. **Extract features**: `scripts/run_feature_engineering.py`
4. **Train model**: `scripts/run_model_training.py`
5. **Evaluate model**: `scripts/run_evaluation.py`
6. **Explain predictions**: `scripts/run_explainability.py`
7. **Generate report**: `scripts/generate_report.py`
8. **Launch API/dashboard**: `api/main.py`, `app/dashboard.py`

Each stage saves its outputs so later stages can run independently.

## ML Workflow
- Input: EDF recordings and seizure interval annotations.
- Preprocessing: filtering, notch filtering, channel selection, resampling, epoching.
- Feature engineering: statistical, spectral, entropy, Hjorth, line-length, band-ratio, and anomaly features.
- Labels: seizure vs non-seizure based on overlap with annotated seizure intervals.
- Model: baseline Random Forest classifier with class balancing.
- Explainability: impurity-based feature importance, permutation importance, and SHAP when available.
- Output: trained model, scaler, feature schema, predictions, metrics, plots, explanations.

## Dashboard Features
The Streamlit dashboard provides:

- EEG waveform viewer.
- Brainwave bandpower heatmap.
- Seizure probability monitoring.
- Cognitive proxy state analytics.
- Frequency-domain plots.
- Feature importance display.
- Saved prediction browser.

Run:

```bash
streamlit run app/dashboard.py
```

## API Endpoints
Run:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health` - API status.
- `GET /metadata` - model and feature metadata.
- `POST /predict/features` - predict from a feature row.
- `POST /analytics/cognitive-state` - compute cognitive proxy scores from bandpower features.
- `GET /predictions` - read saved prediction history.
- `POST /reports/pdf` - generate a PDF report from recent predictions.

## Setup Instructions
```bash
git clone <your-repo-url>
cd neural_signal_intelligence
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_chbmit_subset.py
python scripts/run_preprocessing.py
python scripts/run_feature_engineering.py
python scripts/run_model_training.py
python scripts/run_evaluation.py
python scripts/run_explainability.py
python scripts/generate_report.py
```

## Google Colab Guide
1. Upload this repository ZIP to Colab or clone it from GitHub.
2. Run:

```python
!pip install -r requirements.txt
```

3. Execute notebooks in order:

- `notebooks/01_dataset_download.ipynb`
- `notebooks/02_preprocessing.ipynb`
- `notebooks/03_feature_engineering.ipynb`
- `notebooks/04_model_training.ipynb`
- `notebooks/05_evaluation.ipynb`
- `notebooks/06_explainable_ai.ipynb`
- `notebooks/07_dashboard_and_api.ipynb`
- `notebooks/08_pdf_reporting.ipynb`

Every notebook explains what it does, why it matters, expected outputs, generated files, and the next dependency.

## Deployment Guide
See `DEPLOYMENT_GUIDE.md` for local deployment, Colab execution, Docker-style deployment notes, and cloud deployment recommendations.

## Future Improvements
- Train deep learning models such as EEGNet, TCNs, transformers, and graph neural networks.
- Add subject-wise cross-validation to reduce data leakage.
- Add artifact detection for eye blinks, EMG, electrode pops, and motion noise.
- Add calibration datasets with true attention, workload, fatigue, and stress labels.
- Add BIDS conversion support.
- Add TUH EEG Corpus ingestion with scalable data loaders.
- Add real-time streaming from Lab Streaming Layer or EEG hardware SDKs.

## Research Applications
- Epileptic seizure detection and warning systems.
- EEG biomarker discovery.
- Cognitive workload monitoring.
- Neuroergonomics.
- Clinical EEG triage research.
- Brain-computer interface preprocessing pipelines.
- Explainable AI for biomedical time series.

## Ethical and Clinical Disclaimer
This repository is for research and education. It is not a medical device, not validated for diagnosis, and not suitable for clinical decision-making without rigorous validation, regulatory review, and expert clinical oversight.
