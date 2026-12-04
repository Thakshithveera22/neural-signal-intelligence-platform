# Deployment Guide

## Local Development
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -c requirements.lock
python scripts/download_chbmit_subset.py
python scripts/run_preprocessing.py
python scripts/run_feature_engineering.py
python scripts/run_model_training.py
python scripts/run_evaluation.py
python scripts/run_explainability.py
python scripts/generate_report.py
```

## Google Colab
```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/Thakshithveera22/neural-signal-intelligence-platform /content/neural-signal-intelligence-platform
%cd /content/neural-signal-intelligence-platform
!pip install -r requirements.txt -c requirements.lock
```

Run the notebooks in numeric order. For a fast smoke test, use the default single-record CHB-MIT subset. For a stronger experiment, edit `configs/records_chbmit.csv` and add more subjects and recordings.

## API Deployment
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

For production, place the API behind a reverse proxy, enable authentication, validate payload sizes, and store model artifacts in object storage.

## Dashboard Deployment
```bash
streamlit run app/dashboard.py --server.port 8501 --server.address 0.0.0.0
```

## Data and Model Artifacts
Persist these folders between sessions:

- `data/raw`
- `data/processed`
- `data/features`
- `models`
- `outputs`

## Research-Grade Recommendations
- Use subject-wise train/test splitting.
- Separate hyperparameter tuning from final evaluation.
- Report sensitivity, specificity, AUROC, AUPRC, false alarms per hour, and latency.
- Avoid evaluating overlapping windows from the same file in both train and test.
- Explicitly report cognitive proxy limitations when using seizure-only datasets.
