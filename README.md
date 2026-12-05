# Neural Signal Intelligence Platform

An EEG analysis pipeline for seizure window detection with spectral biomarkers, explainability, a FastAPI service, a Streamlit dashboard and PDF reports. It targets the public [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/).

> Research and education only. This is not a medical device. Attention, workload, fatigue and stress values are heuristic spectral proxies; CHB-MIT has no labels for them.

## Pipeline
| Step | Script | Output |
|---|---|---|
| Download | `download_chbmit_subset.py` | `data/raw/` |
| Filter and window (10 s, 50% overlap) | `run_preprocessing.py` | `data/processed/` |
| Features: band power, entropy, Hjorth, line length, ratios | `run_feature_engineering.py` | `data/features/` |
| Train Random Forest and Isolation Forest | `run_model_training.py` | `models/` |
| Evaluate on held-out rows | `run_evaluation.py` | `outputs/figures/` |
| Feature, permutation and SHAP importance | `run_explainability.py` | `outputs/explanations/` |
| Predict and store | `run_inference_and_store.py` | SQLite |
| Report | `generate_report.py` | `outputs/reports/` |

All scripts are in `scripts/` and run as `python scripts/<name>.py`.

## Evaluation method
Windows overlap, so a random split puts nearly identical signal in both training and test data and inflates scores. The split here holds out whole recordings when possible, otherwise contiguous time blocks with overlapping training windows removed. Evaluation, permutation importance and SHAP use held-out rows only. `models/metrics.json` records the strategy, sensitivity, specificity, ROC AUC and average precision.

Earlier versions of this project used a random split. Any score produced by them should not be quoted.

No performance numbers are published here yet: the corrected pipeline has been verified on synthetic recordings, not rerun on CHB-MIT.

## Setup (Python 3.11 or 3.12)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt -c requirements.lock
```
Real data (six `chb01` recordings listed in `configs/records_chbmit.csv`, a few hundred MB):
```bash
python scripts/download_chbmit_subset.py
```
Offline smoke test with artificial signals instead (scores are meaningless):
```bash
python scripts/make_synthetic_data.py
```
Then run the remaining pipeline scripts in table order. Keep synthetic and real recordings in separate runs.

To validate on real data without a local setup, run the "Real data validation (manual)" workflow in the Actions tab. It downloads from PhysioNet and uploads the metrics.

## Cross validation

`python scripts/run_cross_validation.py` holds out each recording in turn and writes `models/cv_metrics.json` with sensitivity, specificity, AUROC, average precision and false alarm windows per hour. Results are window based. With recordings from a single subject they say nothing about new patients.

## Docker
```bash
docker build -t eeg . && docker run -p 8000:8000 eeg
```

## Run the services
```bash
streamlit run app/dashboard.py
uvicorn api.main:app --port 8000
```
| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/metadata` | status |
| POST | `/predict/features` | predict from a feature row (at least half of the model features) |
| POST | `/analytics/cognitive-state` | proxy scores |
| GET | `/predictions` | stored history |
| POST | `/reports/pdf` | download a PDF report |

The API has no authentication; keep it local or put access control in front of it. Model files are loaded with joblib, so load only models you trained.

## Notebooks
`notebooks/01` to `08` run the same steps in Google Colab or Jupyter.

## Tests
```bash
pip install -r requirements-dev.txt -c requirements.lock
ruff check . && pytest && pip-audit -r requirements.txt
```
Tests cover the leakage free split, a full run from synthetic EDF files to predictions, and API validation.

## Limitations and next steps
- A small single subject subset says little about generalization; the next step is leave-one-subject-out evaluation over more patients.
- Recordings used for training are also scored by the inference script, so stored history is not a performance measure.
- No artifact rejection yet.

See `DEPLOYMENT_GUIDE.md` for deployment notes.

## Dependency lock

`requirements.lock` pins the tested versions and is used by CI and Docker. After editing a requirements file, regenerate it with:

```bash
uv pip compile --universal --python-version 3.11 requirements-dev.txt -o requirements.lock
```
