# Crypto News Sentiment – End-to-End Pipeline (Case Study)

This repository implements an **end-to-end ML pipeline for text sentiment classification** over a crypto-news dataset:
- Data ingestion + cleansing + preprocessing
- Feature extraction (TF–IDF)
- Train/validate a multi-class classifier (positive/neutral/negative)
- Experiment tracking with **MLflow**
- Optional model registration (MLflow Model Registry-compatible backend)
- Local **HTTP API** serving with **FastAPI**
- **Streamlit dashboard** to explore sentiment trends over time, by cryptocurrency, and by source

> This matches the case-study requirements: end-to-end pipeline, Kaggle crypto-news ingestion, class imbalance handling, model serving on localhost, and an interactive dashboard.

---

## 1) Setup (Windows / macOS / Linux)

### Create a virtual environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### Install dependencies
```bash
pip install -r requirements.txt
```

---

## 2) Get the data (Kaggle crypto-news dataset)

1. Download the dataset from Kaggle (the case study references a "Kaggle crypto-news dataset").
2. Put the CSV file at:
```
data/raw/crypto_news.csv
```

### Configure the column mapping (important)

### If you're using the provided `crypto_news.csv` with columns:
`date, sentiment, source, subject, text, title, url`

This repo is already configured for that format:
- text: `text` (it will automatically concatenate `title + text`)
- label: `sentiment` (supports dict-like values containing `{'class': 'positive' ...}` by extracting `class`)
- date: `date`
- source: `source`
- crypto/topic: `subject`

Different Kaggle versions can use different column names.
Edit `src/config.py` to map:
- text column (title/body/headline)
- label column (sentiment)
- optional columns: date, source, cryptocurrency/coin

---

## 3) Run the pipeline (train + evaluate + batch score)

```bash
python -m src.pipeline train
python -m src.pipeline score
```

Outputs:
- `outputs/metrics.json`
- `outputs/confusion_matrix.png`
- `outputs/predictions.csv` (batch predictions for dashboard)

MLflow tracking:
- local runs in `./mlruns`
- optional registry backend in `./mlflow.db`

---

## 4) Start MLflow UI (optional, recommended)

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
```
Open the UI in your browser (MLflow prints the URL).

---

## 5) Start the local HTTP API (FastAPI)

```bash
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

Test:
```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" \
  -d "{\"text\": \"Bitcoin surges after ETF approval rumor\"}"
```

Swagger docs:
- http://127.0.0.1:8000/docs

---

## 6) Start the dashboard (Streamlit)

```bash
streamlit run app/dashboard.py
```

---

## 7) Optional: register model in MLflow Model Registry

If you have MLflow tracking set to sqlite backend (`sqlite:///mlflow.db`), you can register the best run:

```bash
python -m src.register_model --run-id <RUN_ID_FROM_MLFLOW_UI> --model-name crypto-sentiment
```

Then set the serving to use the registered model by environment variable:
```bash
# Windows PowerShell:
$env:MODEL_URI="models:/crypto-sentiment/None"
# macOS/Linux:
export MODEL_URI="models:/crypto-sentiment/None"
```
(If you later use stages like `Production`, update the URI accordingly.)

---

## Repo structure

```
src/
  config.py
  pipeline.py        # orchestration: train/score
  data.py            # load + clean + split
  model.py           # train + evaluate + save
  register_model.py  # optional model registry helper
  api.py             # FastAPI serving
  utils/
    text.py          # text cleaning helpers
app/
  dashboard.py       # Streamlit dashboard
data/
  raw/crypto_news.csv
outputs/
  predictions.csv
  metrics.json
```

---

## Notes
- Baseline model: TF–IDF + Logistic Regression, using `class_weight="balanced"` to handle class imbalance.
- Designed to be readable, modular, and easy to explain in an interview.
