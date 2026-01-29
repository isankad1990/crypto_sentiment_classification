from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parents[1]

@dataclass(frozen=True)
class Paths:
    raw_csv: Path = BASE_DIR / "data" / "raw" / "crypto_news.csv"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    outputs_dir: Path = BASE_DIR / "outputs"
    mlruns_dir: Path = BASE_DIR / "mlruns"
    mlflow_db: Path = BASE_DIR / "mlflow.db"

@dataclass(frozen=True)
class Columns:
    # Update these if your Kaggle dataset uses different names.
    # Common variants: "title", "headline", "text", "content", "article"
    text: str = os.getenv("COL_TEXT", "text")
    # Common variants: "sentiment", "label"
    label: str = os.getenv("COL_LABEL", "sentiment")
    # Optional metadata columns used by the dashboard:
    date: str = os.getenv("COL_DATE", "date")
    source: str = os.getenv("COL_SOURCE", "source")
    crypto: str = os.getenv("COL_CRYPTO", "subject")

@dataclass(frozen=True)
class Training:
    test_size: float = float(os.getenv("TEST_SIZE", "0.2"))
    random_state: int = int(os.getenv("RANDOM_STATE", "42"))
    max_features: int = int(os.getenv("TFIDF_MAX_FEATURES", "20000"))
    ngram_max: int = int(os.getenv("TFIDF_NGRAM_MAX", "2"))
    # Logistic Regression settings
    C: float = float(os.getenv("LR_C", "2.0"))
    max_iter: int = int(os.getenv("LR_MAX_ITER", "1000"))

@dataclass(frozen=True)
class MLflowConfig:
    # A sqlite backend helps support MLflow Model Registry features.
    tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{Paths().mlflow_db}")
    experiment_name: str = os.getenv("MLFLOW_EXPERIMENT", "crypto-sentiment-case-study")
    registered_model_name: str = os.getenv("REGISTERED_MODEL_NAME", "crypto-sentiment")

@dataclass(frozen=True)
class Serving:
    # Prefer MLflow model URI if provided, otherwise fall back to local joblib model file.
    model_uri: str | None = os.getenv("MODEL_URI")  # e.g. "models:/crypto-sentiment/Production"
    local_model_path: Path = Paths().outputs_dir / "model.joblib"
