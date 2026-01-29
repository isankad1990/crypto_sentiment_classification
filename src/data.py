from __future__ import annotations

from typing import Tuple, Optional
import ast
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Paths, Columns, Training
from .utils.text import clean_text

SENTIMENT_CANON = {
    "positive": "positive",
    "pos": "positive",
    "1": "positive",
    "neutral": "neutral",
    "neu": "neutral",
    "0": "neutral",
    "negative": "negative",
    "neg": "negative",
    "-1": "negative",
}

_CLASS_RE = re.compile(r"['\"]class['\"]\s*:\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)

def _extract_class_from_mapping(value: object) -> Optional[str]:
    """Handle Kaggle variants where sentiment is stored as a dict-like object/string.

    Examples seen in the wild:
      - {'class': 'neutral', 'polarity': 0.0, 'subjectivity': 0.0}
      - "{'class': 'positive', 'polarity': 0.5, 'subjectivity': 0.5}"
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None

    if isinstance(value, dict):
        v = value.get("class") or value.get("label")
        return str(v).strip().lower() if v is not None else None

    s = str(value).strip()

    # Try literal_eval (works for python-dict-like strings with single quotes)
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, dict):
            v = parsed.get("class") or parsed.get("label")
            return str(v).strip().lower() if v is not None else None
    except Exception:
        pass

    # Fallback regex
    m = _CLASS_RE.search(s)
    if m:
        return m.group(1).strip().lower()

    return None

def _canon_label(x: object) -> Optional[str]:
    if x is None:
        return None

    # If it's dict-like, extract the class first
    extracted = _extract_class_from_mapping(x)
    if extracted is not None:
        x = extracted

    s = str(x).strip().lower()
    return SENTIMENT_CANON.get(s, s if s in {"positive", "neutral", "negative"} else None)

def load_raw(paths: Paths = Paths(), cols: Columns = Columns()) -> pd.DataFrame:
    if not paths.raw_csv.exists():
        raise FileNotFoundError(
            f"Raw CSV not found at {paths.raw_csv}. Put your Kaggle CSV there."
        )
    return pd.read_csv(paths.raw_csv)

def normalize_dataframe(df: pd.DataFrame, cols: Columns = Columns()) -> pd.DataFrame:
    # Validate required columns
    missing = [c for c in [cols.text, cols.label] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Available columns: {list(df.columns)}. "
            f"Update src/config.py (Columns) to match your dataset."
        )

    out = df.copy()

    # If both 'title' and the selected text column exist, concatenate for better signal
    if "title" in out.columns and cols.text in out.columns and cols.text != "title":
        out[cols.text] = out["title"].fillna("").astype(str) + " " + out[cols.text].fillna("").astype(str)

    out[cols.text] = out[cols.text].astype(str).map(clean_text)

    out[cols.label] = out[cols.label].map(_canon_label)
    out = out.dropna(subset=[cols.label])
    out = out[out[cols.text].str.len() > 0]

    # Optional: parse date if present
    if cols.date in out.columns:
        out[cols.date] = pd.to_datetime(out[cols.date], errors="coerce", utc=True)

    return out

def train_val_split(
    df: pd.DataFrame,
    cols: Columns = Columns(),
    tr: Training = Training()
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        df,
        test_size=tr.test_size,
        random_state=tr.random_state,
        stratify=df[cols.label],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
