from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)

import matplotlib.pyplot as plt

from .config import Columns, Training, Paths

def build_model(cols: Columns = Columns(), tr: Training = Training()) -> Pipeline:
    vectorizer = TfidfVectorizer(
        max_features=tr.max_features,
        ngram_range=(1, tr.ngram_max),
        min_df=2,
    )

    clf = LogisticRegression(
        C=tr.C,
        max_iter=tr.max_iter,
        class_weight="balanced",  # helps with class imbalance
        solver="saga",
        n_jobs=-1,
        multi_class="multinomial",
    )

    return Pipeline([("tfidf", vectorizer), ("clf", clf)])

def train_model(model: Pipeline, train_df: pd.DataFrame, cols: Columns = Columns()) -> Pipeline:
    X = train_df[cols.text].astype(str).tolist()
    y = train_df[cols.label].astype(str).tolist()
    model.fit(X, y)
    return model

def evaluate_model(model: Pipeline, test_df: pd.DataFrame, cols: Columns = Columns()) -> Dict[str, Any]:
    X = test_df[cols.text].astype(str).tolist()
    y_true = test_df[cols.label].astype(str).tolist()

    y_pred = model.predict(X)
    labels = ["negative", "neutral", "positive"]

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels_order": labels,
    }
    return metrics

def save_confusion_matrix_png(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
    fig = plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

def save_model(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

def load_model(path: Path) -> Pipeline:
    return joblib.load(path)
