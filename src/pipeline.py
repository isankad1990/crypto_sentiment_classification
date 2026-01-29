from __future__ import annotations

import argparse
import json
from typing import Optional

import pandas as pd
import numpy as np

from .config import Paths, Columns, Training, MLflowConfig, Serving
from .data import load_raw, normalize_dataframe, train_val_split
from .model import (
    build_model,
    train_model,
    evaluate_model,
    save_model,
    save_confusion_matrix_png,
    load_model,
)

# MLflow is recommended for the case study. This repo still works without it
# (it will just skip experiment tracking).
try:
    import mlflow
    import mlflow.sklearn
except Exception:  # pragma: no cover
    mlflow = None

def _ensure_dirs(paths: Paths) -> None:
    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    paths.outputs_dir.mkdir(parents=True, exist_ok=True)

def train_cmd() -> Optional[str]:
    paths = Paths()
    cols = Columns()
    tr = Training()
    mf = MLflowConfig()
    serve = Serving()

    _ensure_dirs(paths)

    df_raw = load_raw(paths, cols)
    df = normalize_dataframe(df_raw, cols)

    train_df, test_df = train_val_split(df, cols, tr)

    # Save splits for transparency/reproducibility
    train_path = paths.processed_dir / "train.csv"
    test_path = paths.processed_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    model = build_model(cols, tr)
    model = train_model(model, train_df, cols)
    metrics = evaluate_model(model, test_df, cols)

    # Save outputs for report/dashboard
    metrics_path = paths.outputs_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm = np.array(metrics["confusion_matrix"])
    cm_path = paths.outputs_dir / "confusion_matrix.png"
    save_confusion_matrix_png(cm, metrics["labels_order"], cm_path)

    # Save local model for serving fallback
    local_model_path = serve.local_model_path
    save_model(model, local_model_path)

    # MLflow tracking (if installed)
    run_id = None
    if mlflow is not None:
        mlflow.set_tracking_uri(mf.tracking_uri)
        mlflow.set_experiment(mf.experiment_name)

        with mlflow.start_run() as run:
            run_id = run.info.run_id

            mlflow.log_params({
                "test_size": tr.test_size,
                "random_state": tr.random_state,
                "tfidf_max_features": tr.max_features,
                "tfidf_ngram_max": tr.ngram_max,
                "lr_C": tr.C,
                "lr_max_iter": tr.max_iter,
                "class_weight": "balanced",
                "text_column": cols.text,
                "label_column": cols.label,
            })

            mlflow.log_metrics({
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
            })

            mlflow.log_artifact(str(metrics_path))
            mlflow.log_artifact(str(cm_path))
            mlflow.log_artifact(str(train_path))
            mlflow.log_artifact(str(test_path))
            mlflow.log_artifact(str(local_model_path))

            # Log MLflow model artifact
            mlflow.sklearn.log_model(model, artifact_path="model")

        print(f"MLflow run ID: {run_id}")
    else:
        print("MLflow not installed; skipped experiment tracking. (Install: pip install -r requirements.txt)")

    print(f"Wrote: {metrics_path}, {cm_path}, {local_model_path}")
    return run_id

def score_cmd() -> None:
    paths = Paths()
    cols = Columns()
    mf = MLflowConfig()
    serve = Serving()

    _ensure_dirs(paths)

    df_raw = load_raw(paths, cols)
    df = normalize_dataframe(df_raw, cols)

    # Load model: prefer MLflow URI if set, else local joblib model.
    if serve.model_uri:
        if mlflow is None:
            raise RuntimeError("MODEL_URI is set but MLflow is not installed. Install dependencies first.")
        mlflow.set_tracking_uri(mf.tracking_uri)
        pyfunc_model = mlflow.pyfunc.load_model(serve.model_uri)
        df["predicted_sentiment"] = pyfunc_model.predict(pd.DataFrame({cols.text: df[cols.text]}))
    else:
        model = load_model(serve.local_model_path)
        df["predicted_sentiment"] = model.predict(df[cols.text].tolist())

    # Save for dashboard
    out_path = paths.outputs_dir / "predictions.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote predictions to {out_path}")

def main():
    parser = argparse.ArgumentParser(description="Case Study Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    sub.add_parser("score")

    args = parser.parse_args()
    if args.cmd == "train":
        train_cmd()
    elif args.cmd == "score":
        score_cmd()
    else:
        raise SystemExit("Unknown command")

if __name__ == "__main__":
    main()
