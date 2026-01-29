from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any, Optional
from pathlib import Path
import mlflow
import mlflow.pyfunc

from .config import Serving, MLflowConfig, Columns
from .model import load_model

app = FastAPI(title="Crypto Sentiment API", version="1.0.0")

cols = Columns()

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    label: str
    proba: Optional[Dict[str, float]] = None

_model = None
_using_mlflow = False

def _load():
    global _model, _using_mlflow
    serve = Serving()
    mf = MLflowConfig()

    if serve.model_uri:
        mlflow.set_tracking_uri(mf.tracking_uri)
        _model = mlflow.pyfunc.load_model(serve.model_uri)
        _using_mlflow = True
    else:
        _model = load_model(serve.local_model_path)
        _using_mlflow = False

@app.on_event("startup")
def startup_event():
    _load()

@app.get("/health")
def health():
    return {"status": "ok", "using_mlflow_uri": _using_mlflow}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if _model is None:
        _load()

    if _using_mlflow:
        # pyfunc expects a DataFrame
        import pandas as pd
        pred = _model.predict(pd.DataFrame({cols.text: [req.text]}))
        label = str(pred[0])
        return PredictResponse(label=label)
    else:
        label = str(_model.predict([req.text])[0])
        # Provide probabilities if available
        proba = None
        if hasattr(_model, "predict_proba"):
            probs = _model.predict_proba([req.text])[0]
            classes = list(getattr(_model, "classes_", []))
            if classes:
                proba = {str(c): float(p) for c, p in zip(classes, probs)}
        return PredictResponse(label=label, proba=proba)
