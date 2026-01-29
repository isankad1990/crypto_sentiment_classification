from __future__ import annotations

import argparse
import mlflow
from .config import MLflowConfig

def main():
    parser = argparse.ArgumentParser(description="Register an MLflow run's model into the Model Registry")
    parser.add_argument("--run-id", required=True, help="Run ID from MLflow UI")
    parser.add_argument("--model-name", default=MLflowConfig().registered_model_name, help="Registered model name")
    args = parser.parse_args()

    mf = MLflowConfig()
    mlflow.set_tracking_uri(mf.tracking_uri)

    # Register the model artifact logged at artifact_path="model"
    model_uri = f"runs:/{args.run_id}/model"
    result = mlflow.register_model(model_uri=model_uri, name=args.model_name)

    print(f"Registered model: name={result.name}, version={result.version}")
    print("Tip: set MODEL_URI like: models:/<name>/<stage-or-version> when serving/scoring.")

if __name__ == "__main__":
    main()
