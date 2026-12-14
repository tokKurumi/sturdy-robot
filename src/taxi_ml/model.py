import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from taxi_ml.contracts import FEATURE_COLUMNS
from taxi_ml.paths import METRICS_PATH, MODEL_PATH


def _model_params() -> dict:
    params_path = Path(__file__).resolve().parents[2] / "params.yaml"
    return yaml.safe_load(params_path.read_text())["model"]


def train_baseline(frame: pd.DataFrame, model_path: Path = MODEL_PATH) -> dict[str, float]:
    if frame["long_trip"].nunique() != 2 or frame["long_trip"].value_counts().min() < 2:
        raise ValueError("Training data must contain at least two examples of each target class")
    params = _model_params()
    x_train, x_test, y_train, y_test = train_test_split(
        frame[FEATURE_COLUMNS],
        frame["long_trip"].astype(int),
        test_size=float(os.getenv("MODEL_TEST_SIZE", params["test_size"])),
        random_state=int(os.getenv("MODEL_RANDOM_STATE", params["random_state"])),
        stratify=frame["long_trip"],
    )
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=int(os.getenv("MODEL_MAX_ITER", params["max_iter"])),
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "accuracy": float((predictions == y_test.to_numpy()).mean()),
        "rmse": float(np.sqrt(mean_squared_error(y_test, probabilities))),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model_path = model_path.with_suffix(f"{model_path.suffix}.tmp")
    joblib.dump(model, temporary_model_path, compress=3)
    temporary_model_path.replace(model_path)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_metrics_path = METRICS_PATH.with_suffix(".json.tmp")
    temporary_metrics_path.write_text(json.dumps(metrics, indent=2))
    temporary_metrics_path.replace(METRICS_PATH)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "nyc-taxi-long-trips"))
    with mlflow.start_run():
        mlflow.log_params(
            {
                "model": "class_weighted_logistic_regression",
                "max_iter": model.named_steps["classifier"].max_iter,
                "test_size": float(os.getenv("MODEL_TEST_SIZE", params["test_size"])),
                "features": ",".join(FEATURE_COLUMNS),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.log_artifact(str(model_path), artifact_path="weights")
    return metrics
