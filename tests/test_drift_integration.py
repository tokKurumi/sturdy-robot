import numpy as np
import pandas as pd
import pytest
from taxi_ml.contracts import FEATURE_COLUMNS


@pytest.mark.integration
def test_shifted_window_triggers_and_completes_retraining(tmp_path, monkeypatch):
    from taxi_ml import model, monitor, worker

    reference = pd.DataFrame(
        {column: np.tile([0.0, 1.0], 50) for column in FEATURE_COLUMNS}
    )
    reference["long_trip"] = np.tile([0, 1], 50)
    current = pd.DataFrame(
        {column: np.arange(100.0, 120.0) for column in FEATURE_COLUMNS}
    )
    current["long_trip"] = np.tile([0, 1], 10)

    clean_path = tmp_path / "clean.parquet"
    log_path = tmp_path / "inference.jsonl"
    retrain_flag = tmp_path / "shared/retrain.request"
    reports_path = tmp_path / "reports"
    model_path = tmp_path / "artifacts/model.joblib"
    metrics_path = tmp_path / "artifacts/metrics.json"
    mlruns_path = tmp_path / "mlruns"
    reference.to_parquet(clean_path)
    current.to_json(log_path, orient="records", lines=True)

    monkeypatch.setattr(monitor, "CLEAN_PATH", clean_path)
    monkeypatch.setattr(monitor, "LOG_PATH", log_path)
    monkeypatch.setattr(monitor, "RETRAIN_FLAG", retrain_flag)
    monkeypatch.setattr(monitor, "REPORTS", reports_path)
    monkeypatch.setattr(worker, "CLEAN_PATH", clean_path)
    monkeypatch.setattr(worker, "MODEL_PATH", model_path)
    monkeypatch.setattr(worker, "RETRAIN_FLAG", retrain_flag)
    monkeypatch.setattr(model, "METRICS_PATH", metrics_path)
    monkeypatch.setenv("DRIFT_MIN_SAMPLES", "20")
    monkeypatch.setenv("DRIFT_THRESHOLD", "0.2")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", mlruns_path.as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "ci-drift")

    assert monitor.monitor_once() is True
    assert retrain_flag.exists()
    assert (reports_path / "drift-latest.html").exists()

    assert worker.retrain_if_requested() is True
    assert not retrain_flag.exists()
    assert model_path.exists()
    assert metrics_path.exists()
    assert not worker.retrain_if_requested()
