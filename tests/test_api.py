import json

from fastapi.testclient import TestClient
from taxi_ml import api
from taxi_ml.api import app

client = TestClient(app)


def valid_request() -> dict[str, int | float]:
    return {
        "trip_distance": 2,
        "passenger_count": 1,
        "pickup_hour": 8,
        "fare_amount": 10,
        "total_amount": 12,
        "pickup_location_id": 10,
        "dropoff_location_id": 20,
    }


def test_predict_validates_request_ranges():
    response = client.post("/predict", json={**valid_request(), "pickup_hour": 99})
    assert response.status_code == 422


def test_predict_returns_integer_class_and_logs_actual_label(monkeypatch, tmp_path):
    class FakeModel:
        def predict_proba(self, features):
            return [[0.2, 0.8]]

    log_path = tmp_path / "inference.jsonl"
    monkeypatch.setattr(api, "LOG_PATH", log_path)
    monkeypatch.setattr(api, "_get_model", lambda: FakeModel())
    response = client.post(
        "/predict",
        json={**valid_request(), "actual_duration_minutes": 40},
    )

    assert response.status_code == 200
    result = response.json()
    assert type(result["long_trip"]) is int
    assert result == {"long_trip": 1, "probability": 0.8, "is_long_trip": True}
    logged = json.loads(log_path.read_text())
    assert logged["actual_long_trip"] == 1
