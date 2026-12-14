import json
import logging
import threading
from datetime import datetime, timezone
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from taxi_ml.contracts import FEATURE_COLUMNS
from taxi_ml.paths import LOG_PATH, MODEL_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
app = FastAPI(title="NYC Taxi Long-Trip Inference", version="1.0.0")
REQUESTS = Counter("inference_requests_total", "Inference requests", ["prediction"])
LATENCY = Histogram("inference_request_seconds", "Inference latency")
_log_lock = threading.Lock()


class TripFeatures(BaseModel):
    trip_distance: float = Field(..., gt=0, le=100)
    passenger_count: int = Field(..., ge=0, le=6)
    pickup_hour: int = Field(..., ge=0, le=23)
    fare_amount: float = Field(..., ge=0, le=500)
    total_amount: float = Field(..., ge=0, le=600)
    pickup_location_id: int = Field(..., ge=1, le=265)
    dropoff_location_id: int = Field(..., ge=1, le=265)
    actual_duration_minutes: float | None = Field(None, gt=0, le=180)


class TripPrediction(BaseModel):
    long_trip: int
    probability: float
    is_long_trip: bool


@lru_cache(maxsize=1)
def _cached_model(mtime: float):
    return joblib.load(MODEL_PATH)


def _get_model():
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model is not ready")
    return _cached_model(MODEL_PATH.stat().st_mtime)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok" if MODEL_PATH.exists() else "model_not_ready"}


@app.post("/predict", response_model=TripPrediction)
def predict(trip: TripFeatures) -> TripPrediction:
    with LATENCY.time():
        values = trip.dict()
        actual_duration = values.pop("actual_duration_minutes")
        features = pd.DataFrame([{name: values[name] for name in FEATURE_COLUMNS}])
        model = _get_model()
        probability = float(model.predict_proba(features)[0][1])
        prediction = int(probability >= 0.5)
        result = TripPrediction(
            long_trip=prediction,
            probability=probability,
            is_long_trip=bool(prediction),
        )
        record = {
            **values,
            **result.dict(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if actual_duration is not None:
            record["actual_duration_minutes"] = actual_duration
            record["actual_long_trip"] = int(actual_duration > 30)
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _log_lock, LOG_PATH.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        REQUESTS.labels(prediction=str(prediction)).inc()
        logger.info("inference completed: predicted_long_trip=%s", prediction)
        return result


app.mount("/metrics", make_asgi_app())
