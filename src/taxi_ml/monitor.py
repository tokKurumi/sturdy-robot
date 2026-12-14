import json
import logging
import os
import time

import numpy as np
import pandas as pd
from prometheus_client import Gauge, start_http_server

from taxi_ml.contracts import FEATURE_COLUMNS
from taxi_ml.paths import CLEAN_PATH, LOG_PATH, METRICS_PATH, REPORTS, RETRAIN_FLAG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
DRIFT_SCORE = Gauge("data_drift_score", "Maximum population stability index in recent requests")
DRIFT_ALERT = Gauge("data_drift_alert", "Whether drift exceeded the configured threshold")
WINDOW_SIZE = Gauge("drift_window_samples", "Number of requests in current drift window")
LABELED_ACCURACY = Gauge("labeled_window_accuracy", "Accuracy on requests with known outcomes")


def population_stability_index(reference: pd.Series, current: pd.Series) -> float:
    reference = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    current = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if not len(reference) or not len(current):
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    if len(edges) < 3:
        edges = np.linspace(reference.min() - 0.5, reference.max() + 0.5, 11)
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_share = np.histogram(current, bins=edges)[0] / len(current)
    ref_share = np.clip(ref_share, 1e-6, None)
    cur_share = np.clip(cur_share, 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def evaluate_window(reference: pd.DataFrame, current: pd.DataFrame) -> tuple[float, float | None]:
    scores = [
        population_stability_index(reference[column], current[column])
        for column in FEATURE_COLUMNS
    ]
    labeled_accuracy = None
    if "actual_long_trip" in current and current["actual_long_trip"].notna().any():
        labeled = current.dropna(subset=["actual_long_trip"])
        labeled_accuracy = float(
            (labeled["long_trip"].astype(int) == labeled["actual_long_trip"].astype(int)).mean()
        )
    return max(scores, default=0.0), labeled_accuracy


def write_evidently_drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> None:
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    REPORTS.mkdir(parents=True, exist_ok=True)
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference[FEATURE_COLUMNS], current_data=current[FEATURE_COLUMNS])
    report.save_html(str(REPORTS / "drift-latest.html"))


def monitor_once(was_alerting: bool = False) -> bool:
    if not LOG_PATH.exists():
        return was_alerting
    current = pd.read_json(LOG_PATH, lines=True).tail(500)
    if len(current) < int(os.getenv("DRIFT_MIN_SAMPLES", "20")):
        WINDOW_SIZE.set(len(current))
        return was_alerting
    reference = pd.read_parquet(CLEAN_PATH)
    score, accuracy = evaluate_window(reference, current)
    threshold = float(os.getenv("DRIFT_THRESHOLD", "0.2"))
    drift = score >= threshold
    DRIFT_SCORE.set(score)
    DRIFT_ALERT.set(int(drift))
    WINDOW_SIZE.set(len(current))
    if accuracy is not None:
        LABELED_ACCURACY.set(accuracy)
        baseline = (
            json.loads(METRICS_PATH.read_text())["accuracy"] if METRICS_PATH.exists() else 0.0
        )
        drift = drift or accuracy < baseline - 0.15
        DRIFT_ALERT.set(int(drift))
    write_evidently_drift_report(reference, current)
    if drift and not was_alerting:
        RETRAIN_FLAG.parent.mkdir(parents=True, exist_ok=True)
        RETRAIN_FLAG.write_text(f"Drift score {score:.4f} exceeded threshold {threshold:.4f}\n")
        logger.warning("Drift alert raised (PSI %.4f); retraining requested", score)
    elif not drift and was_alerting:
        logger.info("Drift returned below threshold")
    return drift


def main() -> None:
    start_http_server(8001, addr="0.0.0.0")
    interval = int(os.getenv("DRIFT_INTERVAL_SECONDS", "30"))
    was_alerting = False
    while True:
        try:
            was_alerting = monitor_once(was_alerting)
        except (OSError, ValueError, KeyError) as error:
            logger.exception("Drift evaluation failed: %s", error)
        time.sleep(interval)


if __name__ == "__main__":
    main()
