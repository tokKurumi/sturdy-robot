import os
from pathlib import Path

ROOT = Path(os.getenv("WORKSPACE", Path(__file__).resolve().parents[2]))
RAW_PATH = ROOT / "data/raw/yellow_tripdata_2023-01.parquet"
CLEAN_PATH = ROOT / "data/processed/taxi.parquet"
MODEL_PATH = ROOT / "artifacts/model.joblib"
METRICS_PATH = ROOT / "artifacts/metrics.json"
REPORTS = ROOT / "reports"
LOG_PATH = Path(os.getenv("LOG_FILE", ROOT / "logs/inference.jsonl"))
RETRAIN_FLAG = ROOT / "shared/retrain.request"
