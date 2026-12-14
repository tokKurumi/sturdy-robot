import json
import os
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests
import yaml

from taxi_ml.contracts import CLEAN_COLUMNS, validate_clean, validate_raw
from taxi_ml.paths import CLEAN_PATH, RAW_PATH, REPORTS

DATA_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet"
SOURCE_COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "PULocationID",
    "DOLocationID",
    "fare_amount",
    "total_amount",
]


def _data_params() -> dict:
    params_path = Path(__file__).resolve().parents[2] / "params.yaml"
    return yaml.safe_load(params_path.read_text())["data"]


def download_raw(force: bool = False) -> Path:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RAW_PATH.exists() and not force:
        return RAW_PATH
    url = os.getenv("DATA_URL", _data_params().get("url", DATA_URL))
    temp_path = RAW_PATH.with_suffix(".parquet.part")
    response = requests.get(url, stream=True, timeout=(15, 120))
    response.raise_for_status()
    with temp_path.open("wb") as target:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                target.write(chunk)
    temp_path.replace(RAW_PATH)
    return RAW_PATH


def load_raw_sample(path: Path | None = None, max_rows: int | None = None) -> pd.DataFrame:
    source = path or RAW_PATH
    row_limit = max_rows or int(os.getenv("DATA_MAX_ROWS", _data_params()["max_rows"]))
    parquet = pq.ParquetFile(source)
    available = set(parquet.schema.names)
    missing = set(SOURCE_COLUMNS) - available
    if missing:
        raise ValueError(f"NYC Taxi parquet is missing required columns: {sorted(missing)}")
    batches = []
    count = 0
    for batch in parquet.iter_batches(batch_size=min(50_000, row_limit), columns=SOURCE_COLUMNS):
        batches.append(batch.to_pandas())
        count += batch.num_rows
        if count >= row_limit:
            break
    if not batches:
        raise ValueError(f"No rows found in {source}")
    raw = pd.concat(batches, ignore_index=True).head(row_limit)
    validate_raw(raw)
    return raw


def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    validate_raw(raw)
    frame = raw.copy()
    frame["tpep_pickup_datetime"] = pd.to_datetime(
        frame["tpep_pickup_datetime"], errors="coerce"
    )
    frame["tpep_dropoff_datetime"] = pd.to_datetime(
        frame["tpep_dropoff_datetime"], errors="coerce"
    )
    frame["duration_minutes"] = (
        frame["tpep_dropoff_datetime"] - frame["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    frame["pickup_hour"] = frame["tpep_pickup_datetime"].dt.hour
    frame = frame.rename(
        columns={
            "PULocationID": "pickup_location_id",
            "DOLocationID": "dropoff_location_id",
        }
    )
    frame = frame.loc[
        frame["duration_minutes"].between(1, 180)
        & frame["trip_distance"].between(0.1, 100)
        & frame["passenger_count"].between(0, 6)
        & frame["fare_amount"].between(0, 500)
        & frame["total_amount"].between(0, 600)
        & frame["pickup_hour"].notna()
        & frame["pickup_location_id"].between(1, 265)
        & frame["dropoff_location_id"].between(1, 265)
    ].copy()
    frame["long_trip"] = (frame["duration_minutes"] > 30).astype("int8")
    clean = frame.loc[:, CLEAN_COLUMNS].reset_index(drop=True)
    validate_clean(clean)
    return clean


def prepare_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_raw_sample()
    clean = preprocess(raw)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(CLEAN_PATH, index=False)
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(clean)),
        "removed_rows": int(len(raw) - len(clean)),
        "long_trip_share": float(clean["long_trip"].mean()),
    }
    (REPORTS / "data-summary.json").write_text(json.dumps(summary, indent=2))
    _write_quality_explanation(raw, clean, summary)
    from taxi_ml.contracts import write_evidently_quality_reports

    write_evidently_quality_reports(raw, clean)
    return raw, clean


def _write_quality_explanation(
    raw: pd.DataFrame, clean: pd.DataFrame, summary: dict[str, int | float]
) -> None:
    pickup = pd.to_datetime(raw["tpep_pickup_datetime"], errors="coerce")
    dropoff = pd.to_datetime(raw["tpep_dropoff_datetime"], errors="coerce")
    duration = (dropoff - pickup).dt.total_seconds() / 60
    checks = {
        "invalid duration (not in 1-180 min)": int((~duration.between(1, 180)).sum()),
        "invalid distance (not in 0.1-100 mi)": int(
            (~pd.to_numeric(raw["trip_distance"], errors="coerce").between(0.1, 100)).sum()
        ),
        "missing passenger count": int(raw["passenger_count"].isna().sum()),
        "invalid fare (not in $0-500)": int(
            (~pd.to_numeric(raw["fare_amount"], errors="coerce").between(0, 500)).sum()
        ),
    }
    lines = [
        "# Data quality validation",
        "",
        "Evidently `DataQualityPreset` profiles both source and cleaned samples. Pandera "
        "enforces the strict cleaned-data schema; any invalid value blocks the pipeline.",
        "",
        f"- Raw sample: {summary['raw_rows']:,} rows.",
        f"- Clean sample: {summary['clean_rows']:,} rows; removed: {summary['removed_rows']:,}.",
        "- Raw checks (a row may violate more than one check):",
        *[f"  - {name}: {count:,}" for name, count in checks.items()],
        "- Clean contract: **passed**.",
        f"- Long-trip share (>30 minutes): {summary['long_trip_share']:.2%}.",
        "",
        "The raw report is diagnostic: source anomalies are expected and are removed by "
        "the preprocessing rules. The cleaned report should show no missing values or "
        "out-of-range values in the contracted model columns.",
    ]
    (REPORTS / "data-quality.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__" and sys.argv[1:] == ["download"]:
    print(download_raw())
