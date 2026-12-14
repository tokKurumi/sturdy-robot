import pandas as pd
from pandera import Check, Column, DataFrameSchema

RAW_COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "PULocationID",
    "DOLocationID",
    "fare_amount",
    "total_amount",
]
FEATURE_COLUMNS = [
    "trip_distance",
    "passenger_count",
    "pickup_hour",
    "fare_amount",
    "total_amount",
    "pickup_location_id",
    "dropoff_location_id",
]
CLEAN_COLUMNS = FEATURE_COLUMNS + ["duration_minutes", "long_trip"]

_CLEAN_SCHEMA = DataFrameSchema(
    {
        "trip_distance": Column(float, Check.in_range(0.1, 100), nullable=False, coerce=True),
        "passenger_count": Column(float, Check.in_range(0, 6), nullable=False, coerce=True),
        "pickup_hour": Column(float, Check.in_range(0, 23), nullable=False, coerce=True),
        "fare_amount": Column(float, Check.in_range(0, 500), nullable=False, coerce=True),
        "total_amount": Column(float, Check.in_range(0, 600), nullable=False, coerce=True),
        "pickup_location_id": Column(float, Check.in_range(1, 265), nullable=False, coerce=True),
        "dropoff_location_id": Column(float, Check.in_range(1, 265), nullable=False, coerce=True),
        "duration_minutes": Column(float, Check.in_range(1, 180), nullable=False, coerce=True),
        "long_trip": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
    },
    strict=True,
    ordered=True,
)


def validate_raw(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(RAW_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Raw data contract failed; missing columns: {missing}")
    if frame.empty:
        raise ValueError("Raw data contract failed; dataset is empty")
    return frame


def validate_clean(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Clean data contract failed; dataset is empty")
    return _CLEAN_SCHEMA.validate(frame, lazy=True)


def write_evidently_quality_reports(raw: pd.DataFrame, clean: pd.DataFrame) -> None:
    from evidently.metric_preset import DataQualityPreset
    from evidently.report import Report

    from taxi_ml.paths import REPORTS

    REPORTS.mkdir(parents=True, exist_ok=True)
    for name, frame in (("raw-data-quality", raw), ("clean-data-quality", clean)):
        report = Report(metrics=[DataQualityPreset()])
        report.run(reference_data=frame, current_data=frame)
        report.save_html(str(REPORTS / f"{name}.html"))
