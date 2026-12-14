import pandas as pd
import pytest
from pandera.errors import SchemaErrors
from taxi_ml.contracts import CLEAN_COLUMNS, FEATURE_COLUMNS, validate_clean, validate_raw
from taxi_ml.data import preprocess


def valid_raw(rows: int = 8) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.date_range("2023-01-01", periods=rows, freq="h"),
            "tpep_dropoff_datetime": pd.date_range("2023-01-01 00:20", periods=rows, freq="h"),
            "passenger_count": [1] * rows,
            "trip_distance": [2.0] * rows,
            "PULocationID": [10] * rows,
            "DOLocationID": [20] * rows,
            "fare_amount": [12.0] * rows,
            "total_amount": [15.0] * rows,
        }
    )


def test_preprocess_builds_contract_valid_features_and_label():
    raw = valid_raw()
    raw.loc[1, "tpep_dropoff_datetime"] = raw.loc[1, "tpep_pickup_datetime"] + pd.Timedelta(
        minutes=40
    )
    clean = preprocess(raw)
    assert list(clean.columns) == CLEAN_COLUMNS
    assert set(clean["long_trip"]) == {0, 1}
    assert list(clean[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
    validate_clean(clean)


def test_raw_contract_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        validate_raw(pd.DataFrame({"trip_distance": [1.0]}))


def test_clean_contract_rejects_out_of_range_values():
    clean = preprocess(valid_raw())
    clean.loc[0, "pickup_hour"] = 25
    with pytest.raises(SchemaErrors):
        validate_clean(clean)
