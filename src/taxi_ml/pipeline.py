import sys

import pandas as pd

from taxi_ml.data import download_raw, prepare_data
from taxi_ml.eda import create_eda_report
from taxi_ml.model import train_baseline
from taxi_ml.paths import CLEAN_PATH


def run(mode: str) -> None:
    if mode == "bootstrap":
        download_raw()
        _, clean = prepare_data()
        create_eda_report(clean)
        print(f"Prepared {len(clean):,} valid taxi trips")
        print(train_baseline(clean))
    elif mode == "prepare":
        raw, clean = prepare_data()
        create_eda_report(clean)
        print(f"Raw rows: {len(raw):,}; clean rows: {len(clean):,}")
    elif mode == "train":
        print(train_baseline(pd.read_parquet(CLEAN_PATH)))
    else:
        raise ValueError(f"Unknown pipeline mode: {mode}")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "bootstrap")
