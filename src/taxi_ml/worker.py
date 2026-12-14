import logging
import time

import pandas as pd

from taxi_ml.model import train_baseline
from taxi_ml.paths import CLEAN_PATH, MODEL_PATH, RETRAIN_FLAG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def retrain_if_requested() -> bool:
    if not RETRAIN_FLAG.exists():
        return False
    reason = RETRAIN_FLAG.read_text().strip()
    logger.warning("Starting continuous training: %s", reason)
    metrics = train_baseline(pd.read_parquet(CLEAN_PATH), model_path=MODEL_PATH)
    RETRAIN_FLAG.unlink()
    logger.info("Continuous training completed: %s", metrics)
    return True


def main() -> None:
    while True:
        retrain_if_requested()
        time.sleep(5)


if __name__ == "__main__":
    main()
