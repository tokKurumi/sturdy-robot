import pandas as pd
from taxi_ml.contracts import FEATURE_COLUMNS
from taxi_ml.monitor import evaluate_window, population_stability_index


def test_psi_is_low_for_similar_distributions_and_high_for_shift():
    reference = pd.Series(range(1000))
    similar = pd.Series(range(1000))
    shifted = pd.Series(range(10_000, 11_000))
    assert population_stability_index(reference, similar) == 0
    assert population_stability_index(reference, shifted) > 0.2


def test_labeled_requests_produce_accuracy():
    reference = pd.DataFrame({column: [0, 1, 0, 1] for column in FEATURE_COLUMNS})
    current = pd.DataFrame(
        {
            **{column: [0, 1] for column in FEATURE_COLUMNS},
            "long_trip": [0, 1],
            "actual_long_trip": [0, 0],
        }
    )
    score, accuracy = evaluate_window(reference, current)
    assert score == 0
    assert accuracy == 0.5
