import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.evaluation import bootstrap_auc, calibration_error, interval, threshold_table


def test_calibration_error_on_known_cases():
    y = np.array([0, 0, 0, 1])
    assert calibration_error(y, np.full(4, 0.25)) == pytest.approx(0)
    assert calibration_error(y, np.full(4, 0.75)) == pytest.approx(0.5)
    # Two bins with gaps 0.1 (three people) and 0.2 (one person)
    assert calibration_error(y, np.array([0.1, 0.1, 0.1, 0.8])) == pytest.approx(0.125)


def test_bootstrap_interval_surrounds_the_score_and_repeats():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = y * 0.5 + rng.random(400)
    low, high = interval(bootstrap_auc(y, {"m": p}, n_rounds=200)["m"])
    assert low < roc_auc_score(y, p) < high
    assert (low, high) == interval(bootstrap_auc(y, {"m": p}, n_rounds=200)["m"])


def test_threshold_table():
    y = np.array([0, 0, 1, 0, 1])
    p = np.array([0.05, 0.10, 0.10, 0.40, 0.60])
    row = threshold_table(y, p, [0.15]).iloc[0]
    assert row["Approved"] == pytest.approx(3 / 5)
    assert row["Default rate among approved"] == pytest.approx(1 / 3)
    assert row["Defaulters approved"] == pytest.approx(1 / 2)
    assert row["Good borrowers declined"] == pytest.approx(1 / 3)
    assert row["Actual loss ($)"] == 10_000
    assert row["Expected loss ($)"] == pytest.approx(2_500)
