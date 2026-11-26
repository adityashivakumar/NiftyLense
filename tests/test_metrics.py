import pytest

from src.metrics import directional_accuracy, mae, mape, rmse


def test_error_metrics_match_known_values():
    actual = [1, 2, 4]
    predicted = [2, 2, 2]
    assert mae(actual, predicted) == pytest.approx(1)
    assert rmse(actual, predicted) == pytest.approx((5 / 3) ** 0.5)
    assert mape(actual, predicted) == pytest.approx((100 + 0 + 50) / 3)


def test_mape_ignores_zero_actuals_and_direction_uses_prior_close():
    assert mape([0, 10], [50, 11]) == pytest.approx(10)
    assert directional_accuracy([11, 8], [12, 9], previous=[10, 10]) == 1


def test_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError):
        mae([1], [1, 2])
