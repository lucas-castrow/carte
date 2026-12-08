import math

from carte.metrics import pocid, smape


def test_smape_zero_for_perfect_forecast():
    assert smape([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


def test_smape_bounded():
    value = smape([0.0, 1.0], [1.0, 0.0])
    assert 0.0 <= value <= 2.0


def test_pocid_perfect_and_inverse():
    assert pocid([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 100.0
    assert pocid([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == 0.0


def test_pocid_short_series_is_nan():
    assert math.isnan(pocid([1.0], [1.0]))
