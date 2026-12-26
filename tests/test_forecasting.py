"""Forecasts on series where the right answer is known."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from supplyline.solvers import forecasting as fc
from supplyline.types import FloatArray

METHODS = list(fc.METHODS)


def one(method: str, history: FloatArray, horizon: int) -> FloatArray:
    """Forecast a single product and return a flat list of days."""
    return fc.forecast(method, history, horizon)[:, 0]


WEEK = np.array([80.0, 85, 90, 100, 120, 130, 95])


@pytest.mark.parametrize("method", METHODS)
def test_flat_line_stays_flat(method: str) -> None:
    assert one(method, np.full(120, 50.0), 14) == pytest.approx(np.full(14, 50.0), rel=0.02)


@pytest.mark.parametrize("method", METHODS)
def test_shape_and_sign(method: str) -> None:
    history = np.random.default_rng(1).poisson(3, 100).astype(float)
    for horizon in (1, 7, 30):
        out = one(method, history, horizon)
        assert out.shape == (horizon,)
        assert (out >= 0).all()
        assert np.isfinite(out).all()


@pytest.mark.parametrize("method", METHODS)
def test_all_zero_history(method: str) -> None:
    assert one(method, np.zeros(90), 7) == pytest.approx(np.zeros(7), abs=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_short_history_still_answers(method: str) -> None:
    for length in (1, 5, 15):
        assert np.isfinite(one(method, np.full(length, 10.0), 5)).all()


def test_moving_average_is_the_plain_mean() -> None:
    history = np.arange(60.0)
    assert fc.moving_average(history, 3, window=10)[:, 0] == pytest.approx([54.5] * 3)


def test_smoothing_by_hand() -> None:
    # The level starts at the mean, 13.33. With alpha 0.5: 11.67, 15.83, 12.92.
    out = fc.exponential_smoothing(np.array([10.0, 20.0, 10.0]), 1, alpha=0.5)
    assert out[0, 0] == pytest.approx(12.91667)


def test_smoothing_with_alpha_one_repeats_the_last_day() -> None:
    assert fc.exponential_smoothing(np.array([3.0, 9.0, 4.0]), 2, alpha=1.0)[:, 0] == pytest.approx(
        [4, 4]
    )


@pytest.mark.parametrize("method", ["holt", "boost"])
def test_weekly_rhythm_is_found(method: str) -> None:
    history: FloatArray = np.tile(WEEK, 20)
    assert one(method, history, 14) == pytest.approx(np.tile(WEEK, 2), rel=0.06)


def test_holt_winters_follows_a_trend() -> None:
    days = np.arange(210)
    out = fc.holt_winters(100 + 0.5 * days, 14)[:, 0]
    assert out == pytest.approx(100 + 0.5 * np.arange(210, 224), rel=0.05)


def test_seasonal_method_beats_the_average_on_seasonal_data() -> None:
    noise = np.random.default_rng(3).normal(0, 3, 210)
    scores = {s.method: s.mape for s in fc.compare(np.tile(WEEK, 30) + noise)}
    assert scores["holt"] < scores["average"]
    assert scores["boost"] < scores["average"]


def test_compare_lists_the_best_first() -> None:
    scores = fc.compare(np.random.default_rng(3).poisson(40, 150).astype(float))
    assert [s.mape for s in scores] == sorted(s.mape for s in scores)
    assert {s.method for s in scores} == set(METHODS)


def test_mape_and_bias_by_hand() -> None:
    actual, guess = np.array([100.0, 200.0]), np.array([110.0, 180.0])
    assert fc.mape(actual, guess) == pytest.approx(0.10)
    assert fc.bias(actual, guess) == pytest.approx(-10 / 300)


@given(st.floats(1, 1e5))
def test_perfect_guess_scores_zero(level: float) -> None:
    data = np.full(20, level)
    assert fc.mape(data, data) == 0
    assert fc.bias(data, data) == 0


def test_backtest_never_peeks() -> None:
    # The series jumps in the last 14 days. A fair test must be surprised by it.
    history = np.concatenate([np.full(100, 10.0), np.full(14, 100.0)])
    assert fc.backtest(history, "average", horizon=14, folds=1).mape > 0.5


def test_boosted_trees_learn_a_step() -> None:
    x = np.linspace(0, 1, 300)[:, None]
    y = np.where(x[:, 0] > 0.5, 10.0, 2.0)
    model = fc.BoostedTrees().fit(x, y)
    assert model.predict(np.array([[0.1], [0.9]])) == pytest.approx([2, 10], abs=0.3)


def test_methods_have_names_and_help() -> None:
    assert set(fc.METHOD_NAMES) == set(fc.METHOD_HELP) == set(METHODS)


@pytest.mark.parametrize("method", METHODS)
def test_many_products_at_once(method: str) -> None:
    history = np.random.default_rng(4).poisson((5, 50, 500), (120, 3)).astype(float)
    whole = fc.forecast(method, history, 7)
    assert whole.shape == (7, 3)
    assert (np.diff(whole.mean(axis=0)) > 0).all()
