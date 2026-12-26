"""Waiting lines against textbook values and a tiny simulation."""

from __future__ import annotations

import heapq
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from supplyline.solvers.queueing import doors_needed, mmc


def test_one_door_example() -> None:
    q = mmc(2, 3, 1)
    assert (q.rho, q.lq, q.l, q.wq, q.w, q.p0) == pytest.approx((2 / 3, 4 / 3, 2, 2 / 3, 1, 1 / 3))


def test_two_door_example() -> None:
    q = mmc(2, 3 / 2, 2)
    assert (q.p0, q.p_wait, q.lq) == pytest.approx((0.2, 0.5333333, 1.0666667))


def test_three_door_example() -> None:
    # a = 2 Erlangs on 3 servers: Erlang C is 4/9.
    q = mmc(2, 1, 3)
    assert (q.p_wait, q.lq, q.p0) == pytest.approx((4 / 9, 8 / 9, 1 / 9))


@given(st.floats(0.1, 50), st.floats(0.1, 10), st.integers(1, 40))
def test_littles_law(arrivals: float, rate: float, doors: int) -> None:
    q = mmc(arrivals, rate, doors)
    if q.stable:
        assert q.lq == pytest.approx(arrivals * q.wq)
        assert q.l == pytest.approx(arrivals * q.w)
        assert 0 <= q.p_wait <= 1
        assert 0 < q.p0 <= 1
    else:
        assert math.isinf(q.wq)


@given(st.floats(0.1, 20), st.integers(1, 20))
def test_one_more_door_never_hurts(arrivals: float, doors: int) -> None:
    assert mmc(arrivals, 1.5, doors + 1).wq <= mmc(arrivals, 1.5, doors).wq


@given(st.floats(0.1, 20), st.floats(0.2, 4), st.floats(0.01, 1))
def test_doors_needed_is_the_smallest_number(arrivals: float, rate: float, wait: float) -> None:
    doors = doors_needed(arrivals, rate, wait, 200)
    assert mmc(arrivals, rate, doors).wq <= wait
    if doors > 1:
        assert not mmc(arrivals, rate, doors - 1).wq <= wait


def test_empty_yard() -> None:
    q = mmc(0, 2, 3)
    assert (q.rho, q.wq, q.lq, q.p0) == pytest.approx((0, 0, 0, 1))


@pytest.mark.parametrize("bad", [(-1, 1, 1), (1, 0, 1), (1, 1, 0)])
def test_silly_input_is_refused(bad: tuple[float, float, int]) -> None:
    with pytest.raises(ValueError):
        mmc(*bad)


def test_formula_matches_a_simulation() -> None:
    rng = np.random.default_rng(5)
    clock, free, waits = 0.0, [0.0] * 3, []
    for gap, job in zip(rng.exponential(0.5, 200_000), rng.exponential(1.0, 200_000), strict=True):
        clock += gap
        start = max(clock, heapq.heappop(free))
        waits.append(start - clock)
        heapq.heappush(free, start + job)
    assert np.mean(waits) == pytest.approx(mmc(2, 1, 3).wq, rel=0.05)
