"""Truck routes: full trucks, open doors, and solvers that beat the quick rule."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from supplyline.solvers import routing
from tests.helpers import vrp

seeds = st.integers(0, 100_000)


@given(seeds, st.integers(1, 30))
def test_nearest_follows_every_rule(seed: int, stops: int) -> None:
    p = vrp(seed, stops)
    assert routing.problems_with(p, routing.solve_nearest(p).routes) == []


@given(seeds, st.integers(2, 25))
def test_two_opt_is_valid_and_never_worse(seed: int, stops: int) -> None:
    p = vrp(seed, stops)
    quick = routing.solve_nearest(p)
    better = routing.solve_two_opt(p)
    assert routing.problems_with(p, better.routes) == []
    assert better.cost <= quick.cost + 1e-6


@settings(max_examples=8)
@given(seeds, st.integers(2, 18))
def test_ortools_is_valid_and_never_worse(seed: int, stops: int) -> None:
    p = vrp(seed, stops)
    best = routing.solve_ortools(p, 1.0, solution_limit=60)
    assert routing.problems_with(p, best.routes) == []
    assert best.cost <= routing.solve_nearest(p).cost + 0.01
    assert best.cost <= routing.solve_two_opt(p).cost + 0.01
    assert best.cost >= routing.lower_bound(p) - 0.01


@pytest.mark.parametrize("seed", range(4))
def test_ortools_finds_the_true_best_of_a_tiny_puzzle(seed: int) -> None:
    p = vrp(seed, 5)
    low = min(
        routing.total_cost(p, routes)
        for order in itertools.permutations(range(1, 6))
        for cut in range(16)
        for routes in [split(list(order), cut)]
        if not routing.problems_with(p, routes)
    )
    assert routing.solve_ortools(p, 1.0).cost == pytest.approx(low, rel=1e-3)


def split(order: list[int], cut: int) -> list[list[int]]:
    routes = [[order[0]]]
    for k, stop in enumerate(order[1:]):
        if cut >> k & 1:
            routes.append([stop])
        else:
            routes[-1].append(stop)
    return routes


def test_cost_by_hand() -> None:
    p = vrp(1, 2)
    p.cost = np.array([[0, 10, 20], [10, 0, 5], [20, 5, 0]], dtype=float)
    assert routing.route_cost(p, [1, 2]) == 95 + 35
    assert routing.total_cost(p, [[1], [2]]) == 2 * 95 + 60


def test_overfull_truck_is_reported() -> None:
    p = vrp(1, 3)
    p.demand = np.array([0, 0.6, 0.6, 0.1])
    assert any("too full" in t for t in routing.problems_with(p, [[1, 2], [3]]))


def test_late_truck_is_reported() -> None:
    p = vrp(1, 2)
    p.windows = np.array([[0, 24], [8, 8.01], [8, 20]], dtype=float)
    p.hours = np.full((3, 3), 2.0)
    assert not routing.route_ok(p, [1])
    assert any("stops taking" in t for t in routing.problems_with(p, [[1], [2]]))


@pytest.mark.parametrize("routes", [[[1]], [[1, 2], [2]], [[1, 2, 3]]])
def test_missing_or_double_stops_are_reported(routes: list[list[int]]) -> None:
    assert any("exactly once" in t for t in routing.problems_with(vrp(1, 2, 24), routes))


def test_impossible_stop_is_an_error() -> None:
    p = vrp(1, 2)
    p.demand = np.array([0, 1.5, 0.1])
    with pytest.raises(ValueError, match="Stop 1"):
        routing.solve_nearest(p)


def test_early_truck_waits_for_the_door() -> None:
    p = vrp(1, 1)
    p.windows = np.array([[0, 24], [20, 22]], dtype=float)
    assert routing.route_ok(p, [1])


@pytest.mark.parametrize("solve", [routing.solve_nearest, routing.solve_two_opt])
def test_report_card(solve: object) -> None:
    info = solve(vrp(3, 10)).info  # type: ignore[operator]
    assert info.objective > 0
    assert info.why
    assert info.gap is not None
    assert 0 <= info.gap < 1
    assert info.seconds >= 0
