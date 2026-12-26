"""Warehouse sites: both solver engines, brute force and the quick rule agree on who is best."""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from supplyline.solvers import echelon, facility, stochastic
from supplyline.solvers.engines import available
from supplyline.solvers.result import SolveInfo, distance_from_best
from tests.helpers import facility as puzzle

needs_spare = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="the spare solver, PuLP 4, needs Python 3.12"
)
seeds = st.integers(0, 100_000)


@settings(max_examples=12)
@given(seeds)
def test_solver_is_feasible_and_never_worse(seed: int) -> None:
    p = puzzle(seed)
    best, quick = facility.solve_facility(p), facility.solve_greedy(p)
    assert facility.is_feasible(p, best.open_sites, best.assign)
    assert facility.is_feasible(p, quick.open_sites, quick.assign)
    assert best.objective <= quick.objective * 1.0002
    assert best.objective == pytest.approx(facility.plan_cost(p, best.open_sites, best.assign))


@needs_spare
@pytest.mark.parametrize("seed", range(4))
def test_both_engines_agree(seed: int) -> None:
    p = puzzle(seed)
    engines = [facility.solve_facility(p, engine=e) for e in ("ortools", "pulp")]
    assert engines[0].objective == pytest.approx(engines[1].objective, rel=3e-4)


@pytest.mark.parametrize("seed", range(3))
def test_matches_brute_force(seed: int) -> None:
    p = puzzle(seed, sites=3, towns=6)
    low = min(
        facility.plan_cost(p, opened, np.array(assign))
        for r in range(4)
        for opened in map(list, itertools.combinations(range(3), r))
        for assign in itertools.product([-1, *opened], repeat=6)
        if facility.is_feasible(p, opened, np.array(assign))
    )
    assert facility.solve_facility(p).objective == pytest.approx(low, rel=2e-4)


def test_forced_sites_are_used() -> None:
    p = puzzle(2)
    free = facility.solve_facility(p)
    forced = facility.solve_facility(p, forced=[4])
    assert forced.open_sites == [4]
    assert forced.objective >= free.objective * 0.9998


def test_dear_buildings_mean_fewer_sites() -> None:
    p = puzzle(3)
    many = facility.solve_facility(p)
    p.fixed = p.fixed * 20
    assert len(facility.solve_facility(p).open_sites) <= len(many.open_sites)


def test_no_sites_means_nobody_is_served() -> None:
    p = puzzle(3)
    assert (facility.assign_greedy(p, []) == facility.UNSERVED).all()
    assert facility.plan_cost(p, [], facility.assign_greedy(p, [])) == pytest.approx(
        p.skip_cost.sum()
    )


def test_overloaded_plan_is_not_feasible() -> None:
    p = puzzle(3)
    assert not facility.is_feasible(p, [0], np.zeros(12, dtype=np.int64))
    assert not facility.is_feasible(p, [1], np.array([0, *[-1] * 11]))


def test_wrong_table_size_is_refused() -> None:
    p = puzzle(3)
    with pytest.raises(ValueError, match="size"):
        facility.FacilityProblem([0], p.fixed, p.capacity, p.demand, p.cost, p.skip_cost)


def test_answer_explains_itself() -> None:
    answer = facility.solve_facility(puzzle(1))
    assert answer.info.why
    assert answer.info.gap is not None
    assert answer.info.gap <= 1e-3
    assert "0%" in answer.info.gap_text()


@needs_spare
def test_every_engine_is_installed() -> None:
    assert all(available().values())


@settings(max_examples=6)
@given(seeds)
def test_planning_for_many_futures(seed: int) -> None:
    p = puzzle(seed, sites=4, towns=8)
    plan = stochastic.solve_stochastic(p, stochastic.demand_futures(seed, 8), 10)
    slack = 1e-3 * plan.expected_cost
    assert plan.perfect_cost <= plan.expected_cost + slack
    assert plan.expected_cost <= plan.average_plan_cost + slack
    assert plan.value_of_planning >= -slack
    assert plan.value_of_knowing >= -slack


def test_futures_are_fair() -> None:
    futures = stochastic.demand_futures(1, 10)
    assert sum(f.chance for f in futures) == pytest.approx(1)
    assert all((f.factor > 0).all() for f in futures)
    assert len(futures) >= 3


def two_levels(store_hold: float = 0.1) -> echelon.EchelonProblem:
    return echelon.EchelonProblem(6, np.full(8, 1.0), np.full(8, 20.0), 0.05, store_hold)


def test_shared_stock_is_never_dearer() -> None:
    plan = echelon.solve_echelon(two_levels())
    assert plan.cost <= plan.separate_cost + 1e-9
    assert plan.cost == pytest.approx(min(c for _, c in plan.curve))


def test_dear_store_shelves_push_stock_back() -> None:
    cheap, dear = (echelon.solve_echelon(two_levels(h)) for h in (0.051, 2.0))
    assert dear.store_stock.sum() <= cheap.store_stock.sum()
    assert dear.warehouse_stock >= cheap.warehouse_stock


def test_longer_promise_moves_stock_to_stores() -> None:
    near = echelon.stock_for_promise(two_levels(), 0)
    far = echelon.stock_for_promise(two_levels(), 5)
    assert far[0] < near[0]
    assert far[1].sum() > near[1].sum()


@pytest.mark.parametrize(
    ("objective", "bound", "proven", "gap"),
    [(100, 90, False, 0.1), (100, 100, False, 0), (100, None, True, 0), (100, None, False, None)],
)
def test_gap(objective: float, bound: float | None, proven: bool, gap: float | None) -> None:
    info = SolveInfo("t", "e", objective, bound=bound, proven=proven)
    assert info.gap == (pytest.approx(gap) if gap is not None else None)
    assert info.gap_text()


def test_distance_from_best() -> None:
    assert distance_from_best(110, 100) == pytest.approx(0.1)
    assert distance_from_best(90, 100, maximize=True) == pytest.approx(0.1)
    assert distance_from_best(99, 100) == 0
