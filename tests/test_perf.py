"""Speed promises. Run these alone: pytest -m perf"""

from __future__ import annotations

import time

import numpy as np
import pytest

from supplyline.game import advisor
from supplyline.game.game import Game
from supplyline.game.scenarios import GameConfig
from supplyline.solvers import routing
from tests.helpers import small_game, vrp

pytestmark = pytest.mark.perf


def test_big_company_year_under_30_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    """80 cities, 6 warehouses, 204 trucks, 3 rivals, a full year with the solvers in charge."""
    monkeypatch.setattr(Game, "_match_fleet", lambda *_: None)  # keep every truck
    game = Game(
        GameConfig(seed=5, cities=80, rivals=["cheap", "fast", "optimizer"], cash=60_000_000)
    )
    for city in advisor.site_plan(game, "L").problem.sites[:12:2]:
        assert game.open_warehouse(city, "L").ok
    game.company.brand[:] = 1.0
    game.set_marketing(2)
    for w in game.company.warehouses:
        game.set_fleet(w.id, 34)
        w.route_every = 1
    for area in game.auto:
        game.auto[area] = "solver"
    start = time.perf_counter()
    game.advance(364)
    seconds = time.perf_counter() - start
    assert sum(w.fleet for w in game.company.warehouses) == 204
    assert len(game.company.warehouses) == 6
    assert game.day == 364
    assert seconds < 30, f"took {seconds:.1f} s"


def test_routing_150_stops_under_10_seconds() -> None:
    p = vrp(1, 150)
    start = time.perf_counter()
    best = routing.solve_ortools(p, 7)
    seconds = time.perf_counter() - start
    assert routing.problems_with(p, best.routes) == []
    assert best.cost <= routing.solve_nearest(p).cost
    assert seconds < 10, f"took {seconds:.1f} s"


def test_one_day_is_quick_enough_to_watch() -> None:
    game = small_game()
    game.advance(3)
    times = []
    for _ in range(48):
        start = time.perf_counter()
        game.step_hour()
        times.append(time.perf_counter() - start)
    assert np.median(times) < 0.05


def test_new_world_is_quick() -> None:
    start = time.perf_counter()
    Game(GameConfig(seed=77, cities=80))
    assert time.perf_counter() - start < 5
