"""Builders shared by the tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from supplyline.game.game import Game
from supplyline.game.scenarios import GameConfig
from supplyline.solvers.facility import FacilityProblem
from supplyline.solvers.routing import VrpProblem


def small_game(seed: int = 3, sites: tuple[str, ...] = ("M",), **options: Any) -> Game:
    """A 30-city sandbox that already owns warehouses."""
    config = GameConfig(seed=seed, cities=30, start_sites=list(sites), **options)
    return Game(config)


def vrp(seed: int, stops: int, open_hours: float = 8.0) -> VrpProblem:
    """Random stores around one warehouse, each reachable by its own truck."""
    rng = np.random.default_rng(seed)
    place = rng.uniform(0, 100, (stops + 1, 2))
    place[0] = 50
    far = np.hypot(*(place[:, None] - place[None]).transpose(2, 0, 1))
    hours = far / 60
    opens = np.concatenate([[0.0], rng.uniform(8, 12, stops)])
    return VrpProblem(
        cost=far * 1.9,
        hours=hours,
        demand=np.concatenate([[0.0], rng.uniform(0.05, 0.45, stops)]),
        windows=np.stack([opens, opens + open_hours], axis=1),
        service=np.concatenate([[0.0], np.full(stops, 0.4)]),
    )


def facility(seed: int, sites: int = 5, towns: int = 12) -> FacilityProblem:
    """A random warehouse-location puzzle."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0, 100, (sites, 2)), rng.uniform(0, 100, (towns, 2))
    demand = rng.uniform(5, 30, towns)
    far = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1))
    return FacilityProblem(
        sites=list(range(sites)),
        fixed=rng.uniform(800, 2500, sites),
        capacity=np.full(sites, demand.sum() * 0.6),
        demand=demand,
        cost=far * demand,
        skip_cost=demand * 150,
    )
