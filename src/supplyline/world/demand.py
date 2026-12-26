"""How much the whole market wants each day, and the surprises that change it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from supplyline.types import (
    DAYS_PER_QUARTER,
    DAYS_PER_YEAR,
    STREAM_DEMAND,
    STREAM_PROMO,
    STREAM_SHOCKS,
    FloatArray,
    make_rng,
)
from supplyline.world.model import World

WEEKDAY_FACTOR = np.array([0.92, 0.90, 0.94, 1.00, 1.12, 1.18, 0.94])

STORM, PORT_STRIKE, VIRAL, SUPPLIER_DOWN, FUEL_SPIKE, SUPPLIER_BUST = (
    "storm", "port strike", "viral product", "supplier trouble", "fuel spike", "supplier bankrupt",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Shock:
    """A surprise that lasts from ``start`` to ``end`` (the end day is not included)."""

    kind: str
    start: int
    end: int
    target: int  # city, product or supplier number, depending on the kind
    size: float
    text: str

    def active(self, day: int) -> bool:
        """Is it happening on ``day``?"""
        return self.start <= day < self.end


def storm_cities(world: World, shock: Shock) -> list[int]:
    """Cities inside a storm's 170 km circle."""
    c = world.cities[shock.target]
    return [o.id for o in world.cities if math.hypot(o.x - c.x, o.y - c.y) <= 170]


class DemandModel:
    """Pure function of the seed and the day: nothing here remembers anything."""

    def __init__(self, world: World, scripted: tuple[Shock, ...] = (), shock_rate: float = 1.0):
        self.world = world
        self.scripted = scripted
        self.shock_rate = shock_rate
        rng = make_rng(world.seed, STREAM_DEMAND, 999_999)
        products = world.products
        rate = np.array([p.weekly_per_1000 for p in products]) / 7000.0
        taste = rng.uniform(0.8, 1.25, (world.n, world.p))
        rich = world.income[:, None] ** np.array([p.income_effect for p in products])[None, :]
        self.base: FloatArray = world.population[:, None] * rate[None, :] * taste * rich
        self._amp = np.array([p.season_amp for p in products])
        shift = rng.integers(-10, 11, world.p)
        self._peak = np.array([p.season_peak for p in products]) + shift
        self._trend = np.array([p.trend for p in products]) + rng.normal(0, 0.015, world.p)
        self._shock_cache: dict[int, tuple[Shock, ...]] = {}
        self._promo_cache: dict[int, FloatArray] = {}

    # --- surprises -----------------------------------------------------------------------

    def _shocks_in_quarter(self, quarter: int) -> tuple[Shock, ...]:
        if quarter in self._shock_cache:
            return self._shock_cache[quarter]
        w = self.world
        rng = make_rng(w.seed, STREAM_SHOCKS, quarter + 1000)
        begin = quarter * DAYS_PER_QUARTER
        out: list[Shock] = []

        def when(low: int, high: int) -> tuple[int, int]:
            start = begin + int(rng.integers(5, DAYS_PER_QUARTER - 5))
            return start, start + int(rng.integers(low, high))

        for _ in range(int(rng.poisson(1.1 * self.shock_rate))):
            city = int(rng.integers(w.n))
            a, b = when(2, 6)
            size = round(float(rng.uniform(1.5, 2.4)), 2)
            text = f"A storm is sitting over {w.cities[city].name}. Trucks nearby take longer."
            out.append(Shock(STORM, a, b, city, size, text))
        if rng.random() < 0.10 * self.shock_rate:
            ports = [c.id for c in w.cities if c.is_port and c.landmass == 0]
            city = ports[int(rng.integers(len(ports)))]
            a, b = when(7, 18)
            text = f"Dock workers are on strike at {w.cities[city].name}. Nothing sails from there."
            out.append(Shock(PORT_STRIKE, a, b, city, 1.0, text))
        if rng.random() < 0.28 * self.shock_rate:
            product = int(rng.integers(w.p))
            a, b = when(14, 35)
            size = round(float(rng.uniform(1.6, 2.8)), 2)
            text = f"{w.products[product].name} went viral! Shoppers want {size:.1f} times as many."
            out.append(Shock(VIRAL, a, b, product, size, text))
        if rng.random() < 0.30 * self.shock_rate:
            supplier = int(rng.integers(len(w.suppliers)))
            a, b = when(6, 16)
            text = f"{w.suppliers[supplier].name} has a broken factory line. New orders must wait."
            out.append(Shock(SUPPLIER_DOWN, a, b, supplier, 1.0, text))
        if rng.random() < 0.15 * self.shock_rate:
            a, b = when(14, 40)
            size = round(float(rng.uniform(1.2, 1.5)), 2)
            text = f"Fuel prices jumped {round(100 * (size - 1))}%. Every truck trip costs more."
            out.append(Shock(FUEL_SPIKE, a, b, 0, size, text))
        self._shock_cache[quarter] = tuple(out)
        return self._shock_cache[quarter]

    def shocks(self, day: int) -> list[Shock]:
        """Every surprise that is active on ``day``."""
        q = day // DAYS_PER_QUARTER
        found = [s for k in (q - 1, q) for s in self._shocks_in_quarter(k) if s.active(day)]
        return found + [s for s in self.scripted if s.active(day)]

    # --- demand --------------------------------------------------------------------------

    def _promo(self, week: int) -> FloatArray:
        """Market-wide sales promotions: now and then a product is on offer for a week."""
        if week not in self._promo_cache:
            if len(self._promo_cache) > 600:
                self._promo_cache.clear()
            rng = make_rng(self.world.seed, STREAM_PROMO, week + 5000)
            on = rng.random(self.world.p) < 0.05
            self._promo_cache[week] = np.where(on, rng.uniform(1.2, 1.6, self.world.p), 1.0)
        return self._promo_cache[week]

    def season(self, day: int) -> FloatArray:
        """Yearly swing for each product on ``day``."""
        wave = np.cos(2 * np.pi * (day - self._peak) / DAYS_PER_YEAR)
        return np.asarray(1 + self._amp * wave, dtype=np.float64)

    def expected(self, day: int, include_surprises: bool = True) -> FloatArray:
        """Average market demand on ``day``: one row per city, one column per product."""
        growth = (1 + self._trend) ** (day / DAYS_PER_YEAR)
        factor = self.season(day) * growth * WEEKDAY_FACTOR[day % 7]
        if include_surprises:
            factor = factor * self._promo(day // 7)
        out = self.base * factor[None, :]
        if include_surprises:
            for shock in self.shocks(day):
                if shock.kind == VIRAL:
                    out[:, shock.target] *= shock.size
                elif shock.kind == STORM:
                    out[storm_cities(self.world, shock)] *= 0.8
        return np.asarray(out, dtype=np.float64)

    def actual(self, day: int) -> FloatArray:
        """Market demand on ``day`` with random day-to-day noise."""
        rng = make_rng(self.world.seed, STREAM_DEMAND, day + 100_000)
        common = rng.normal(0, 0.05, self.world.p)
        local = rng.normal(0, 0.14, self.base.shape)
        return np.asarray(self.expected(day) * np.exp(common[None, :] + local - 0.011))

    def history(self, first: int, last: int) -> FloatArray:
        """Whole-region demand per product for days ``first`` to ``last - 1``."""
        return np.array([self.actual(d).sum(axis=0) for d in range(first, last)])
