"""The contracts board: steady weekly deliveries for made-up retailers, with late penalties."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from supplyline.types import STREAM_CONTRACTS, FloatArray, Json, make_rng
from supplyline.world.model import World
from supplyline.world.names import firm_name

OFFERED, ACTIVE, LOST, DONE, CANCELLED = "offered", "active", "lost", "done", "cancelled"
BIDS = {"low": 0.94, "fair": 1.0, "high": 1.06}


@dataclass(slots=True)
class WeekOrder:
    """One week's delivery under a contract."""

    due: float  # hour of the deadline
    cases: int
    sent: int = 0
    delivered: int = 0
    late: int = 0
    settled: bool = False


@dataclass(slots=True)
class Contract:
    """A deal with one retailer."""

    id: int
    firm: str
    city: int
    product: int
    cases: int  # per week
    weeks: int
    price: float  # dollars per case at a 'fair' bid
    penalty: float  # dollars per case that is late or missing
    days_allowed: int
    offered: int  # day it appeared
    expires: int
    status: str = OFFERED
    start: int = 0
    orders: list[WeekOrder] = field(default_factory=list)
    earned: float = 0.0
    fined: float = 0.0

    def on_time_rate(self) -> float:
        """Share of the settled goods that arrived on time."""
        done = [o for o in self.orders if o.settled]
        total = sum(o.cases for o in done)
        return sum(o.delivered - o.late for o in done) / total if total else 1.0

    def to_json(self) -> Json:
        """Turn into plain data for saving."""
        out: dict[str, Any] = {f: getattr(self, f) for f in self.__slots__ if f != "orders"}
        out["orders"] = [{f: getattr(o, f) for f in o.__slots__} for o in self.orders]
        return out

    @classmethod
    def from_json(cls, data: Json) -> Contract:
        """Rebuild from saved data."""
        return cls(**{**data, "orders": [WeekOrder(**o) for o in data["orders"]]})


def make_offers(
    world: World, base: FloatArray, week: int, next_id: int, scale: float
) -> list[Contract]:
    """Up to two new offers for this week. ``base`` is the average market demand per day."""
    rng = make_rng(world.seed, STREAM_CONTRACTS, week)
    out = []
    for k in range(int(rng.choice([0, 1, 1, 2]))):
        weights = world.population**0.7
        city = int(rng.choice(world.n, p=weights / weights.sum()))
        product = int(rng.integers(world.p))
        item = world.products[product]
        cases = max(20, int(np.round(base[city, product] * 7 * rng.uniform(0.15, 0.45) * scale)))
        price = round(item.unit_cost + (item.price - item.unit_cost) * rng.uniform(0.55, 0.85), 2)
        out.append(
            Contract(
                id=next_id + k, firm=firm_name(rng), city=city, product=product, cases=cases,
                weeks=int(rng.integers(6, 20)), price=price,
                penalty=round(item.price * float(rng.uniform(0.15, 0.4)), 2),
                days_allowed=int(rng.integers(3, 6)), offered=week * 7, expires=week * 7 + 21,
            )
        )  # fmt: skip
    return out
