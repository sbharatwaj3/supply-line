"""Plain data describing a region: cities, links between them, and suppliers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from supplyline.types import FloatArray
from supplyline.world.products import Product

ROAD, RAIL, FERRY, AIR = "road", "rail", "ferry", "air"

TRUCK_VOLUME_M3 = 40.0
TRUCK_WEIGHT_KG = 12_000.0

# Dollars for one truckload over one km. Rail is cheap but has loading fees.
KM_COST = {ROAD: 1.9, RAIL: 0.75, FERRY: 3.2, AIR: 11.0}
TRANSFER_COST = {ROAD: 0.0, RAIL: 160.0, FERRY: 120.0, AIR: 500.0}


@dataclass(frozen=True, slots=True)
class City:
    """A town with people who buy things."""

    id: int
    name: str
    x: float  # km from the west edge
    y: float  # km from the north edge
    population: int
    income: float  # 1.0 is average
    landmass: int  # 0 is the mainland, 1 and up are islands
    is_port: bool
    is_rail: bool
    is_airport: bool
    window_open: int  # hour when stores start taking deliveries
    window_close: int  # hour when they stop
    rent_index: float  # 1.0 is average


@dataclass(frozen=True, slots=True)
class Link:
    """A direct connection between two cities."""

    a: int
    b: int
    mode: str
    km: float
    hours: float
    headway: int = 0  # hours between departures; 0 means go whenever you like
    offset: int = 0  # hour of the first departure

    def wait_from(self, hour: float) -> float:
        """Hours to wait at ``hour`` for the next scheduled departure."""
        if self.headway == 0:
            return 0.0
        return float((self.offset - hour) % self.headway)


@dataclass(frozen=True, slots=True)
class Supplier:
    """A factory or importer that sells certain products to you."""

    id: int
    name: str
    city: int
    products: tuple[int, ...]
    cost_index: float  # 1.0 is the catalogue price
    lead_mean: float  # days to prepare an order before it ships
    lead_sd: float
    reliability: float  # chance that a day goes by without trouble
    overseas: bool


@dataclass(frozen=True, slots=True)
class Land:
    """Outline of one landmass, for drawing the coast."""

    outline: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class World:
    """Everything about a region that never changes during a game."""

    seed: int
    width: float
    height: float
    cities: tuple[City, ...]
    links: tuple[Link, ...]
    lands: tuple[Land, ...]
    products: tuple[Product, ...]
    suppliers: tuple[Supplier, ...]
    population: FloatArray = field(repr=False, compare=False)
    income: FloatArray = field(repr=False, compare=False)

    @property
    def n(self) -> int:
        """Number of cities."""
        return len(self.cities)

    @property
    def p(self) -> int:
        """Number of products."""
        return len(self.products)

    def city_by_name(self, name: str) -> City | None:
        """Find a city by name, ignoring upper and lower case."""
        return next((c for c in self.cities if c.name.lower() == name.lower()), None)

    def fingerprint(self) -> str:
        """Short text that changes if any part of the world changes."""
        import hashlib

        parts = repr((self.seed, self.cities, self.links, self.suppliers, self.products))
        return hashlib.sha256(parts.encode()).hexdigest()[:16]

    def suppliers_of(self, product: int) -> list[Supplier]:
        """Every supplier that sells ``product``."""
        return [s for s in self.suppliers if product in s.products]


def truck_share(products: tuple[Product, ...]) -> FloatArray:
    """Part of a truck that one case fills, by whichever runs out first: space or weight."""
    return np.array(
        [max(p.volume_m3 / TRUCK_VOLUME_M3, p.weight_kg / TRUCK_WEIGHT_KG) for p in products]
    )
