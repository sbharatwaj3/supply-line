"""Everything about the player's company that changes during a game, as plain data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from supplyline import codec
from supplyline.economy.ledger import Ledger
from supplyline.types import FloatArray, IntArray, Json
from supplyline.world.products import AGE_BUCKETS

SHIFT_NAMES = ("morning", "evening", "night")
SHIFT_START = (6, 14, 22)
OFF = -1

WAGE = 24.0  # dollars per hour
NIGHT_PREMIUM, WEEKEND_PREMIUM = 1.25, 1.20
M3_PER_WORKER_HOUR = 14.0
MAX_CREW = 4  # most workers that can help at one dock door
TRUCK_PRICE = 62_000.0
DOOR_PRICE = 45_000.0
TRUCK_DAILY = 95.0  # insurance, parking and lease, per truck per day


@dataclass(frozen=True, slots=True)
class SizeClass:
    """A warehouse size you can build."""

    key: str
    label: str
    capacity_m3: float
    build_cost: float
    daily_cost: float
    doors: int


SIZES = {
    "S": SizeClass("S", "Small", 3_000, 350_000, 900, 3),
    "M": SizeClass("M", "Medium", 8_000, 850_000, 1_900, 6),
    "L": SizeClass("L", "Large", 20_000, 1_900_000, 4_000, 12),
}

# Trip stages, in the order they happen.
QUEUED, WAIT_DOCK, LOADING, DRIVING, WAIT_DEPARTURE, WAIT_WINDOW, UNLOADING = range(7)
# Inbound order stages.
PREPARING, MOVING, AT_DOCK, RECEIVING = 10, 11, 12, 13


@dataclass(slots=True)
class Drop:
    """Goods for one city on one truck."""

    city: int
    ordered: int  # cases asked for
    load: IntArray  # product by age
    due: float  # promised hour
    contract: int = -1


@dataclass(slots=True)
class Trip:
    """One truck on one round trip. All fields are plain data, so a trip can be saved mid-way."""

    id: int
    warehouse: int
    drops: list[Drop]
    noise: list[float]
    breakdown: list[float]
    created: float
    stage: int = QUEUED
    leg: int = 0
    seg: int = 0
    t0: float = 0.0  # when the current stage began
    t1: float = 0.0  # when it will end
    dock_wait: float = 0.0
    delay: float = 0.0
    reason: str = ""
    volume: float = 0.0


@dataclass(slots=True)
class Inbound:
    """An order from a supplier on its way to a warehouse."""

    id: int
    warehouse: int
    supplier: int
    qty: IntArray
    mode: str
    noise: float
    created: float
    expected: float
    stage: int = PREPARING
    seg: int = 0
    t0: float = 0.0
    t1: float = 0.0
    volume: float = 0.0


@dataclass(slots=True)
class Policy:
    """Restocking rule for one product in one warehouse."""

    kind: str = "sS"  # sS, base, eoq or newsvendor
    s: int = 0  # reorder when stock plus orders falls to this level
    S: int = 0  # order back up to this level
    by_hand: bool = False


@dataclass(slots=True)
class Warehouse:
    """One of the player's warehouses."""

    id: int
    city: int
    size: str
    opened: int
    stock: IntArray
    on_order: IntArray
    policies: list[Policy]
    fleet: int = 0
    served: list[int] = field(default_factory=list)
    routes: list[list[int]] = field(default_factory=list)
    route_method: str = "nearest"
    route_every: int = 2
    store_days: float = 2.0
    service: float = 0.95
    mode: str = "road"
    roster: list[list[int]] = field(default_factory=list)  # worker by weekday; -1 is a day off
    truck_book: float = 0.0
    extra_doors: int = 0

    @property
    def spec(self) -> SizeClass:
        """Size details."""
        return SIZES[self.size]

    @property
    def doors(self) -> int:
        """Loading doors, counting the ones added later."""
        return self.spec.doors + self.extra_doors

    def duty(self, weekday: int, shift: int) -> int:
        """Workers on the given shift."""
        return sum(1 for row in self.roster if row[weekday] == shift)

    def duty_table(self) -> list[list[int]]:
        """Workers by weekday and shift."""
        table = [[0, 0, 0] for _ in range(7)]
        for row in self.roster:
            for d, shift in enumerate(row):
                if shift != OFF:
                    table[d][shift] += 1
        return table


@dataclass(slots=True)
class LogEvent:
    """One line in the event log, in plain words."""

    day: int
    hour: int
    level: str  # good, info, warn or bad
    kind: str
    text: str
    city: int = -1


@dataclass(slots=True)
class DockStat:
    """What was measured at one warehouse's dock doors recently."""

    waits: list[float] = field(default_factory=list)
    services: list[float] = field(default_factory=list)
    starts: list[float] = field(default_factory=list)

    def add(self, arrived: float, wait: float, service: float) -> None:
        """Record one truck."""
        self.starts.append(round(arrived, 2))
        self.waits.append(round(wait, 3))
        self.services.append(round(service, 3))
        if len(self.waits) > 600:
            del self.waits[:200], self.services[:200], self.starts[:200]


class Company:
    """The player's company."""

    def __init__(self, name: str, n: int, p: int) -> None:
        self.name = name
        self.ledger = Ledger()
        self.warehouses: list[Warehouse] = []
        self.price: FloatArray = np.ones(p)  # 1.0 is the normal shelf price
        self.carry: list[bool] = [True] * p
        self.supplier: list[int] = [-1] * p  # -1 picks the cheapest working supplier
        self.marketing = 0  # 0 to 3
        self.store: IntArray = np.zeros((n, p, AGE_BUCKETS), dtype=np.int64)
        self.pipeline: IntArray = np.zeros((n, p), dtype=np.int64)  # on trucks, headed to stores
        self.trips: list[Trip] = []
        self.inbound: list[Inbound] = []
        self.next_id = 1
        self.next_warehouse = 0
        self.fill_seen: FloatArray = np.full(n, 0.9)  # how well shoppers feel served, per city
        self.brand: FloatArray = np.zeros(n)  # 0 to 1, how well known you are
        self.forecast: FloatArray = np.zeros((n, p))  # expected daily sales
        self.sigma: FloatArray = np.zeros((n, p))  # typical daily forecast miss
        self.forecast_method: list[str] = ["smooth"] * p
        self.docks: dict[int, DockStat] = {}
        self.log: list[LogEvent] = []
        self.daily: dict[str, list[float]] = {}
        self.sales_history: list[IntArray] = []  # demand from your shoppers: day, then product

    def warehouse(self, wid: int) -> Warehouse | None:
        """Find a warehouse by id."""
        return next((w for w in self.warehouses if w.id == wid), None)

    def server_of(self, n: int) -> IntArray:
        """Warehouse id serving each city, or -1."""
        out = np.full(n, -1, dtype=np.int64)
        for w in self.warehouses:
            for c in w.served:
                out[c] = w.id
        return out

    def cases_owned(self) -> IntArray:
        """All cases owned, per product: stores, warehouses, trucks and inbound orders."""
        total = self.store.sum(axis=(0, 2))
        for w in self.warehouses:
            total = total + w.stock.sum(axis=1)
        for t in self.trips:
            for d in t.drops:
                total = total + d.load.sum(axis=1)
        for i in self.inbound:
            total = total + i.qty
        return np.asarray(total, dtype=np.int64)

    # --- saving --------------------------------------------------------------------------

    def to_json(self) -> Json:
        """Turn into plain data for saving."""

        def simple(obj: Any, skip: tuple[str, ...]) -> Json:
            return {f: getattr(obj, f) for f in obj.__slots__ if f not in skip}

        warehouses = []
        for w in self.warehouses:
            row = simple(w, ("stock", "on_order", "policies"))
            row["stock"], row["on_order"] = codec.pack(w.stock), codec.pack(w.on_order)
            row["policies"] = [simple(p, ()) for p in w.policies]
            warehouses.append(row)
        trips = []
        for t in self.trips:
            row = simple(t, ("drops",))
            row["drops"] = [{**simple(d, ("load",)), "load": codec.pack(d.load)} for d in t.drops]
            trips.append(row)
        names = ("price", "store", "pipeline", "fill_seen", "brand", "forecast", "sigma")
        return {
            "name": self.name, "ledger": self.ledger.to_json(), "warehouses": warehouses,
            "arrays": {k: codec.pack(getattr(self, k)) for k in names},
            "carry": self.carry, "supplier": self.supplier, "marketing": self.marketing,
            "trips": trips,
            "inbound": [{**simple(i, ("qty",)), "qty": i.qty.tolist()} for i in self.inbound],
            "next_id": self.next_id, "next_warehouse": self.next_warehouse,
            "forecast_method": self.forecast_method,
            "docks": {str(k): simple(v, ()) for k, v in self.docks.items()},
            "log": [simple(e, ()) for e in self.log],
            "daily": self.daily,
            "sales_history": codec.pack(np.array(self.sales_history, dtype=np.int64)
                                        .reshape(-1, len(self.carry))),
        }  # fmt: skip

    @classmethod
    def from_json(cls, data: Json) -> Company:
        """Rebuild from saved data."""
        store = codec.ints(data["arrays"]["store"])
        out = cls(data["name"], store.shape[0], store.shape[1])
        out.ledger = Ledger.from_json(data["ledger"])
        for key, value in data["arrays"].items():
            convert = codec.ints if key in ("store", "pipeline") else codec.floats
            setattr(out, key, convert(value))
        for row in data["warehouses"]:
            fields = dict(row)
            fields["stock"], fields["on_order"] = (
                codec.ints(row["stock"]),
                codec.ints(row["on_order"]),
            )
            fields["policies"] = [Policy(**p) for p in row["policies"]]
            out.warehouses.append(Warehouse(**fields))
        for row in data["trips"]:
            drops = [Drop(**{**d, "load": codec.ints(d["load"])}) for d in row["drops"]]
            out.trips.append(Trip(**{**row, "drops": drops}))
        for row in data["inbound"]:
            out.inbound.append(Inbound(**{**row, "qty": np.array(row["qty"], dtype=np.int64)}))
        for key in ("carry", "supplier", "marketing", "next_id", "next_warehouse",
                    "forecast_method", "daily"):  # fmt: skip
            setattr(out, key, data[key])
        out.docks = {int(k): DockStat(**v) for k, v in data["docks"].items()}
        out.log = [LogEvent(**e) for e in data["log"]]
        out.sales_history = list(codec.ints(data["sales_history"]))
        return out
