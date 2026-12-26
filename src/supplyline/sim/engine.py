"""The hour-by-hour simulation, built on SimPy.

Each day runs in its own SimPy environment. Anything still moving at midnight (trucks, supplier
orders, queues at the docks) is stored as plain data and picked up again the next morning. That
makes every midnight a safe point to save the game, and running 7 days at once gives exactly the
same result as running one day 7 times.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Generator
from typing import Any

import numpy as np
import simpy

from supplyline.economy import ledger as L
from supplyline.sim.state import (
    AT_DOCK,
    DRIVING,
    LOADING,
    M3_PER_WORKER_HOUR,
    MAX_CREW,
    MOVING,
    NIGHT_PREMIUM,
    OFF,
    PREPARING,
    QUEUED,
    RECEIVING,
    TRUCK_DAILY,
    UNLOADING,
    WAGE,
    WAIT_DEPARTURE,
    WAIT_DOCK,
    WAIT_WINDOW,
    WEEKEND_PREMIUM,
    Company,
    DockStat,
    Drop,
    Inbound,
    LogEvent,
    Trip,
    Warehouse,
)
from supplyline.types import (
    DAYS_PER_YEAR,
    STREAM_SALES,
    STREAM_SUPPLY,
    STREAM_TRAFFIC,
    STREAM_TRIPS,
    BoolArray,
    FloatArray,
    IntArray,
    make_rng,
)
from supplyline.world import demand as shocks
from supplyline.world.demand import DemandModel, Shock
from supplyline.world.model import FERRY, ROAD, TRUCK_VOLUME_M3, World, truck_share
from supplyline.world.network import Networks, Segment

Proc = Generator[Any, Any, None]

# Share of the day's shoppers in each hour from 08:00 to 20:00.
_HOURLY = np.array([3, 5, 7, 9, 10, 9, 8, 8, 9, 11, 10, 7, 4], dtype=np.float64)
OPENING = 8
SALES_SHARE = np.cumsum(_HOURLY) / _HOURLY.sum()
OFFICE_DAILY = 1_700.0
MARKETING_DAILY = (0.0, 1_800.0, 4_500.0, 9_000.0)
ORDER_FEE = 180.0  # paperwork for each supplier order
STORAGE_PER_M3_DAY = 0.035
OVERDRAFT_LIMIT = -400_000_00
GRACE_HOURS = 4.0
PLAN_SLACK = 1.2  # plans assume driving takes 20% longer than on an empty road
DOOR_MARGIN = 1.0  # plans want to arrive at least this long before a store stops unloading
FULL_ENOUGH = 0.9  # a delivery is 'in full' with at least this share of the cases
KPI_KEYS = (
    "demand", "sold", "revenue", "goods", "operating", "stock_value", "drops", "good_drops",
    "late_drops", "cash", "units", "share", "km", "spoiled",
)  # fmt: skip


def take_oldest(stock: IntArray, want: IntArray) -> IntArray:
    """Remove ``want`` cases per product, oldest first. Changes ``stock``; returns what left."""
    old_first = stock[..., ::-1]
    before = np.cumsum(old_first, axis=-1) - old_first
    taken = np.clip(want[..., None] - before, 0, old_first)[..., ::-1]
    stock -= taken
    return np.asarray(taken, dtype=np.int64)


class Simulation:
    """Runs one company through time."""

    def __init__(
        self,
        world: World,
        nets: Networks,
        demand: DemandModel,
        company: Company,
        day: int = 0,
        difficulty: float = 1.0,
    ) -> None:
        self.world = world
        self.nets = nets
        self.demand = demand
        self.company = company
        self.day = day
        self.difficulty = difficulty
        self.share: FloatArray = np.zeros((world.n, world.p))  # part of the market that is yours
        self.unit = truck_share(world.products)
        self.volume = np.array([p.volume_m3 for p in world.products])
        self.std_cost: IntArray = np.array([L.cents(p.unit_cost) for p in world.products])
        self.list_price = np.array([p.price for p in world.products])
        self.life = {p.id: p.shelf_life for p in world.products if p.shelf_life is not None}
        self.env: simpy.Environment | None = None
        self.now = float(day * 24)
        self.active: list[Shock] = []
        self.fuel = 1.0
        self.frames: list[dict[str, Any]] = []  # for the replay viewer
        self._closed_ports: dict[int, int] = {}
        self._storm: dict[int, float] = {}
        self._congestion: list[float] = [0.0] * world.n
        self._down: dict[int, int] = {}
        self._docks: dict[int, simpy.PriorityResource] = {}
        self._waiting: dict[int, list[Trip]] = {}
        self._free: dict[int, int] = {}
        self._today: IntArray = np.zeros((world.n, world.p), dtype=np.int64)
        self._asked: IntArray = np.zeros_like(self._today)
        self._sold: IntArray = np.zeros_like(self._today)
        self._on_hand: IntArray = np.zeros_like(self._today)
        self._tally: dict[str, float] = defaultdict(float)
        self.last_lost: IntArray = np.zeros_like(self._today)
        self.contract_drops: list[tuple[int, int, float]] = []  # contract, cases, hour

    # --- public ---------------------------------------------------------------------------

    def run_day(self) -> None:
        """Simulate one whole day."""
        self.begin_day()
        self.run_until(24)
        self.end_day()

    def run_until(self, hour: int) -> None:
        """Move today's clock to ``hour`` (1 to 24)."""
        if self.env is None:
            self.begin_day()
        assert self.env is not None
        target = self.day * 24 + hour
        if target > self.env.now:
            self.env.run(until=target)
        self.now = float(target)

    def begin_day(self) -> None:
        """Set up today's shoppers, weather, traffic and everything still on the move."""
        c, w, day = self.company, self.world, self.day
        self.env = simpy.Environment(initial_time=day * 24)
        self.now = float(day * 24)
        self._tally = defaultdict(float)
        self._read_surprises()
        rng = make_rng(w.seed, STREAM_TRAFFIC, day)
        crowd = 0.30 * (w.population / 1_500_000) ** 0.5
        self._congestion = [float(x) for x in crowd * rng.uniform(0.4, 1.7, w.n)]
        self._spoil()
        served = np.array(c.server_of(w.n) >= 0)
        wanted = self.demand.actual(day) * self.share * served[:, None] * np.array(c.carry)
        self._today = make_rng(w.seed, STREAM_SALES, day).poisson(wanted).astype(np.int64)
        self._asked = np.zeros_like(self._today)
        self._sold = np.zeros_like(self._today)
        self._on_hand = c.store.sum(axis=2)

        self._docks = {
            x.id: simpy.PriorityResource(self.env, capacity=x.doors) for x in c.warehouses
        }
        self._waiting = {x.id: [] for x in c.warehouses}
        self._free = {x.id: x.fleet for x in c.warehouses}
        # Whoever is already at a door goes first, then the queue in order, then the rest.
        jobs: list[tuple[int, float, int, Trip | Inbound]] = []
        for t in c.trips:
            if t.stage == QUEUED:
                self._waiting[t.warehouse].append(t)
                continue
            self._free[t.warehouse] -= 1
            rank = {LOADING: 0, WAIT_DOCK: 1}.get(t.stage, 2)
            jobs.append((rank, t.t0, t.id, t))
        jobs += [({RECEIVING: 0, AT_DOCK: 1}.get(i.stage, 2), i.t0, i.id, i) for i in c.inbound]
        for *_, job in sorted(jobs, key=lambda j: j[:3]):
            self.env.process(self._trip(job) if isinstance(job, Trip) else self._inbound(job))
        self.env.process(self._office())
        self.env.process(self._shops())

    def end_day(self) -> None:
        """Count the day's results and pay the bills."""
        self.run_until(24)
        c = self.company
        taken = take_oldest(c.store, self._sold)
        assert int(taken.sum()) == int(self._sold.sum())
        lost = self._today - self._sold
        self.last_lost = lost
        self._explain_stockouts(lost)
        per_city = self._today.sum(axis=1)
        busy = per_city > 0
        today_fill = self._sold.sum(axis=1)[busy] / per_city[busy]
        c.fill_seen[busy] += 0.06 * (today_fill - c.fill_seen[busy])
        self._pay_bills()
        self._record()
        self.env = None
        self.day += 1
        self.now = float(self.day * 24)

    def log(self, level: str, kind: str, text: str, city: int = -1) -> None:
        """Add a plain-English line to the event log."""
        hour = int(self.now) % 24
        if self.env is not None:
            hour = int(self.env.now) - self.day * 24
        events = self.company.log
        events.append(LogEvent(self.day, min(23, max(0, hour)), level, kind, text, city))
        if len(events) > 1500:
            del events[:500]

    def city_name(self, city: int) -> str:
        """Name of a city."""
        return self.world.cities[city].name

    def base_name(self, wid: int) -> str:
        """Name of a warehouse, which is just its city."""
        w = self.company.warehouse(wid)
        return self.city_name(w.city) if w else "a closed warehouse"

    # --- start of day --------------------------------------------------------------------

    def _read_surprises(self) -> None:
        self.active = self.demand.shocks(self.day)
        self.fuel = 1.0
        self._closed_ports, self._storm, self._down = {}, {}, {}
        for s in self.active:
            if s.start == self.day:
                level = "good" if s.kind == shocks.VIRAL else "bad"
                self.log(level, "news", s.text, s.target if s.kind == shocks.STORM else -1)
            if s.kind == shocks.STORM:
                for city in shocks.storm_cities(self.world, s):
                    self._storm[city] = max(s.size, self._storm.get(city, 1.0))
            elif s.kind == shocks.PORT_STRIKE:
                self._closed_ports[s.target] = max(s.end, self._closed_ports.get(s.target, 0))
            elif s.kind in (shocks.SUPPLIER_DOWN, shocks.SUPPLIER_BUST):
                self._down[s.target] = max(s.end, self._down.get(s.target, 0))
            elif s.kind == shocks.FUEL_SPIKE:
                self.fuel = max(self.fuel, s.size)

    def supplier_down_until(self, supplier: int) -> int:
        """Day when a troubled supplier works again, or 0 if it is fine today."""
        return self._down.get(supplier, 0)

    def _age(self, stock: IntArray, days: int) -> IntArray:
        """Make perishables older in place. Returns cases thrown away per product."""
        gone = np.zeros(self.world.p, dtype=np.int64)
        for p, life in self.life.items():
            row = stock[..., p, :]
            for _ in range(min(days, life)):
                gone[p] += int(row[..., life - 1 :].sum())
                row[..., life - 1 :] = 0
                row[..., 1:life] = row[..., : life - 1].copy()
                row[..., 0] = 0
        return gone

    def _spoil(self) -> None:
        c = self.company
        gone = self._age(c.store, 1)
        for w in c.warehouses:
            gone += self._age(w.stock, 1)
        value = int((gone * self.std_cost).sum())
        self._tally["spoiled"] += float(gone.sum())
        if value:
            c.ledger.post({L.SPOILAGE: value, L.INVENTORY: -value})
        if value > 4_000_00:
            worst = int(np.argmax(gone * self.std_cost))
            self.log(
                "warn", "spoilage",
                f"Threw away {int(gone.sum()):,} spoiled cases worth ${value // 100:,}, mostly "
                f"{self.world.products[worst].name}. You stock more than people buy in time.",
            )  # fmt: skip

    # --- processes -----------------------------------------------------------------------

    def _office(self) -> Proc:
        """Early each morning: order from suppliers, then plan today's truck trips."""
        assert self.env is not None
        yield self.env.timeout(4)
        for w in self.company.warehouses:
            self._order_from_suppliers(w)
        yield self.env.timeout(0.5)
        rng = make_rng(self.world.seed, STREAM_TRIPS, self.day)
        for w in self.company.warehouses:
            self._plan_trips(w, rng)
            self._start_trucks(w.id)

    def _shops(self) -> Proc:
        """Shoppers arrive through the day and buy what is on the shelf."""
        assert self.env is not None
        yield self.env.timeout(OPENING)
        for share in SALES_SHARE:
            yield self.env.timeout(0.999)
            asked = np.floor(self._today * share + 1e-9).astype(np.int64)
            want = asked - self._asked
            sold = np.minimum(want, self._on_hand)
            self._on_hand -= sold
            self._sold += sold
            self._asked = asked
            yield self.env.timeout(0.001)

    def _next_staffed(self, w: Warehouse, hour: float) -> tuple[float, int]:
        """Hours until someone is on shift, and how many workers are there then."""
        start = hour
        for _ in range(22):
            day, h = divmod(hour, 24)
            shift = 0 if 6 <= h < 14 else 1 if 14 <= h < 22 else 2
            workday = int(day) - (1 if h < 6 else 0)  # the night shift began yesterday
            crew = w.duty(workday % 7, shift)
            if crew:
                return hour - start, crew
            edge = 6 if h < 6 else 14 if h < 14 else 22 if h < 22 else 30
            hour = day * 24 + edge
        return 24.0, 1  # nobody is ever on shift: a manager does it slowly

    def dock_hours(self, volume: float, crew: int, doors: int) -> float:
        """Hours to load or unload one truck when ``crew`` workers share ``doors`` busy doors."""
        per_door = min(MAX_CREW, max(0.5, crew / doors))
        return 0.2 + volume / (M3_PER_WORKER_HOUR * per_door)

    def _use_dock(self, w: Warehouse, job: Trip | Inbound, wait: int, work: int) -> Proc:
        """Queue for a door, then load or unload."""
        env = self.env
        assert env is not None
        if job.stage not in (wait, work):
            job.stage, job.t0 = wait, env.now
        # Outgoing trucks go ahead of supplier trailers, because stores are waiting for them.
        rank = 0 if isinstance(job, Trip) else 1
        with self._docks[w.id].request(priority=rank) as door:
            yield door
            if job.stage == wait:
                idle, crew = self._next_staffed(w, env.now)
                service = self.dock_hours(job.volume, crew, self._docks[w.id].count)
                waited = env.now - job.t0 + idle
                in_line = self.staffed_between(w, job.t0, env.now + idle)
                self.company.docks.setdefault(w.id, DockStat()).add(job.t0, in_line, service)
                if isinstance(job, Trip):
                    job.dock_wait = waited
                job.stage, job.t0 = work, env.now
                job.t1 = env.now + idle + service
            yield env.timeout(max(0.0, job.t1 - env.now))

    def _leg_hours(self, seg: Segment, hour: float) -> tuple[float, str, float]:
        """Travel time now, the main cause of any delay, and the hours it added."""
        if seg.mode != ROAD:
            return seg.hours, "", 0.0
        nodes = seg.nodes
        jam = sum(self._congestion[k] for k in nodes) / len(nodes)
        clock = hour % 24
        if 7 <= clock < 10 or 16 <= clock < 19:
            jam *= 1.7
        storm = max((self._storm.get(k, 1.0) for k in nodes), default=1.0) if self._storm else 1.0
        hours = seg.hours * (1 + jam) * storm
        if storm > 1:
            return hours, "it drove through a storm", hours - seg.hours
        return hours, "traffic was heavy", hours - seg.hours

    def _departure(self, seg: Segment, hour: float) -> tuple[float, str]:
        """Hour when a scheduled ferry, train or plane leaves, and why it may be held."""
        assert seg.link is not None
        reason = f"it waited for the {seg.mode}"
        if seg.mode == FERRY:
            for port in (seg.link.a, seg.link.b):
                until = self._closed_ports.get(port, 0) * 24
                if until > hour:
                    hour = until
                    reason = f"the port at {self.city_name(port)} is on strike"
                elif port in self._storm:
                    hour += 5
                    reason = f"a storm held the ferry at {self.city_name(port)}"
        return hour + seg.link.wait_from(hour), reason

    def _blame(self, trip: Trip, hours: float, reason: str) -> None:
        if hours > trip.delay:
            trip.delay, trip.reason = hours, reason

    def _trip(self, t: Trip) -> Proc:
        """One truck: load, drive, unload at each stop, come home."""
        env = self.env
        assert env is not None
        c = self.company
        w = c.warehouse(t.warehouse)
        if w is None:
            return
        if t.stage <= LOADING:
            yield from self._use_dock(w, t, WAIT_DOCK, LOADING)
            if t.dock_wait > 3:
                self._blame(t, t.dock_wait, "it waited in line for a loading door")
            t.stage, t.leg, t.seg, t.t0, t.t1 = DRIVING, 0, 0, env.now, -1.0
        while True:
            stops = len(t.drops)
            here = t.drops[t.leg - 1].city if t.leg else w.city
            goal = t.drops[t.leg].city if t.leg < stops else w.city
            parts = self.nets.truck.segments(here, goal)
            while t.stage in (DRIVING, WAIT_DEPARTURE) and t.seg < len(parts):
                part = parts[t.seg]
                if t.stage == DRIVING and part.link is not None and t.t1 < 0:
                    leave, why = self._departure(part, env.now)
                    if leave > env.now + 1e-6:
                        if leave - env.now > part.link.headway * 0.7:
                            self._blame(t, leave - env.now, why)
                        t.stage, t.t0, t.t1 = WAIT_DEPARTURE, env.now, leave
                if t.stage == WAIT_DEPARTURE:
                    yield env.timeout(max(0.0, t.t1 - env.now))
                    t.stage, t.t0, t.t1 = DRIVING, env.now, env.now + part.hours
                if t.t1 < 0:
                    hours, why, extra = self._leg_hours(part, env.now)
                    hours *= t.noise[t.leg]
                    self._blame(t, extra, why)
                    if t.breakdown[t.leg] > 0:
                        broke = t.breakdown[t.leg]
                        self._blame(t, broke, f"it broke down and took {broke:.0f} hours to fix")
                        hours += broke
                        t.breakdown[t.leg] = 0.0
                    t.t0, t.t1 = env.now, env.now + hours
                yield env.timeout(max(0.0, t.t1 - env.now))
                t.seg, t.t0, t.t1 = t.seg + 1, env.now, -1.0
            if t.leg == stops:
                break
            drop = t.drops[t.leg]
            if t.stage in (DRIVING, WAIT_WINDOW):
                if t.stage == DRIVING:
                    opening = self.window_wait(drop.city, env.now)
                    t.stage, t.t0, t.t1 = WAIT_WINDOW, env.now, env.now + opening
                yield env.timeout(max(0.0, t.t1 - env.now))
                hours = 0.3 + 0.8 * float(drop.load.sum(axis=1) @ self.unit)
                t.stage, t.t0, t.t1 = UNLOADING, env.now, env.now + hours
            yield env.timeout(max(0.0, t.t1 - env.now))
            self._deliver(t, drop)
            t.stage, t.leg, t.seg, t.t0, t.t1 = DRIVING, t.leg + 1, 0, env.now, -1.0
        c.trips.remove(t)
        self._free[t.warehouse] += 1
        self._start_trucks(t.warehouse)

    def plan_drive(self, a: int, b: int, clock: float) -> float:
        """Arrival hour on a normal day, using the real ferry and flight timetables."""
        for seg in self.nets.truck.segments(a, b):
            if seg.link is not None:
                clock += seg.link.wait_from(clock) + seg.hours
            else:
                clock += seg.hours * PLAN_SLACK
        return clock

    def plan_wait(self, city: int, clock: float) -> float:
        """Planned wait for the store to open, leaving a margin before closing time."""
        close = self.world.cities[city].window_close
        if close - DOOR_MARGIN < clock % 24 < close:
            clock += DOOR_MARGIN
            return DOOR_MARGIN + self.window_wait(city, clock)
        return self.window_wait(city, clock)

    def trip_days(self, base: int, stops: list[int]) -> int:
        """Whole days one truck is away on a route, since trucks are planned each morning."""
        clock, here = 8.5, base
        for city in stops:
            clock = self.plan_drive(here, city, clock)
            clock += self.plan_wait(city, clock) + 0.8
            here = city
        return max(1, math.ceil((self.plan_drive(here, base, clock) - 5) / 24))

    def staffed_between(self, w: Warehouse, start: float, end: float) -> float:
        """Hours between two moments when someone was at work at the docks."""
        total, hour = 0.0, start
        while hour < end - 1e-9:
            idle, _ = self._next_staffed(w, hour)
            hour += idle
            clock = hour % 24
            edge = 6 if clock < 6 else 14 if clock < 14 else 22 if clock < 22 else 30
            step = max(1e-3, min(end, hour - clock + edge) - hour)
            if hour < end:
                total += step
            hour += step
        return total

    def window_wait(self, city: int, hour: float) -> float:
        """Hours a truck must wait until the stores accept deliveries."""
        town = self.world.cities[city]
        clock = hour % 24
        if clock < town.window_open:
            return town.window_open - clock
        if clock >= town.window_close:
            return 24 - clock + town.window_open
        return 0.0

    def _start_trucks(self, wid: int) -> None:
        assert self.env is not None
        line = self._waiting.get(wid, [])
        while line and self._free[wid] > 0:
            trip = line.pop(0)
            self._free[wid] -= 1
            held = self.env.now - trip.created
            if held > 3:
                self._blame(trip, held, "every truck was already out, so it left late")
            trip.stage, trip.t0 = WAIT_DOCK, self.env.now
            self.env.process(self._trip(trip))

    def _deliver(self, trip: Trip, drop: Drop) -> None:
        assert self.env is not None
        c, now = self.company, self.env.now
        cases = drop.load.sum(axis=1)
        total = int(cases.sum())
        hours_late = now - drop.due
        on_time = hours_late <= 0
        in_full = total >= FULL_ENOUGH * drop.ordered
        if drop.contract >= 0:
            value = int((cases * self.std_cost).sum())
            c.ledger.post({L.COGS: value, L.INVENTORY: -value})
            self.contract_drops.append((drop.contract, total, now))
            self._tally["goods"] += value / 100
            self._tally["units"] += total
        else:
            days = self.day - int(trip.created // 24)
            if days:
                gone = self._age(drop.load, days)
                value = int((gone * self.std_cost).sum())
                if value:
                    c.ledger.post({L.SPOILAGE: value, L.INVENTORY: -value})
                self._tally["spoiled"] += float(gone.sum())
            c.pipeline[drop.city] -= cases
            c.store[drop.city] += drop.load
            self._on_hand[drop.city] += drop.load.sum(axis=1)
        self._tally["drops"] += 1
        self._tally["good_drops"] += on_time and in_full
        self._tally["late_drops"] += not on_time
        drop.load = np.zeros_like(drop.load)
        if hours_late > 1 and self._tally["late_told"] < 4:
            self._tally["late_told"] += 1
            why = trip.reason or "the plan was too tight"
            if hours_late > 10:
                why += ", then found the shops closed and had to wait"
            self.log(
                "warn", "late",
                f"Truck {trip.id} got to {self.city_name(drop.city)} "
                f"{hours_late + GRACE_HOURS:.0f} hours after plan because {why}.", drop.city,
            )  # fmt: skip

    def _inbound(self, i: Inbound) -> Proc:
        """One supplier order: get made, travel, queue at the dock, go on the shelf."""
        env = self.env
        assert env is not None
        w = self.company.warehouse(i.warehouse)
        if w is None:
            return
        if i.stage == PREPARING:
            yield env.timeout(max(0.0, i.t1 - env.now))
            i.stage, i.t0, i.t1 = MOVING, env.now, -1.0
        origin = self.world.suppliers[i.supplier].city
        parts = self.nets.by_mode(i.mode).segments(origin, w.city)
        while i.stage == MOVING and i.seg < len(parts):
            if i.t1 < 0:
                part = parts[i.seg]
                leave = env.now
                if part.link is not None:
                    leave, _ = self._departure(part, env.now)
                hours, _, _ = self._leg_hours(part, leave)
                i.t0, i.t1 = env.now, leave + hours * i.noise
            yield env.timeout(max(0.0, i.t1 - env.now))
            i.seg, i.t1 = i.seg + 1, -1.0
        if i.stage == MOVING:
            self._split_trailers(i, w)
        yield from self._use_dock(w, i, AT_DOCK, RECEIVING)
        w.stock[:, 0] += i.qty
        w.on_order -= i.qty
        self.company.inbound.remove(i)

    def _split_trailers(self, i: Inbound, w: Warehouse) -> None:
        """A big order arrives as several trailers, and each one needs a door."""
        assert self.env is not None
        late = self.env.now - i.expected
        if late > 20:
            name = self.world.suppliers[i.supplier].name
            self.log(
                "warn", "supplier",
                f"An order from {name} reached {self.city_name(w.city)} {late / 24:.1f} days later "
                "than usual. Safety stock is what covers you on days like this.", w.city,
            )  # fmt: skip
        trailers = max(1, math.ceil(float(i.qty @ self.unit) - 1e-9))
        full = i.qty.copy()
        i.qty = full * 1 // trailers
        i.volume = float(i.qty @ self.volume)
        given = i.qty.copy()
        for k in range(2, trailers + 1):
            upto = full * k // trailers
            child = Inbound(
                id=self._new_id(), warehouse=i.warehouse, supplier=i.supplier, qty=upto - given,
                mode=i.mode, noise=1.0, created=i.created, expected=i.expected, stage=AT_DOCK,
                t0=self.env.now, volume=float((upto - given) @ self.volume),
            )  # fmt: skip
            given = upto
            self.company.inbound.append(child)
            self.env.process(self._inbound(child))
        i.stage, i.t0 = AT_DOCK, self.env.now

    def _new_id(self) -> int:
        self.company.next_id += 1
        return self.company.next_id - 1

    # --- decisions made every morning ----------------------------------------------------

    def pick_supplier(self, product: int) -> int:
        """Supplier used for a product: your choice if it is working, else the cheapest one."""
        chosen = self.company.supplier[product]
        options = self.world.suppliers_of(product)
        gone = {s.target for s in self.active if s.kind == shocks.SUPPLIER_BUST}
        alive = [s for s in options if s.id not in gone]
        if any(s.id == chosen for s in alive):
            return chosen
        if not alive:
            return -1
        return min(alive, key=lambda s: (s.id in self._down, s.cost_index, s.id)).id

    def lead_days(self, w: Warehouse, supplier: int) -> tuple[float, float]:
        """Average and spread of the days between ordering and having the goods."""
        s = self.world.suppliers[supplier]
        travel = float(self.nets.by_mode(w.mode).hours[s.city, w.city]) / 24
        return s.lead_mean + travel + 0.4, math.hypot(s.lead_sd, 0.15 * travel + 0.2)

    def _order_from_suppliers(self, w: Warehouse) -> None:
        c = self.company
        on_hand = w.stock.sum(axis=1)
        orders: dict[int, IntArray] = {}
        for p, rule in enumerate(w.policies):
            position = int(on_hand[p] + w.on_order[p])
            if not c.carry[p] or rule.S <= 0 or position > rule.s:
                continue
            supplier = self.pick_supplier(p)
            if supplier < 0:
                continue
            need = rule.S - position
            if need > 0:
                orders.setdefault(supplier, np.zeros(self.world.p, dtype=np.int64))[p] = need
        if not orders:
            return
        used = float((on_hand + w.on_order) @ self.volume)
        asked = sum(float(q @ self.volume) for q in orders.values())
        room = w.spec.capacity_m3 - used
        if asked > room:
            shrink = max(0.0, room / asked)
            orders = {s: np.floor(q * shrink).astype(np.int64) for s, q in orders.items()}
            if self.day % 7 == 0:
                self.log(
                    "warn", "space",
                    f"The {self.city_name(w.city)} warehouse is nearly full, so orders were cut. "
                    "Lower the stock targets or build more space.", w.city,
                )  # fmt: skip
        rng = make_rng(self.world.seed, STREAM_SUPPLY, self.day, w.id)
        for sid, qty in sorted(orders.items()):
            if qty.sum() == 0:
                continue
            self._place_order(w, sid, qty, rng)

    def order_cost(self, w: Warehouse, supplier: int, qty: IntArray) -> tuple[int, int, int]:
        """Book value, price paid and freight for an order, all in cents."""
        s = self.world.suppliers[supplier]
        value = int((qty * self.std_cost).sum())
        paid = round(value * s.cost_index)
        loads = float(qty @ self.unit)
        per_load = float(self.nets.by_mode(w.mode).cost[s.city, w.city]) * self.fuel
        freight = L.cents(ORDER_FEE + per_load * max(loads, 0.35) * 1.15)
        return value, paid, freight

    def _place_order(self, w: Warehouse, sid: int, qty: IntArray, rng: np.random.Generator) -> None:
        assert self.env is not None
        c, s = self.company, self.world.suppliers[sid]
        value, paid, freight = self.order_cost(w, sid, qty)
        prep = float(rng.gamma((s.lead_mean / s.lead_sd) ** 2, s.lead_sd**2 / s.lead_mean))
        noise = float(rng.uniform(0.95, 1.25))
        stumble = rng.random() > s.reliability
        if c.ledger.cash - paid - freight < OVERDRAFT_LIMIT:
            if self.day % 3 == 0:
                self.log(
                    "bad", "cash",
                    f"{s.name} wants to be paid up front and you are out of cash, so nothing was "
                    f"ordered for {self.city_name(w.city)}. Take a loan or cut costs.", w.city,
                )  # fmt: skip
            return
        c.ledger.post({L.INVENTORY: value, L.PRICE_VARIANCE: paid - value, L.CASH: -paid})
        c.ledger.spend(L.FREIGHT_IN, freight)
        self._tally["operating"] += (freight + paid - value) / 100
        ready = self.env.now + prep * 24
        if stumble:
            ready += 72
            self.log("warn", "supplier", f"{s.name} mixed up an order. It ships 3 days late.")
        ready = max(ready, self._down.get(sid, 0) * 24.0)
        mean, _ = self.lead_days(w, sid)
        w.on_order += qty
        order = Inbound(
            id=self._new_id(), warehouse=w.id, supplier=sid, qty=qty, mode=w.mode, noise=noise,
            created=self.env.now, expected=self.env.now + mean * 24, t0=self.env.now, t1=ready,
        )  # fmt: skip
        c.inbound.append(order)
        self.env.process(self._inbound(order))

    def store_targets(self, w: Warehouse) -> FloatArray:
        """Stock each served store should be filled up to: one row per city in ``w.served``."""
        c = self.company
        cities = np.array(w.served, dtype=np.int64)
        mean, sigma = c.forecast[cities], c.sigma[cities]
        travel = np.ceil(self.nets.truck.hours[w.city, cities] / 24 + 0.3)
        cover = travel + w.route_every
        target = mean * (cover + w.store_days)[:, None] + 0.6 * sigma * np.sqrt(cover)[:, None]
        for p, life in self.life.items():
            # Fresh goods get a thin cushion: enough to reach the next truck and a little more.
            fresh = cover + min(w.store_days, 0.12 * life)
            limit = np.maximum(np.minimum(fresh, life * 0.75), travel + w.route_every)
            target[:, p] = np.minimum(target[:, p], mean[:, p] * limit)
        return np.asarray(np.ceil(target) * np.array(c.carry), dtype=np.float64)

    def due_routes(self, w: Warehouse, day: int) -> list[list[int]]:
        """Routes that run on ``day``."""
        return [r for k, r in enumerate(w.routes) if (day + k) % max(1, w.route_every) == 0]

    def _plan_trips(self, w: Warehouse, rng: np.random.Generator) -> None:
        """Decide what each store gets and pack it onto trucks, route by route."""
        jobs = [j for j in self.contract_requests() if j[1] == w.id]
        routes = self.due_routes(w, self.day)
        if not (routes or jobs) or (not w.served and not jobs):
            return
        if w.fleet <= 0:
            if self.day % 3 == 0:
                self.log(
                    "bad", "trucks",
                    f"The {self.city_name(w.city)} warehouse has no trucks, so nothing was sent. "
                    "Buy trucks on the Routes screen.", w.city,
                )  # fmt: skip
            return
        carts: list[tuple[int, IntArray, int, int]] = []  # city, load, ordered, contract
        for cid, _, city, product, cases in jobs:
            want = np.zeros(self.world.p, dtype=np.int64)
            want[product] = cases
            load = take_oldest(w.stock, np.minimum(want, w.stock.sum(axis=1)))
            if load.sum():
                self.contract_sent(cid, int(load.sum()))
                carts.append((city, load, cases, cid))
        due = [city for r in routes for city in r]
        packed: list[list[Drop]] = []
        for city, load, ordered, cid in carts:
            self._pack([(city, load, ordered)], packed, cid, fresh=True)
        if due:
            packed += self._store_loads(w, routes, sorted(set(due)))
        for drops in packed:
            self._launch(w, drops, rng)

    def _store_loads(
        self, w: Warehouse, routes: list[list[int]], due: list[int]
    ) -> list[list[Drop]]:
        c = self.company
        index = {city: k for k, city in enumerate(w.served)}
        due = [x for x in due if x in index]
        if not due:
            return []
        rows = [index[x] for x in due]
        target = self.store_targets(w)[rows].astype(np.int64)
        need = np.maximum(0, target - self._on_hand[due] - c.pipeline[due])
        small = (need @ self.unit) < 0.02  # not worth stopping for
        urgent = (self._on_hand[due] + c.pipeline[due] < 0.5 * target).any(axis=1)
        need[small & ~urgent] = 0
        have = w.stock.sum(axis=1)
        total = need.sum(axis=0)
        ratio = np.minimum(1.0, have / np.maximum(total, 1))
        send = np.floor(need * ratio[None, :]).astype(np.int64)
        left = {x: (send[k], need[k]) for k, x in enumerate(due) if send[k].sum() > 0}
        packed: list[list[Drop]] = []
        for route in routes:
            stops = [x for x in route if x in left]
            drops: list[Drop] = []
            room = 1.0
            for city in stops:
                cases, asked = left[city]
                size = float(cases @ self.unit)
                if size <= room + 1e-9:
                    part = cases
                    del left[city]
                else:
                    part = np.floor(cases * (room / size)).astype(np.int64)
                    left[city] = (cases - part, np.maximum(asked - part, 0))
                if part.sum() == 0:
                    continue
                ordered = int(asked.sum()) if city not in left else int(part.sum())
                drops.append(self._drop(w, city, part, ordered))
                room -= float(part @ self.unit)
            if drops:
                packed.append(drops)
        # Whatever did not fit goes on extra trucks.
        extra: list[tuple[int, IntArray, int]] = []
        for route in routes:
            for city in route:
                if city in left:
                    cases, asked = left.pop(city)
                    extra.append((city, take_oldest(w.stock, cases), int(asked.sum())))
                    c.pipeline[city] += cases
        self._pack(extra, packed, -1, fresh=True)
        return packed

    def _drop(self, w: Warehouse, city: int, cases: IntArray, ordered: int) -> Drop:
        self.company.pipeline[city] += cases
        return Drop(city, ordered, take_oldest(w.stock, cases), 0.0)

    def _pack(
        self,
        carts: list[tuple[int, IntArray, int]],
        packed: list[list[Drop]],
        contract: int,
        fresh: bool,
    ) -> None:
        """Fill new trucks one after another, splitting loads that are too big."""
        room = 0.0
        for city, load, ordered in carts:
            while load.sum() > 0:
                if room < 0.05 or fresh:
                    packed.append([])
                    room, fresh = 1.0, False
                size = float(load.sum(axis=1) @ self.unit)
                if size <= room + 1e-9:
                    part = load.copy()
                else:
                    part = np.floor(load * (room / size)).astype(np.int64)
                    if part.sum() == 0:
                        room = 0.0
                        continue
                load = load - part
                moved = int(part.sum())
                asked = moved if load.sum() > 0 else max(moved, ordered)
                ordered -= moved
                packed[-1].append(Drop(city, asked, part, 0.0, contract))
                room -= float(part.sum(axis=1) @ self.unit)

    def _launch(self, w: Warehouse, drops: list[Drop], rng: np.random.Generator) -> None:
        """Create the trip, promise arrival times and pay for the kilometres."""
        assert self.env is not None
        net = self.nets.truck
        stops = [w.city, *[d.city for d in drops], w.city]
        # Trucks load in waves. The promise allows for two waves; a longer line makes them late.
        wave = min(1, len(self._waiting[w.id]) // w.doors)
        clock = self.day * 24 + 8.5 + 2.0 * wave
        km = cost = 0.0
        breakdown = []
        for k, (a, b) in enumerate(itertools.pairwise(stops)):
            km += float(net.km[a, b])
            cost += float(net.cost[a, b])
            broken = rng.random() < float(net.km[a, b]) / 45_000 * self.difficulty
            breakdown.append(round(float(rng.uniform(3, 14)), 2) if broken else 0.0)
            if k < len(drops):
                clock = self.plan_drive(a, b, clock)
                clock += self.plan_wait(b, clock)
                drops[k].due = clock + GRACE_HOURS
                clock += 0.7
        load = sum((d.load for d in drops), np.zeros_like(drops[0].load)).sum(axis=1)
        noise = [round(float(x), 4) for x in rng.normal(1.0, 0.07, len(stops) - 1).clip(0.85, 1.4)]
        trip = Trip(
            id=self._new_id(), warehouse=w.id, drops=drops, noise=noise, breakdown=breakdown,
            created=self.env.now, volume=float(load @ self.volume),
        )  # fmt: skip
        self.company.trips.append(trip)
        self._waiting[w.id].append(trip)
        amount = L.cents(cost * self.fuel)
        self.company.ledger.spend(L.TRANSPORT, amount)
        self._tally["operating"] += amount / 100
        self._tally["km"] += km

    # --- contracts: replaced by the game layer ---------------------------------------------

    def contract_requests(self) -> list[tuple[int, int, int, int, int]]:
        """Contract loads to send today: contract, warehouse, city, product, cases."""
        return []

    def contract_sent(self, contract: int, cases: int) -> None:
        """Called when contract goods are put on a truck."""

    # --- end of day ----------------------------------------------------------------------

    def _pay_bills(self) -> None:
        c, book = self.company, self.company.ledger
        weekday = self.day % 7
        revenue_each = np.round(self.list_price * c.price * 100).astype(np.int64)
        sold = self._sold.sum(axis=0)
        revenue = int((sold * revenue_each).sum())
        goods = int((sold * self.std_cost).sum())
        if revenue:
            book.earn(L.SALES, revenue)
            book.post({L.COGS: goods, L.INVENTORY: -goods})
        running = labor = trucks = wear = 0.0
        for w in c.warehouses:
            rent = self.world.cities[w.city].rent_index
            stored = float(w.stock.sum(axis=1) @ self.volume)
            running += w.spec.daily_cost * rent + stored * STORAGE_PER_M3_DAY
            labor += roster_day_cost(w.roster, weekday)
            trucks += w.fleet * TRUCK_DAILY
            wear += w.spec.build_cost * rent / (15 * DAYS_PER_YEAR)
            truck_wear = min(w.truck_book, w.truck_book / (4 * DAYS_PER_YEAR))
            w.truck_book -= truck_wear
            wear += truck_wear
        ads = MARKETING_DAILY[c.marketing]
        for account, dollars in (
            (L.RENT, running), (L.LABOR, labor), (L.TRANSPORT, trucks), (L.MARKETING, ads),
            (L.OVERHEAD, OFFICE_DAILY),
        ):  # fmt: skip
            if dollars:
                book.spend(account, L.cents(dollars))
        if wear:
            book.post({L.DEPRECIATION_COST: L.cents(wear), L.DEPRECIATION: -L.cents(wear)})
        interest = L.daily_interest(book)
        if interest:
            book.spend(L.INTEREST, interest)
        self._tally["revenue"] += revenue / 100
        self._tally["goods"] += goods / 100
        self._tally["units"] += float(sold.sum())
        self._tally["operating"] += running + labor + trucks + ads + OFFICE_DAILY

    def _record(self) -> None:
        c = self.company
        asked = self._today.sum(axis=0)
        c.sales_history.append(asked)
        if len(c.sales_history) > 3 * DAYS_PER_YEAR:
            del c.sales_history[0]
        market = float((self.demand.expected(self.day).sum(axis=0) * self.list_price).sum())
        t = self._tally
        t["demand"], t["sold"] = float(asked.sum()), float(self._sold.sum())
        t["stock_value"] = c.ledger.balance[L.INVENTORY] / 100
        t["cash"] = c.ledger.cash / 100
        t["share"] = t["revenue"] / market if market else 0.0
        for key in KPI_KEYS:
            c.daily.setdefault(key, []).append(round(float(t[key]), 4))
        self.frames.append(self.frame())
        if len(self.frames) > DAYS_PER_YEAR:
            del self.frames[0]

    def stock_health(self) -> FloatArray:
        """Per city: 0 means shelves are empty, 1 means a comfortable amount. -1 is not served."""
        c = self.company
        served: BoolArray = np.array(c.server_of(self.world.n) >= 0)
        on_hand = c.store.sum(axis=2) if self.env is None else self._on_hand
        need = c.forecast * 3.0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(need > 0.05, np.minimum(1.0, on_hand / need), 1.0)
        weights = c.forecast * self.list_price[None, :] + 1e-9
        health = (ratio * weights).sum(axis=1) / weights.sum(axis=1)
        return np.asarray(np.where(served, health, -1.0), dtype=np.float64)

    def congestion_between(self, a: int, b: int) -> float:
        """How busy a road is today: 0 is empty, 0.3 is a serious jam."""
        storm = 0.25 if a in self._storm or b in self._storm else 0.0
        return (self._congestion[a] + self._congestion[b]) / 2 + storm

    def frame(self) -> dict[str, Any]:
        """A small picture of today, used by the replay viewer."""
        trucks = [
            [round(x), round(y)]
            for x, y in (self.position(t) for t in self.company.trips[:120] if t.stage != QUEUED)
        ]
        return {
            "day": self.day,
            "health": [round(float(x) * 100) for x in self.stock_health()],
            "bases": [w.city for w in self.company.warehouses],
            "trucks": trucks,
            "cash": round(self.company.ledger.cash / 100),
            "sold": self._tally["sold"],
            "demand": self._tally["demand"],
        }

    def position(self, t: Trip) -> tuple[float, float]:
        """Where a truck is on the map right now."""
        cities = self.world.cities
        w = self.company.warehouse(t.warehouse)
        base = w.city if w else t.drops[0].city
        here = t.drops[min(t.leg, len(t.drops)) - 1].city if t.leg else base
        if t.stage in (WAIT_WINDOW, UNLOADING):
            here = t.drops[t.leg].city
        if t.stage in (QUEUED, WAIT_DOCK, LOADING, WAIT_WINDOW, UNLOADING):
            return cities[here].x, cities[here].y
        goal = t.drops[t.leg].city if t.leg < len(t.drops) else base
        parts = self.nets.truck.segments(here, goal)
        if t.seg >= len(parts):
            return cities[goal].x, cities[goal].y
        nodes = parts[t.seg].nodes
        if t.stage == WAIT_DEPARTURE or t.t1 <= t.t0:
            return cities[nodes[0]].x, cities[nodes[0]].y
        done = min(1.0, max(0.0, (self.now - t.t0) / (t.t1 - t.t0))) * (len(nodes) - 1)
        k = min(int(done), len(nodes) - 2)
        a, b, f = cities[nodes[k]], cities[nodes[k + 1]], done - k
        return a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f

    def _explain_stockouts(self, lost: IntArray) -> None:
        """Say in plain words why the worst empty shelves happened."""
        value = lost * self.list_price[None, :]
        if value.sum() <= 0:
            return
        server = self.company.server_of(self.world.n)
        for flat in np.argsort(value, axis=None)[::-1][:3]:
            city, p = divmod(int(flat), self.world.p)
            missed = int(lost[city, p])
            if value[city, p] < 400 or missed < 0.25 * self._today[city, p]:
                break
            w = self.company.warehouse(int(server[city]))
            if w is None:
                continue
            self.log(
                "bad", "stockout",
                f"{self.city_name(city)} ran out of {self.world.products[p].name} and lost "
                f"{missed:,} sale{'s' if missed != 1 else ''} because {self._why_empty(w, city, p)}.", city,
            )  # fmt: skip

    def _why_empty(self, w: Warehouse, city: int, p: int) -> str:
        base = self.city_name(w.city)
        if w.stock[p].sum() == 0:
            coming = [i for i in self.company.inbound if i.warehouse == w.id and i.qty[p] > 0]
            if w.policies[p].S <= 0:
                return f"the {base} warehouse has no order rule for it"
            if not coming:
                return f"the {base} warehouse is empty and has nothing on order"
            if any(i.stage in (AT_DOCK, RECEIVING) for i in coming):
                return f"the goods are stuck in line at the {base} loading docks"
            if min(i.created for i in coming) > self.now - 72:
                return f"{base} reordered too late, so raise its reorder level"
            return f"{base} is still waiting for its supplier"
        for t in self.company.trips:
            if any(d.city == city and d.load[p].sum() > 0 for d in t.drops):
                if t.stage == QUEUED:
                    return f"its delivery is packed but {base} has no free truck"
                return f"its truck is still on the way ({t.reason or 'it left recently'})"
        if self._today[city, p] > 1.6 * max(1.0, self.company.forecast[city, p]):
            return "shoppers wanted far more than the forecast"
        return f"its shelf target was too low for the gap between trucks from {base}"


def roster_day_cost(roster: list[list[int]], weekday: int) -> float:
    """Wages in dollars for one day of a weekly roster."""
    total = 0.0
    for row in roster:
        shift = row[weekday]
        if shift != OFF:
            total += shift_pay(weekday, shift)
    return total


def shift_pay(weekday: int, shift: int) -> float:
    """Wages for one worker on one 8-hour shift."""
    pay = 8 * WAGE
    if shift == 2:
        pay *= NIGHT_PREMIUM
    if weekday >= 5:
        pay *= WEEKEND_PREMIUM
    return pay


def trucks_for(volume_per_day: float, hours_per_trip: float) -> int:
    """Rule of thumb: how many trucks keep up with a daily volume."""
    return max(1, math.ceil(volume_per_day / TRUCK_VOLUME_M3 * max(1.0, hours_per_trip / 18) * 1.2))
