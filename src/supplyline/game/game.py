"""One whole game: the world, your company, your rivals, contracts and the calendar."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from supplyline import codec
from supplyline.economy import ledger as L
from supplyline.game import advisor
from supplyline.game.contracts import (
    ACTIVE,
    BIDS,
    CANCELLED,
    DONE,
    LOST,
    OFFERED,
    Contract,
    WeekOrder,
    make_offers,
)
from supplyline.game.market import Offer, grow_brand, market_shares
from supplyline.game.rivals import Rival, RivalLeague, contract_chance
from supplyline.game.scenarios import GameConfig, Goal, length_days, scenario
from supplyline.sim.engine import Simulation, take_oldest
from supplyline.sim.state import (
    DOOR_PRICE,
    SIZES,
    TRUCK_PRICE,
    Company,
    Policy,
    Warehouse,
)
from supplyline.types import (
    DAYS_PER_QUARTER,
    DAYS_PER_YEAR,
    STREAM_CONTRACTS,
    FloatArray,
    Json,
    day_label,
    make_rng,
    many,
)
from supplyline.world import demand as shocks
from supplyline.world.demand import DemandModel, Shock
from supplyline.world.generate import generate_world
from supplyline.world.network import Networks
from supplyline.world.products import AGE_BUCKETS

AREAS = ("stock", "routes", "staff")
MODES = ("hand", "simple", "solver")
MODE_TEXT = {
    "hand": "You decide by hand",
    "simple": "A simple rule keeps it going",
    "solver": "The solver re-tunes it for you",
}


@dataclass(frozen=True, slots=True)
class Result:
    """What happened when you tried something."""

    ok: bool
    text: str


class GameSim(Simulation):
    """The simulation, connected to this game's contracts."""

    game: Game

    def contract_requests(self) -> list[tuple[int, int, int, int, int]]:
        """Contract goods that still have to leave."""
        return self.game.contract_loads()

    def contract_sent(self, contract: int, cases: int) -> None:
        """Note that goods are on a truck."""
        self.game.note_sent(contract, cases)


class Game:
    """A game in progress."""

    def __init__(self, config: GameConfig, _setup: bool = True) -> None:
        self.config = config
        self.world = generate_world(config.seed, config.cities)
        self.nets = Networks(self.world)
        self.demand = DemandModel(self.world, self._scripted(), config.shock_rate)
        self.company = Company(config.company, self.world.n, self.world.p)
        self.company.carry = [p in config.products for p in range(self.world.p)]
        self.sim = GameSim(self.world, self.nets, self.demand, self.company, 0, config.difficulty)
        self.sim.game = self
        self.league = RivalLeague(self.world, self.nets, self.demand, config.rivals, config.cash)
        self.contracts: list[Contract] = []
        self.next_contract = 1
        self.auto = dict.fromkeys(AREAS, "simple")
        self.share_history: list[list[float]] = []  # one row a week: you, then each rival
        self.route_basis: dict[int, list[float]] = {}
        self.roster_cache: dict[str, list[list[int]]] = {}
        self.over = ""  # why the game ended, or empty while it runs
        self.won_stars = 0
        self.tutorial_step = 0
        self._history: list[FloatArray] = list(self.demand.history(-DAYS_PER_YEAR, 0))
        if _setup:
            self._start_money()
            self._start_sites()

    # --- set-up --------------------------------------------------------------------------

    def _scripted(self) -> tuple[Shock, ...]:
        """Scripted surprises. A port strike with target -1 closes every mainland port."""
        out = []
        for s in self.config.shock_list():
            if s.kind == shocks.PORT_STRIKE and s.target < 0:
                ports = [c.id for c in self.world.cities if c.is_port and c.landmass == 0]
                out += [Shock(s.kind, s.start, s.end, p, s.size, s.text) for p in ports[:1]]
                out += [Shock(s.kind, s.start, s.end, p, s.size,
                              f"The strike also shut the port at {self.world.cities[p].name}.")
                        for p in ports[1:]]  # fmt: skip
            else:
                out.append(s)
        return tuple(out)

    def _start_money(self) -> None:
        book = self.company.ledger
        capital = L.cents(self.config.cash - self.config.loan)
        book.post({L.CASH: capital, L.CAPITAL: -capital}, L.FINANCING)
        if self.config.loan:
            amount = L.cents(self.config.loan)
            book.post({L.CASH: amount, L.LOANS: -amount}, L.FINANCING)
        self.start_worth = book.equity
        self.company.brand[:] = 0.25

    def _start_sites(self) -> None:
        w = self.world
        _, profit = advisor.yearly_volume(self)
        reach = np.exp(-self.nets.truck.hours / 6)
        pull = reach @ profit
        order = [int(c) for c in np.argsort(-pull) if w.cities[int(c)].landmass == 0]
        if self.config.start_where == "poor":
            order = order[len(order) // 2 :]
        chosen: list[int] = []
        for size in self.config.start_sites:
            near = [c for c in order if all(self.nets.truck.hours[c, o] > 3 for o in chosen)]
            chosen.append((near or order)[0])
            self.company.brand[self.nets.truck.hours[chosen[-1]] < 8] = 0.6
            self.open_warehouse(chosen[-1], size, gift=True)
        self._refresh_market()

    # --- calendar ------------------------------------------------------------------------

    @property
    def day(self) -> int:
        """Days since the game began."""
        return self.sim.day

    @property
    def quarter(self) -> int:
        """Quarter number, starting at 0."""
        return self.day // DAYS_PER_QUARTER

    @property
    def label(self) -> str:
        """Today's date in words."""
        return day_label(self.day)

    @property
    def last_day(self) -> int:
        """Day the game ends, or 0 when it never does."""
        return length_days(self.config)

    @property
    def mid_day(self) -> bool:
        """True while a day is only partly played."""
        return self.sim.env is not None

    def step_hour(self) -> None:
        """Play one hour. Midnight closes the day."""
        if self.over:
            return
        if self.sim.env is None:
            self.sim.begin_day()
        hour = int(self.sim.now) - self.sim.day * 24 + 1
        self.sim.run_until(hour)
        if hour >= 24:
            self._finish_day()

    def step_day(self) -> None:
        """Play to the end of the present day."""
        if self.over:
            return
        if self.sim.env is None:
            self.sim.begin_day()
        self.sim.run_until(24)
        self._finish_day()

    def advance(self, days: int, tick: Callable[[int, int], bool | None] | None = None) -> int:
        """Play several days. ``tick`` is told the progress and may return True to stop."""
        done = 0
        for k in range(days):
            if self.over:
                break
            self.step_day()
            done += 1
            if tick is not None and tick(k + 1, days):
                break
        return done

    def days_left_in_quarter(self) -> int:
        """Days until the next quarterly report."""
        return DAYS_PER_QUARTER - self.day % DAYS_PER_QUARTER

    def _finish_day(self) -> None:
        self.sim.end_day()
        self._history.append(self.demand.actual(self.day - 1).sum(axis=0))
        self._settle_contracts()
        if self.day % 7 == 0:
            self._week()
        if self.day % DAYS_PER_QUARTER == 0:
            self._close_quarter()
        self._check_end()

    def market_history(self) -> FloatArray:
        """Region-wide demand per product: one row per day, going back before you started."""
        return np.array(self._history[-3 * DAYS_PER_YEAR :])

    # --- weekly and quarterly work ---------------------------------------------------------

    def my_offer(self) -> Offer:
        """What you offer shoppers now."""
        c, n = self.company, self.world.n
        server = c.server_of(n)
        base = {w.id: w.city for w in c.warehouses}
        hours = np.array([
            float(self.nets.truck.hours[base[int(s)], j]) if s >= 0 else 999.0
            for j, s in enumerate(server)
        ])  # fmt: skip
        active = (server >= 0).astype(np.float64)
        return Offer(c.price, c.fill_seen, hours, c.brand, float(c.marketing), active)

    def _refresh_market(self) -> list[FloatArray]:
        offers = [self.my_offer(), *(self.league.offer(r) for r in self.league.rivals)]
        shares = market_shares(self.world, offers)
        self.sim.share = shares[0]
        advisor.refresh_forecast(self)
        return shares

    def _week(self) -> None:
        c, offer = self.company, self.my_offer()
        c.brand = grow_brand(c.brand, offer.active, c.fill_seen, float(c.marketing))
        shares = self._refresh_market()
        self.league.week(self.day, shares[1:])
        mine = float(np.mean(c.daily["share"][-7:])) if c.daily.get("share") else 0.0
        self.share_history.append(
            [round(mine, 5), *(round(r.share, 5) for r in self.league.rivals)]
        )
        offers = make_offers(self.world, self.demand.base, self.day // 7, self.next_contract, 1.0)
        for o in offers:
            if c.carry[o.product]:
                self.contracts.append(o)
                self.sim.log("info", "contract", f"New deal on the contracts board: {o.firm} wants "
                             f"{o.cases:,} cases of {self.world.products[o.product].name} a week "
                             f"in {self.world.cities[o.city].name}.", o.city)  # fmt: skip
        self.next_contract += len(offers)
        self.contracts = [k for k in self.contracts if k.status != OFFERED or k.expires > self.day]
        self.manage()

    def manage(self, everything: bool = False) -> None:
        """Let the simple rules or the solvers look after the areas you do not run by hand."""
        week = self.day // 7
        for w in self.company.warehouses:
            stock, routes, staff = (self.auto[a] for a in AREAS)
            if stock != "hand" and (everything or stock == "simple" or week % 2 == 0):
                advisor.tune_stock(self, w, stock)
            if routes != "hand" and (everything or self._routes_are_stale(w)):
                method = "ortools" if routes == "solver" else "nearest"
                advisor.plan_routes(self, w, method, limit=8.0, fixed=40)
                self.route_basis[w.id] = [
                    float(advisor.expected_loads(self, w).sum()), float(sum(w.served))
                ]  # fmt: skip
            if routes != "hand":
                self._match_fleet(w)
            if staff != "hand" and (everything or week % 4 == 0 or not w.roster):
                advisor.set_staff(self, w, staff)

    def _routes_are_stale(self, w: Warehouse) -> bool:
        old = self.route_basis.get(w.id)
        if old is None or not w.routes:
            return True
        load = float(advisor.expected_loads(self, w).sum())
        return old[1] != float(sum(w.served)) or abs(load - old[0]) > 0.18 * max(old[0], 0.2)

    def _match_fleet(self, w: Warehouse) -> None:
        need = advisor.trucks_needed(self, w)
        if w.fleet < need:
            spare = int(max(0.0, self.company.ledger.cash / 100 - 100_000) // TRUCK_PRICE)
            count = min(need - w.fleet, spare if w.fleet >= 2 else max(spare, 2 - w.fleet))
            if count > 0:
                self.set_fleet(w.id, w.fleet + count, quiet=True)
        elif w.fleet > need * 1.35 + 1:
            self.set_fleet(w.id, need + 1, quiet=True)

    def _close_quarter(self) -> None:
        c = self.company
        q = self.day // DAYS_PER_QUARTER - 1
        statement = c.ledger.close_quarter(q)
        statement.kpis = self.kpis(DAYS_PER_QUARTER)
        word = "profit" if statement.profit >= 0 else "loss"
        self.sim.log(
            "good" if statement.profit >= 0 else "bad", "quarter",
            f"Quarter {q % 4 + 1} is over: a {word} of ${abs(statement.profit) // 100:,}. "
            "See the Money screen for the full report.",
        )  # fmt: skip
        for line in self.league.quarter(self.day, self.my_offer(), [w.city for w in c.warehouses]):
            self.sim.log("info", "rival", line)
        self._refresh_market()

    def _check_end(self) -> None:
        book = self.company.ledger
        if book.cash < -1_500_000_00 or (book.equity < -500_000_00 and self.day % 7 == 0):
            self.over = "bankrupt"
            self.sim.log("bad", "end", "The bank closed your company because it ran out of money.")
        elif self.last_day and self.day >= self.last_day:
            self.over = "finished"
            self.won_stars = self.stars()
            self.sim.log("good", "end", f"Time is up! You earned {self.won_stars} of 3 stars.")

    # --- goals and numbers -----------------------------------------------------------------

    def goals(self) -> tuple[Goal, ...]:
        """Targets for this game."""
        if self.config.mode == "campaign":
            return scenario(self.config.scenario).goals
        if self.config.mode == "daily":
            return (Goal("fill", 0.9), Goal("profit", 250_000), Goal("otif", 0.9))
        return ()

    def stars(self) -> int:
        """Goals met right now."""
        return sum(g.met(self.metric(g.metric)) for g in self.goals())

    def score(self) -> int:
        """Leaderboard points: growth, service and stars."""
        growth = (self.company.ledger.equity - self.start_worth) / 100
        k = self.kpis(self.day or 1)
        points = growth / 5_000 + 600 * k["fill"] + 400 * k["otif"] + 500 * self.stars()
        return max(0, round(points)) if self.over != "bankrupt" else 0

    def metric(self, name: str) -> float:
        """Value used by a goal."""
        c = self.company
        k = self.kpis(self.day or 1)
        if name in ("fill", "otif", "spoilage") and not k["units"]:
            return float(name == "spoilage")  # an idle company has not earned these stars
        if name == "profit":
            return c.ledger.retained / 100
        if name == "net_worth":
            return c.ledger.equity / 100
        if name == "loans":
            return c.ledger.loans / 100
        if name == "cities":
            return float((c.server_of(self.world.n) >= 0).sum())
        if name == "contracts":
            return float(sum(x.status in (ACTIVE, DONE) for x in self.contracts))
        if name == "share":
            return self.kpis(28)["share"]
        if name == "beat_rivals":
            best = max((r.share for r in self.league.rivals), default=0.0)
            return float(self.kpis(28)["share"] > best)
        return k[name]

    def kpis(self, days: int) -> dict[str, float]:
        """Key numbers over the last ``days`` days."""
        d = self.company.daily
        if not d.get("demand"):
            return {"fill": 1.0, "otif": 1.0, "turns": 0.0, "cost_unit": 0.0, "share": 0.0,
                    "spoilage": 0.0, "cash": self.company.ledger.cash / 100, "units": 0.0,
                    "revenue": 0.0, "stock": 0.0}  # fmt: skip
        s = {key: float(np.sum(v[-days:])) for key, v in d.items()}
        count = min(days, len(d["demand"]))
        stock = s["stock_value"] / count
        return {
            "fill": s["sold"] / s["demand"] if s["demand"] else 1.0,
            "otif": s["good_drops"] / s["drops"] if s["drops"] else 1.0,
            "turns": s["goods"] / count * DAYS_PER_YEAR / stock if stock > 0 else 0.0,
            "cost_unit": s["operating"] / s["units"] if s["units"] else 0.0,
            "share": s["share"] / count,
            "spoilage": s["spoiled"] / s["units"] if s["units"] else 0.0,
            "cash": d["cash"][-1], "units": s["units"], "revenue": s["revenue"], "stock": stock,
        }  # fmt: skip

    # --- decisions ---------------------------------------------------------------------------

    def _say(
        self, text: str, level: str = "good", kind: str = "decision", city: int = -1
    ) -> Result:
        self.sim.log(level, kind, text, city)
        return Result(True, text)

    def build_cost(self, city: int, size: str) -> float:
        """Price of a new building, in dollars."""
        return SIZES[size].build_cost * self.world.cities[city].rent_index

    def open_warehouse(self, city: int, size: str = "M", gift: bool = False) -> Result:
        """Build a warehouse, hire a crew, buy trucks and fill it with opening stock."""
        c, name = self.company, self.world.cities[city].name
        if self.mid_day:
            return Result(False, "Finish the day first: press d.")
        if any(w.city == city for w in c.warehouses):
            return Result(False, f"You already have a warehouse in {name}.")
        cost = self.build_cost(city, size)
        if not gift and c.ledger.cash < L.cents(cost + 2 * TRUCK_PRICE):
            return Result(
                False, f"That needs ${cost + 2 * TRUCK_PRICE:,.0f} for the building and two "
                "trucks, and you have less. Try a smaller size, or take a loan on the Money screen."
            )  # fmt: skip
        amount = L.cents(cost)
        if gift:
            c.ledger.post({L.BUILDINGS: amount, L.CAPITAL: -amount})
            self.start_worth += amount
        else:
            c.ledger.spend(L.BUILDINGS, amount, L.INVESTING)
        p = self.world.p
        w = Warehouse(
            id=c.next_warehouse, city=city, size=size, opened=self.day,
            stock=np.zeros((p, AGE_BUCKETS), dtype=np.int64),
            on_order=np.zeros(p, dtype=np.int64), policies=[Policy() for _ in range(p)],
        )  # fmt: skip
        c.next_warehouse += 1
        c.warehouses.append(w)
        self.assign_cities()
        self._refresh_market()
        kept = dict(self.auto)
        for area in AREAS:  # even hand-run areas need sensible starting values
            if self.auto[area] == "hand":
                self.auto[area] = "simple"
        self._set_up(w)
        self.auto = kept
        self._opening_stock(w)
        return self._say(
            f"Opened a {SIZES[size].label.lower()} warehouse in {name}. It serves "
            f"{many(len(w.served), 'city')} with {many(w.fleet, 'truck')} and "
            f"{many(len(w.roster), 'worker')}.", city=city
        )  # fmt: skip

    def _set_up(self, w: Warehouse) -> None:
        advisor.tune_stock(self, w, self.auto["stock"])
        advisor.plan_routes(
            self, w, "ortools" if self.auto["routes"] == "solver" else "nearest", 8.0, 40
        )
        self.route_basis[w.id] = [
            float(advisor.expected_loads(self, w).sum()), float(sum(w.served))
        ]  # fmt: skip
        self._match_fleet(w)
        advisor.set_staff(self, w, self.auto["staff"])

    def _opening_stock(self, w: Warehouse) -> None:
        """Suppliers fill the new building and its stores once, for the normal price."""
        c = self.company
        want = np.array([rule.S for rule in w.policies], dtype=np.int64)
        shops = self.sim.store_targets(w).astype(np.int64) if w.served else None
        have = c.store[w.served].sum(axis=2) if w.served else None
        gap = np.maximum(0, shops - have) if shops is not None and have is not None else None
        total = want + (gap.sum(axis=0) if gap is not None else 0)
        value = int((total * self.sim.std_cost).sum())
        budget = max(0, int(c.ledger.cash * 0.55))
        if value > budget:
            shrink = budget / max(1, value)
            want = np.floor(want * shrink).astype(np.int64)
            gap = np.floor(gap * shrink).astype(np.int64) if gap is not None else None
        if gap is not None:
            c.store[w.served, :, 0] += gap
            want = want + 0
        w.stock[:, 0] += want
        total = want + (gap.sum(axis=0) if gap is not None else 0)
        value = int((total * self.sim.std_cost).sum())
        c.ledger.spend(L.INVENTORY, value)

    def close_warehouse(self, wid: int) -> Result:
        """Shut a warehouse. The building, trucks and goods are sold at a discount."""
        c, w = self.company, self.company.warehouse(wid)
        if w is None:
            return Result(False, "That warehouse is already closed.")
        if self.mid_day:
            return Result(False, "Finish the day first: press d.")
        self.set_fleet(wid, 0, quiet=True)
        cost = L.cents(self.build_cost(w.city, w.size))
        worn = min(cost, round(cost * (self.day - w.opened) / (15 * DAYS_PER_YEAR)))
        price = round((cost - worn) * 0.75)
        c.ledger.post(
            {L.CASH: price, L.BUILDINGS: -cost, L.DEPRECIATION: worn,
             L.DEPRECIATION_COST: cost - worn - price}, L.INVESTING,
        )  # fmt: skip
        goods = w.stock.sum(axis=1)
        for t in [t for t in c.trips if t.warehouse == wid]:
            for d in t.drops:
                cases = d.load.sum(axis=1)
                goods = goods + cases
                if d.contract < 0:
                    c.pipeline[d.city] -= cases
                else:
                    self.note_sent(d.contract, -int(cases.sum()))
            c.trips.remove(t)
        for i in [i for i in c.inbound if i.warehouse == wid]:
            goods = goods + i.qty
            c.inbound.remove(i)
        value = int((goods * self.sim.std_cost).sum())
        cash = round(value * 0.7)
        c.ledger.post({L.CASH: cash, L.INVENTORY: -value, L.PRICE_VARIANCE: value - cash})
        c.warehouses.remove(w)
        self.route_basis.pop(wid, None)
        self.assign_cities()
        self._refresh_market()
        self.manage(everything=True)
        return self._say(
            f"Closed the {self.world.cities[w.city].name} warehouse. The building, trucks and "
            f"goods brought in ${(price + cash) // 100:,}.", "warn", city=w.city,
        )  # fmt: skip

    def assign_cities(self) -> None:
        """Let each city be served by the warehouse that does it most cheaply."""
        server = advisor.best_assignment(self)
        for w in self.company.warehouses:
            w.served = [int(j) for j in np.nonzero(server == w.id)[0]]

    def toggle_city(self, city: int, wid: int | None) -> Result:
        """Serve a city from the given warehouse, or stop serving it when ``wid`` is None."""
        if self.mid_day:
            return Result(False, "Finish the day first: press d.")
        name = self.world.cities[city].name
        for w in self.company.warehouses:
            if city in w.served:
                w.served.remove(city)
                w.routes = [r2 for r in w.routes if (r2 := [x for x in r if x != city])]
        self.company.fill_seen[city] = max(0.8, self.company.fill_seen[city])
        if wid is None:
            self._refresh_market()
            return self._say(f"Stopped serving {name}.", "warn", city=city)
        target = self.company.warehouse(wid)
        if target is None:
            return Result(False, "Pick a warehouse first.")
        target.served = sorted([*target.served, city])
        target.routes.append([city])
        self._refresh_market()
        self.manage(everything=True)
        base = self.world.cities[target.city].name
        return self._say(f"{name} is now served from {base}.", city=city)

    def set_fleet(self, wid: int, count: int, quiet: bool = False) -> Result:
        """Buy or sell trucks until the warehouse has ``count``."""
        c, w = self.company, self.company.warehouse(wid)
        if w is None or count < 0:
            return Result(False, "That is not possible.")
        name = self.world.cities[w.city].name
        change = count - w.fleet
        if change > 0:
            cost = L.cents(change * TRUCK_PRICE)
            if c.ledger.cash - cost < -200_000_00:
                return Result(
                    False, f"{many(change, 'truck')} cost ${cost // 100:,} and you lack the cash."
                )
            c.ledger.spend(L.TRUCKS, cost, L.INVESTING)
            w.truck_book += change * TRUCK_PRICE
            text = f"Bought {many(change, 'truck')} for {name}, for ${cost // 100:,}."
        elif change < 0:
            gross = L.cents(-change * TRUCK_PRICE)
            part = w.truck_book * -change / w.fleet
            book = min(gross, L.cents(part))
            cash = round(book * 0.8)
            c.ledger.post(
                {L.CASH: cash, L.TRUCKS: -gross, L.DEPRECIATION: gross - book,
                 L.DEPRECIATION_COST: book - cash}, L.INVESTING,
            )  # fmt: skip
            w.truck_book -= part
            text = f"Sold {many(-change, 'truck')} from {name} for ${cash // 100:,}."
        else:
            return Result(True, f"{name} already has {many(count, 'truck')}.")
        w.fleet = count
        return Result(True, text) if quiet else self._say(text, city=w.city)

    def add_door(self, wid: int) -> Result:
        """Build one more loading door."""
        c, w = self.company, self.company.warehouse(wid)
        if w is None:
            return Result(False, "Open a warehouse first.")
        if self.mid_day:
            return Result(False, "Finish the day first: press d.")
        if w.extra_doors >= w.spec.doors:
            return Result(False, "There is no wall left for another door in this building.")
        cost = L.cents(DOOR_PRICE)
        if c.ledger.cash < cost:
            return Result(False, f"A new door costs ${DOOR_PRICE:,.0f} and you lack the cash.")
        # Door work counts as a running cost, so it needs no wear-and-tear bookkeeping later.
        c.ledger.spend(L.RENT, cost)
        w.extra_doors += 1
        name = self.world.cities[w.city].name
        return self._say(f"{name} now has {w.doors} loading doors.", city=w.city)

    def set_price(self, product: int, level: float) -> Result:
        """Set a shelf price as a multiple of the normal price."""
        self.company.price[product] = round(min(1.5, max(0.6, level)), 3)
        self._refresh_market()
        item = self.world.products[product]
        price = item.price * float(self.company.price[product])
        return Result(True, f"{item.name} now sells for ${price:,.2f} a case.")

    def set_carry(self, product: int, on: bool) -> Result:
        """Start or stop selling a product. Stopping clears its stock at 70% of cost."""
        c, name = self.company, self.world.products[product].name
        if self.mid_day:
            return Result(False, "Finish the day first: press d.")
        if not on and sum(c.carry) <= 1:
            return Result(False, "You need at least one product to sell.")
        c.carry[product] = on
        text = f"You now sell {name}."
        if not on:
            cases = int(c.store[:, product].sum())
            c.store[:, product] = 0
            for w in c.warehouses:
                cases += int(w.stock[product].sum())
                w.stock[product] = 0
                w.policies[product] = Policy()
            value = cases * int(self.sim.std_cost[product])
            cash = round(value * 0.7)
            c.ledger.post({L.CASH: cash, L.INVENTORY: -value, L.PRICE_VARIANCE: value - cash})
            text = f"You stopped selling {name} and cleared {cases:,} cases for ${cash // 100:,}."
        self._refresh_market()
        self.manage(everything=True)
        return self._say(text)

    def set_marketing(self, level: int) -> Result:
        """Choose how much to advertise, 0 to 3."""
        self.company.marketing = min(3, max(0, level))
        words = ("no ads", "local ads", "regional ads", "ads everywhere")
        return Result(True, f"Marketing is now: {words[self.company.marketing]}.")

    def set_policy(self, wid: int, product: int, s: int, big_s: int, kind: str = "sS") -> Result:
        """Set an order rule by hand."""
        w = self.company.warehouse(wid)
        if w is None:
            return Result(False, "Open a warehouse first.")
        if not 0 <= s < big_s:
            return Result(False, "The reorder level must be below the order-up-to level.")
        w.policies[product] = Policy(kind, int(s), int(big_s), by_hand=True)
        name = self.world.products[product].name
        return self._say(f"New rule for {name}: at {s:,} cases, order back up to {big_s:,}.")

    def set_auto(self, area: str, mode: str) -> Result:
        """Choose who looks after an area: you, a simple rule or the solver."""
        if area not in AREAS or mode not in MODES:
            return Result(False, "Unknown setting.")
        self.auto[area] = mode
        if mode != "hand" and not self.mid_day:
            if area == "stock":
                for w in self.company.warehouses:
                    for rule in w.policies:
                        rule.by_hand = False
            self.manage(everything=True)
        return self._say(f"{area.capitalize()}: {MODE_TEXT[mode].lower()}.")

    def borrow(self, dollars: float) -> Result:
        """Take a loan."""
        book = self.company.ledger
        room = L.loan_limit(book.equity) - book.loans
        amount = L.cents(dollars)
        if amount <= 0 or amount > room:
            return Result(False, f"The bank will lend you up to ${max(0, room) // 100:,} more.")
        book.post({L.CASH: amount, L.LOANS: -amount}, L.FINANCING)
        rate = L.loan_rate(book.loans, book.equity)
        return self._say(f"Borrowed ${dollars:,.0f}. Interest is now {100 * rate:.1f}% a year.")

    def repay(self, dollars: float) -> Result:
        """Pay back part of the loans."""
        book = self.company.ledger
        amount = min(L.cents(dollars), book.loans)
        if amount <= 0:
            return Result(False, "You have no loans to repay.")
        if book.cash < amount:
            return Result(False, "You do not have that much cash.")
        book.post({L.CASH: -amount, L.LOANS: amount}, L.FINANCING)
        return self._say(f"Repaid ${amount // 100:,} of your loans.")

    # --- contracts -----------------------------------------------------------------------------

    def bid(self, contract_id: int, level: str) -> Result:
        """Bid on a contract with a low, fair or high price. The retailer answers at once."""
        k = next((x for x in self.contracts if x.id == contract_id), None)
        if k is None or k.status != OFFERED:
            return Result(False, "That deal is no longer open.")
        if not self.company.warehouses:
            return Result(False, "Open a warehouse first, so there is somewhere to ship from.")
        ratio = BIDS[level]
        chance = contract_chance(ratio, self.kpis(28)["otif"]) if self.league.rivals else 0.95
        roll = float(make_rng(self.config.seed, STREAM_CONTRACTS, 1000 + k.id).random())
        if roll > chance:
            k.status = LOST
            return Result(True, f"{k.firm} picked a rival's bid. A lower price or better on-time "
                          "record wins more often.")  # fmt: skip
        k.status = ACTIVE
        k.price = round(k.price * ratio, 2)
        k.start = (self.day // 7 + 2) * 7  # a week or so to get ready
        for week in range(k.weeks):
            due = (k.start + week * 7 + k.days_allowed) * 24 + 20
            k.orders.append(WeekOrder(float(due), k.cases))
        return self._say(
            f"You won the {k.firm} deal: {k.cases:,} cases a week for {k.weeks} weeks at "
            f"${k.price:,.2f} each.", city=k.city,
        )  # fmt: skip

    def _contract_base(self, k: Contract) -> Warehouse | None:
        bases = self.company.warehouses
        return min(bases, key=lambda w: float(self.nets.truck.hours[w.city, k.city]), default=None)

    def contract_rate(self, wid: int, product: int) -> float:
        """Cases a day this warehouse must ship for contracts."""
        total = 0.0
        for k in self.contracts:
            if k.status == ACTIVE and k.product == product:
                w = self._contract_base(k)
                if w is not None and w.id == wid:
                    total += k.cases / 7
        return total

    def contract_loads(self) -> list[tuple[int, int, int, int, int]]:
        """Contract goods to load today: contract, warehouse, city, product, cases."""
        out = []
        now = self.day * 24
        for k in self.contracts:
            if k.status != ACTIVE or self.day < k.start:
                continue
            w = self._contract_base(k)
            open_orders = [o for o in k.orders if not o.settled and o.sent < o.cases
                           and o.due - k.days_allowed * 24 - 20 <= now]  # fmt: skip
            missing = sum(o.cases - o.sent for o in open_orders)
            if w is not None and missing > 0:
                out.append((k.id, w.id, k.city, k.product, missing))
        return out

    def note_sent(self, contract: int, cases: int) -> None:
        """Mark goods as on the road (negative cases take that back)."""
        k = next((x for x in self.contracts if x.id == contract), None)
        if k is None:
            return
        orders = [o for o in k.orders if not o.settled]
        for o in orders if cases > 0 else orders[::-1]:
            step = min(cases, o.cases - o.sent) if cases > 0 else max(cases, -o.sent + o.delivered)
            o.sent += step
            cases -= step

    def _settle_contracts(self) -> None:
        book = self.company.ledger
        now = self.day * 24
        by_id = {k.id: k for k in self.contracts}
        for cid, cases, hour in self.sim.contract_drops:
            k = by_id.get(cid)
            if k is None:
                continue
            pay = L.cents(k.price * cases)
            book.earn(L.CONTRACT_SALES, pay)
            k.earned += pay / 100
            for o in k.orders:
                step = min(cases, o.cases - o.delivered)
                if step > 0:
                    o.delivered += step
                    if hour > o.due:
                        o.late += step
                    cases -= step
        self.sim.contract_drops.clear()
        for k in self.contracts:
            if k.status != ACTIVE:
                continue
            for o in k.orders:
                if o.settled or o.due > now:
                    continue
                o.settled = True
                missing = o.cases - o.delivered + o.late
                if missing > 0:
                    fine = L.cents(k.penalty * missing)
                    book.spend(L.PENALTIES, fine)
                    k.fined += fine / 100
                    self.sim.log(
                        "bad", "contract",
                        f"{k.firm} fined you ${fine // 100:,} because {missing:,} cases of "
                        f"{self.world.products[k.product].name} did not arrive by the deadline.",
                        k.city,
                    )  # fmt: skip
            if all(o.settled for o in k.orders):
                k.status = DONE
                self.sim.log("good", "contract", f"The {k.firm} contract is finished. It paid "
                             f"${k.earned:,.0f}, minus ${k.fined:,.0f} in fines.",
                             k.city)  # fmt: skip

    def cancel_contract(self, contract_id: int) -> Result:
        """Walk away from a contract for a fee of two weeks of penalties."""
        k = next((x for x in self.contracts if x.id == contract_id), None)
        if k is None or k.status != ACTIVE:
            return Result(False, "That contract is not running.")
        fee = L.cents(k.penalty * k.cases * 2)
        self.company.ledger.spend(L.PENALTIES, fee)
        k.fined += fee / 100
        k.status = CANCELLED
        return self._say(f"Cancelled the {k.firm} deal for a fee of ${fee // 100:,}.", "warn")

    # --- saving ----------------------------------------------------------------------------------

    def to_json(self) -> Json:
        """Turn the whole game into plain data. Only call this between days."""
        if self.mid_day:
            self.step_day()
        return {
            "config": self.config.to_json(), "world": self.world.fingerprint(), "day": self.day,
            "company": self.company.to_json(), "share": codec.pack(self.sim.share),
            "rivals": [r.to_json() for r in self.league.rivals],
            "contracts": [k.to_json() for k in self.contracts],
            "next_contract": self.next_contract, "auto": self.auto,
            "share_history": self.share_history,
            "route_basis": {str(k): v for k, v in self.route_basis.items()},
            "over": self.over, "won_stars": self.won_stars, "start_worth": self.start_worth,
            "tutorial_step": self.tutorial_step, "frames": self.sim.frames,
        }  # fmt: skip

    @classmethod
    def from_json(cls, data: Json) -> Game:
        """Rebuild a saved game."""
        game = cls(GameConfig(**data["config"]), _setup=False)
        if game.world.fingerprint() != data["world"]:
            raise ValueError("This save was made with a different map generator.")
        game.company = Company.from_json(data["company"])
        game.sim.company = game.company
        game.sim.day = data["day"]
        game.sim.now = float(data["day"] * 24)
        game.sim.share = codec.floats(data["share"])
        game.sim.frames = data["frames"]
        game.sim.active = game.demand.shocks(max(0, data["day"] - 1))
        game.league.rivals = [Rival.from_json(r) for r in data["rivals"]]
        game.contracts = [Contract.from_json(k) for k in data["contracts"]]
        for key in ("next_contract", "auto", "share_history", "over", "won_stars", "start_worth",
                    "tutorial_step"):  # fmt: skip
            setattr(game, key, data[key])
        game.route_basis = {int(k): v for k, v in data["route_basis"].items()}
        game._history += list(game.demand.history(0, data["day"]))
        return game

    def summary(self) -> dict[str, Any]:
        """A few facts for the save list."""
        name = {"campaign": "Campaign", "daily": "Daily challenge"}.get(self.config.mode, "Sandbox")
        if self.config.mode == "campaign":
            name = f"Campaign {self.config.scenario}: {scenario(self.config.scenario).name}"
        return {
            "title": name, "label": self.label, "cash": self.company.ledger.cash // 100,
            "day": self.day, "seed": self.config.seed, "over": self.over,
        }  # fmt: skip


__all__ = ["AREAS", "MODES", "MODE_TEXT", "Game", "GameSim", "Result", "take_oldest"]
