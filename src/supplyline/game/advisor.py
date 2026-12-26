"""Turns the state of a game into solver problems, and solver answers back into decisions."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from supplyline.sim.engine import (
    DOOR_MARGIN,
    ORDER_FEE,
    PLAN_SLACK,
    STORAGE_PER_M3_DAY,
    shift_pay,
)
from supplyline.sim.state import (
    M3_PER_WORKER_HOUR,
    MAX_CREW,
    SIZES,
    TRUCK_DAILY,
    TRUCK_PRICE,
    Policy,
    Warehouse,
)
from supplyline.solvers import facility, forecasting, inventory, queueing, routing, workforce
from supplyline.solvers.echelon import EchelonProblem
from supplyline.types import DAYS_PER_YEAR, FloatArray, IntArray
from supplyline.world.model import TRUCK_VOLUME_M3

if TYPE_CHECKING:
    from supplyline.game.game import Game

HOLDING_RATE = 0.22  # yearly cost of money tied up in stock, plus damage and insurance
STOCK_DAYS = 21.0  # rough days of stock used to turn sales into warehouse space
MILK_RUN = 0.8  # a shared route costs about this much of separate out-and-back trips
VAN_SHARE = 0.4


# --- forecasting ---------------------------------------------------------------------------------


def refresh_forecast(game: Game) -> None:
    """Update expected daily sales per city and product from the region's demand history."""
    c, day = game.company, game.day
    history = game.market_history()
    start = day - len(history)
    regional = np.zeros(game.world.p)
    for method in set(c.forecast_method):
        cols = [p for p, m in enumerate(c.forecast_method) if m == method]
        guess = forecasting.forecast(method, history[:, cols], 14, start)
        regional[cols] = guess.mean(axis=0)
    split = game.demand.base / game.demand.base.sum(axis=0)[None, :]
    c.forecast = regional[None, :] * split * game.sim.share * np.array(c.carry)[None, :]
    miss = 0.16 * c.forecast
    c.sigma = np.sqrt(np.maximum(c.forecast, 0) + miss**2)


# --- sites ---------------------------------------------------------------------------------------


@dataclass(slots=True)
class SitePlan:
    """A facility problem for this game, plus the names of its rows."""

    problem: facility.FacilityProblem
    current: list[int]  # rows that are your present warehouses


def full_share(game: Game) -> FloatArray:
    """Share you could expect in every city once people know you, served from half a day away."""
    from supplyline.game.market import Offer, market_shares

    w, c = game.world, game.company
    ones = np.ones(w.n)
    mine = Offer(c.price, ones * 0.95, ones * 10.0, ones * 0.7, float(c.marketing), ones)
    others = [game.league.offer(r) for r in game.league.rivals]
    share = market_shares(w, [mine, *others])[0]
    return np.asarray(share * np.array(c.carry)[None, :], dtype=np.float64)


def yearly_volume(game: Game) -> tuple[FloatArray, FloatArray]:
    """Possible truckloads and gross profit a year for each city."""
    w, c = game.world, game.company
    cases = game.demand.base * full_share(game) * DAYS_PER_YEAR
    prices = np.array([p.price for p in w.products]) * c.price
    margin = prices - np.array([p.unit_cost for p in w.products])
    profit = (cases * margin[None, :]).sum(axis=1)
    return np.asarray(cases @ game.sim.unit), np.asarray(profit, dtype=np.float64)


def serve_cost(game: Game, city: int) -> FloatArray:
    """Yearly cost of serving every city from a warehouse in ``city``."""
    loads, profit = yearly_volume(game)
    net = game.nets.truck
    out_cost = loads * (net.cost[city] + net.cost[:, city]) * MILK_RUN
    # Even a tiny town needs a stop about every other day.
    out_cost = np.maximum(out_cost, VAN_SHARE * 182 * net.cost[city])
    trucks = loads * np.maximum(net.hours[city] * 2 / 20, 0.4) * (TRUCK_DAILY + 45)
    handling = loads * TRUCK_VOLUME_M3 * 2 / M3_PER_WORKER_HOUR * 28
    inbound = np.zeros(game.world.n)
    weight = game.demand.base * game.sim.unit[None, :]
    weight = weight / weight.sum(axis=1)[:, None]
    for p in range(game.world.p):
        s = game.sim.pick_supplier(p)
        if s >= 0:
            origin = game.world.suppliers[s].city
            inbound += loads * weight[:, p] * float(net.cost[origin, city]) * 1.15
    slow = profit * (1 - np.exp(-net.hours[city] / 16)) * 0.35  # shoppers like quick restocks
    return np.asarray(out_cost + trucks + handling + inbound + slow, dtype=np.float64)


def running_cost(game: Game, city: int, size: str) -> float:
    """Yearly fixed cost of a warehouse: rent, a skeleton crew and its share of the building."""
    spec, rent = SIZES[size], game.world.cities[city].rent_index
    crew = 5 * 52 * shift_pay(0, 0) * 2
    building = spec.build_cost * rent * (1 / 15 + 0.08)
    return spec.daily_cost * rent * DAYS_PER_YEAR + crew + building


def yearly_capacity(game: Game, size: str) -> float:
    """Truckloads a year that fit through a warehouse of this size."""
    return SIZES[size].capacity_m3 / TRUCK_VOLUME_M3 / STOCK_DAYS * DAYS_PER_YEAR


def site_plan(game: Game, size: str = "M", candidates: int = 22) -> SitePlan:
    """Build the facility location problem for the present market."""
    loads, profit = yearly_volume(game)
    pull = np.array([
        float((profit * np.exp(-game.nets.truck.hours[i] / 8)).sum()) for i in range(game.world.n)
    ])  # fmt: skip
    current = [(w.city, w.size) for w in game.company.warehouses]
    taken = {c for c, _ in current}
    extra = [int(c) for c in np.argsort(-pull) if int(c) not in taken][: max(0, candidates)]
    rows = current + [(c, size) for c in extra]
    problem = facility.FacilityProblem(
        sites=[c for c, _ in rows],
        fixed=np.array([running_cost(game, c, s) for c, s in rows]),
        capacity=np.array([yearly_capacity(game, s) for _, s in rows]),
        demand=loads,
        cost=np.array([serve_cost(game, c) for c, _ in rows]),
        skip_cost=profit,
    )
    return SitePlan(problem, list(range(len(current))))


# --- stock ---------------------------------------------------------------------------------------


def item_data(game: Game, w: Warehouse, product: int) -> inventory.ItemData:
    """Collect the numbers the stock tools need for one product in one warehouse."""
    c, item = game.company, game.world.products[product]
    cities = w.served
    mean = float(c.forecast[cities, product].sum()) if cities else 0.0
    # Each town has its own luck, and the whole region shares some.
    own = float((c.sigma[cities, product] ** 2).sum()) if cities else 0.0
    sigma = math.sqrt(own + (0.12 * mean) ** 2)
    contract = game.contract_rate(w.id, product)
    sigma = math.hypot(sigma, 0.4 * contract)
    mean += contract
    # Trucks load every few days, so the warehouse sees lumps instead of a smooth flow.
    sigma = math.hypot(sigma, 0.3 * mean * math.sqrt(max(0, w.route_every - 1)))
    supplier = game.sim.pick_supplier(product)
    if supplier < 0:
        return inventory.ItemData(0, 0, 1, 0, 1, 1, 1)
    lead, lead_sd = game.sim.lead_days(w, supplier)
    origin = game.world.suppliers[supplier].city
    per_load = float(game.nets.by_mode(w.mode).cost[origin, w.city])
    shared = max(1, sum(game.sim.pick_supplier(p) == supplier for p in range(game.world.p)))
    order_cost = (ORDER_FEE + 0.35 * per_load) / shared
    holding = item.unit_cost * HOLDING_RATE / DAYS_PER_YEAR + item.volume_m3 * (
        STORAGE_PER_M3_DAY + 0.15
    )
    margin = item.price * float(c.price[product]) - item.unit_cost
    life: int | None = None
    if item.shelf_life is not None:
        life = max(2, item.shelf_life - round(w.route_every + w.store_days))
    return inventory.ItemData(
        mean, sigma, lead + 1, lead_sd, order_cost, holding, max(0.5, margin), life, item.unit_cost
    )


def simple_policy(item: inventory.ItemData) -> Policy:
    """Rule of thumb: reorder with 40% spare, and buy ten days at a time."""
    if item.mean <= 0:
        return Policy()
    days = 10.0 if item.life is None else max(1.0, item.life * 0.4)
    s = math.ceil(item.mean * item.lead * 1.4)
    return Policy("sS", s, s + math.ceil(item.mean * days))


def make_policy(item: inventory.ItemData, kind: str, service: float) -> Policy:
    """Turn a named method into order levels."""
    if item.mean <= 0:
        return Policy(kind)
    if kind == "base":
        level = inventory.base_stock_level(item, service)
        return Policy(kind, level - 1, level)
    if kind == "eoq":
        q = inventory.eoq(item.mean, item.order_cost, item.holding)
        reorder = item.mean * item.lead + inventory.safety_stock(
            service, item.mean, item.sigma, item.lead, item.lead_sd
        )
        return Policy(kind, math.ceil(reorder), math.ceil(reorder + max(q, item.mean)))
    if kind == "newsvendor":
        # Treat the time one order must last as a single selling season.
        cover = item.lead + 1
        spread = inventory.lead_time_sigma(item.mean, item.sigma, cover, item.lead_sd)
        cost, price = item.unit_cost, item.unit_cost + item.margin
        amount, _ = inventory.newsvendor(item.mean * cover, spread, cost, price, cost * 0.6)
        return Policy(kind, max(0, math.ceil(amount) - 1), max(1, math.ceil(amount)))
    best = inventory.best_rule(item)
    return Policy("sS", best.s, best.S)


def tune_stock(game: Game, w: Warehouse, mode: str) -> None:
    """Refresh every order rule that the player has not set by hand."""
    for p in range(game.world.p):
        if w.policies[p].by_hand or not game.company.carry[p]:
            continue
        item = item_data(game, w, p)
        w.policies[p] = (
            make_policy(item, "sS", w.service) if mode == "solver" else simple_policy(item)
        )
    fit_to_space(game, w)


def fit_to_space(game: Game, w: Warehouse) -> None:
    """Shrink order sizes when all targets together would not fit in the building."""
    volume = game.sim.volume
    top = float(sum(rule.S * volume[p] for p, rule in enumerate(w.policies)))
    room = 0.95 * w.spec.capacity_m3
    # On average each product sits below its top level, so allow a little overbooking.
    if top <= room * 1.15:
        return
    shrink = room * 1.15 / top
    for p, rule in enumerate(w.policies):
        if not rule.by_hand:
            w.policies[p] = Policy(rule.kind, int(rule.s * shrink), max(1, int(rule.S * shrink)))


def echelon_problem(game: Game, w: Warehouse, product: int) -> EchelonProblem:
    """The two-level safety stock problem for one product."""
    item = item_data(game, w, product)
    cities = w.served
    hours = game.nets.truck.hours[w.city, cities]
    hold = item.holding * DAYS_PER_YEAR
    return EchelonProblem(
        supplier_days=item.lead,
        store_days=np.asarray(np.ceil(hours / 24) + w.route_every, dtype=np.float64),
        store_sigma=game.company.sigma[cities, product],
        warehouse_hold=hold,
        store_hold=hold * 1.35,  # shop space is dearer than warehouse space
        service=w.service,
    )


# --- routes --------------------------------------------------------------------------------------


@dataclass(slots=True)
class RoutePlan:
    """A routing problem and the city behind each stop (big cities get several stops)."""

    problem: routing.VrpProblem
    stops: list[int]


def expected_loads(game: Game, w: Warehouse) -> FloatArray:
    """Average truck share each served city needs per visit."""
    c = game.company
    daily = c.forecast[w.served] @ game.sim.unit if w.served else np.zeros(0)
    return np.asarray(np.maximum(daily * max(1, w.route_every), 0.004), dtype=np.float64)


def route_plan(game: Game, w: Warehouse) -> RoutePlan:
    """Build the vehicle routing problem for one delivery round."""
    net, stops, loads = game.nets.truck, [w.city], [0.0]
    for city, load in zip(w.served, expected_loads(game, w), strict=True):
        parts = max(1, math.ceil(load * 1.1 - 1e-9))
        stops += [city] * parts
        loads += [min(1.0, float(load) * 1.1 / parts)] * parts
    at = np.array(stops)
    hours = net.hours[np.ix_(at, at)] * PLAN_SLACK
    windows = [(0.0, 400.0)]
    for city in stops[1:]:
        town = game.world.cities[city]
        arrive = 8.5 + float(net.hours[w.city, city]) * PLAN_SLACK
        close = town.window_close - DOOR_MARGIN
        days = 0
        while arrive > close + 24 * days:
            days += 1
        windows.append((town.window_open + 24.0 * days, close + 24.0 * days))
    demand = np.array(loads)
    service = np.where(demand > 0, 0.3 + 0.8 * demand, 0.0)
    problem = routing.VrpProblem(
        cost=net.cost[np.ix_(at, at)], hours=hours, demand=demand, windows=np.array(windows),
        service=service, start=8.5, truck_cost=TRUCK_DAILY + 45,
    )  # fmt: skip
    return RoutePlan(problem, stops)


def to_cities(plan: RoutePlan, routes: routing.Routes) -> list[list[int]]:
    """Replace stop numbers by city numbers."""
    return [[plan.stops[k] for k in r] for r in routes]


def to_stops(plan: RoutePlan, routes: list[list[int]]) -> routing.Routes:
    """Match hand-made city routes to stop numbers; forgotten stops get their own truck."""
    free: dict[int, list[int]] = {}
    for k, city in enumerate(plan.stops[1:], start=1):
        free.setdefault(city, []).append(k)
    out = []
    for r in routes:
        row = [free[city].pop(0) for city in r if free.get(city)]
        if row:
            out.append(row)
    out += [[k] for ks in free.values() for k in ks]
    return out


def route_days(game: Game, w: Warehouse, routes: list[list[int]]) -> float:
    """Truck-days needed for one full round of routes."""
    return float(sum(game.sim.trip_days(w.city, r) for r in routes))


def trucks_needed(game: Game, w: Warehouse) -> int:
    """Trucks that keep the present routes on time, with a little spare for bad days."""
    if not w.routes:
        return 0
    # Walk through two weeks of departures and find the day with the most trucks on the road.
    span, busy = 14, [0] * 40
    for k, route in enumerate(w.routes):
        days = game.sim.trip_days(w.city, route)
        for day in range(span):
            if (day + k) % max(1, w.route_every) == 0:
                for d in range(day, min(day + days, len(busy))):
                    busy[d] += 1
    peak = max(busy)
    contract = sum(game.contract_rate(w.id, p) * game.sim.unit[p] for p in range(game.world.p))
    return max(2, math.ceil(peak * 1.05 + float(contract) * 1.5 + 0.5))


def plan_routes(game: Game, w: Warehouse, method: str, limit: float = 4.0, fixed: int = 0) -> None:
    """Choose master routes with ``nearest``, ``two_opt`` or ``ortools``."""
    w.route_method = method
    if not w.served:
        w.routes = []
        return
    plan = route_plan(game, w)
    if method == "ortools":
        answer = routing.solve_ortools(plan.problem, limit, solution_limit=fixed or None)
    elif method == "two_opt":
        answer = routing.solve_two_opt(plan.problem)
    else:
        answer = routing.solve_nearest(plan.problem)
    w.routes = to_cities(plan, answer.routes)


def truck_payback(price: float = TRUCK_PRICE) -> float:
    """Dollars a day one truck costs in wear."""
    return price / (4 * DAYS_PER_YEAR)


# --- staffing ------------------------------------------------------------------------------------


def daily_volume(game: Game, w: Warehouse) -> float:
    """Cubic metres that leave the warehouse on an average day."""
    cases = game.company.forecast[w.served].sum(axis=0) if w.served else np.zeros(game.world.p)
    extra = np.array([game.contract_rate(w.id, p) for p in range(game.world.p)])
    return float((cases + extra) @ game.sim.volume)


def staffing_need(game: Game, w: Warehouse) -> list[list[int]]:
    """Workers needed per weekday and shift. Trucks load in the morning; suppliers come all day."""
    volume = daily_volume(game, w)
    crew = 8 * M3_PER_WORKER_HOUR * 0.42  # nobody is busy every minute
    morning = max(2, math.ceil((volume + volume * 0.45) / crew))
    evening = max(1, math.ceil(volume * 0.55 / crew))
    most = w.doors * MAX_CREW
    night = 0
    if morning > most:
        night = min(most, morning - most)
        morning = most
    return [[morning, min(evening, most), night] for _ in range(7)]


def set_staff(game: Game, w: Warehouse, mode: str) -> None:
    """Refresh the roster with the simple rule or with CP-SAT."""
    need = staffing_need(game, w)
    key = repr((mode, need))
    if key not in game.roster_cache:
        plan = (
            workforce.solve_roster(need, time_limit=1.0, deterministic=True)
            if mode == "solver"
            else workforce.simple_roster(need)
        )
        game.roster_cache[key] = plan.roster
    w.roster = [row[:] for row in game.roster_cache[key]]


# --- docks ---------------------------------------------------------------------------------------


@dataclass(slots=True)
class DockReport:
    """Theory and measurement side by side."""

    arrivals: float  # trucks per hour while the doors are staffed
    service: float  # hours per truck
    doors: int
    theory: queueing.QueueResult
    measured_wait: float
    samples: int


def dock_report(game: Game, w: Warehouse, doors: int | None = None) -> DockReport | None:
    """Compare the M/M/c formula with what the simulation measured. None without enough data."""
    stat = game.company.docks.get(w.id)
    if stat is None or len(stat.waits) < 10:
        return None
    span = max(24.0, stat.starts[-1] - stat.starts[0])
    staffed = sum(1 for d in range(7) for s in range(3) if w.duty(d, s)) * 8 / 168
    arrivals = len(stat.waits) / (span * max(0.2, staffed))
    service = float(np.mean(stat.services))
    count = doors or w.doors
    theory = queueing.mmc(arrivals, 1 / service, count)
    return DockReport(arrivals, service, count, theory, float(np.mean(stat.waits)), len(stat.waits))


# --- which cities to serve -----------------------------------------------------------------------


def best_assignment(game: Game) -> IntArray:
    """Give each city to the warehouse that serves it most cheaply, or to nobody."""
    c = game.company
    if not c.warehouses:
        return np.full(game.world.n, -1, dtype=np.int64)
    loads, profit = yearly_volume(game)
    problem = facility.FacilityProblem(
        sites=[w.city for w in c.warehouses],
        fixed=np.zeros(len(c.warehouses)),
        capacity=np.array([yearly_capacity(game, w.size) for w in c.warehouses]),
        demand=loads,
        cost=np.array([serve_cost(game, w.city) for w in c.warehouses]),
        skip_cost=profit,
    )
    rows = facility.assign_greedy(problem, list(range(len(c.warehouses))))
    return np.array([c.warehouses[int(i)].id if i >= 0 else -1 for i in rows], dtype=np.int64)


# --- prices --------------------------------------------------------------------------------------


def price_curve(game: Game, product: int) -> tuple[FloatArray, FloatArray]:
    """Price levels and the yearly profit each would bring, if rivals keep their prices."""
    from supplyline.game.market import market_shares

    item, offer = game.world.products[product], game.my_offer()
    others = [game.league.offer(r) for r in game.league.rivals]
    # A rough cost of moving one case: half of an average 400-dollar round trip per truckload.
    handling = float(game.sim.unit[product]) * 400
    levels = np.round(np.arange(0.70, 1.451, 0.01), 2)
    market = game.demand.base[:, product] * offer.fill * DAYS_PER_YEAR
    profit = []
    for level in levels:
        price = offer.price.copy()
        price[product] = level
        share = market_shares(game.world, [replace(offer, price=price), *others])[0][:, product]
        profit.append(
            float((market * share).sum()) * (item.price * level - item.unit_cost - handling)
        )
    return np.asarray(levels, dtype=np.float64), np.array(profit)
