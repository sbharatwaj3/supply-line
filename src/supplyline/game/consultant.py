"""The consultant: finds your biggest wastes and says what the solvers would do about them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from supplyline.game import advisor
from supplyline.game.game import Game
from supplyline.sim.state import TRUCK_DAILY, TRUCK_PRICE
from supplyline.solvers import facility, forecasting, inventory, routing, workforce
from supplyline.types import DAYS_PER_YEAR


@dataclass(frozen=True, slots=True)
class Finding:
    """One waste, what it costs in a year, and how to fix it."""

    area: str
    yearly: float
    problem: str
    fix: str
    screen: str  # key that opens the screen where you can fix it


def _sites(game: Game) -> list[Finding]:
    plan = advisor.site_plan(game, "M", candidates=14)
    mine = facility.solve_facility(plan.problem, 2.0, forced=plan.current)
    best = facility.solve_facility(plan.problem, 4.0, good_enough=0.01)
    names = [game.world.cities[plan.problem.sites[i]].name for i in best.open_sites]
    return [Finding(
        "Warehouse sites", mine.objective - best.objective,
        f"Your {len(plan.current)} sites cost more than the best {len(names)} would, in rent, "
        "driving and slow service.",
        f"The solver would run: {', '.join(names)}. Moving costs money once, so weigh that.", "3",
    )]  # fmt: skip


def _stock(game: Game) -> list[Finding]:
    waste, worst = 0.0, (0.0, "", "")
    for w in game.company.warehouses:
        for p, rule in enumerate(w.policies):
            item = advisor.item_data(game, w, p)
            if item.mean <= 0 or not game.company.carry[p]:
                continue
            best = inventory.best_rule(item)
            mine = inventory.rule_cost(item, rule.s, max(rule.S, rule.s + 1))
            loss = max(0.0, mine - best.info.objective) * DAYS_PER_YEAR
            waste += loss
            name = game.world.products[p].name
            if loss > worst[0]:
                side = "too much" if rule.S > best.S else "too little"
                worst = (loss, name, f"{side} {name} in {game.world.cities[w.city].name}")
    return [Finding(
        "Stock levels", waste, f"The biggest leak is {worst[2] or 'spread thinly'}.",
        "Open Stock and press o to use the solver's order rules, or press a for every product.",
        "4",
    )]  # fmt: skip


def _routes(game: Game) -> list[Finding]:
    waste = 0.0
    spare = 0
    for w in game.company.warehouses:
        if not w.served:
            continue
        plan = advisor.route_plan(game, w)
        mine = routing.total_cost(plan.problem, advisor.to_stops(plan, w.routes))
        best = routing.solve_ortools(plan.problem, 1.5)
        waste += max(0.0, mine - best.cost) * DAYS_PER_YEAR / max(1, w.route_every)
        spare += max(0, w.fleet - advisor.trucks_needed(game, w) - 1)
    out = [Finding(
        "Truck routes", waste, "Your trucks drive more kilometres than they need to.",
        "Open Routes and press o. OR-Tools will reorder the stops.", "6",
    )]  # fmt: skip
    if spare:
        yearly = spare * (TRUCK_DAILY * DAYS_PER_YEAR + TRUCK_PRICE / 4)
        out.append(Finding("Idle trucks", yearly, f"About {spare} trucks have nothing to do.",
                           "Sell them on the Routes screen with the minus key.", "6"))  # fmt: skip
    return out


def _staff(game: Game) -> list[Finding]:
    waste = 0.0
    for w in game.company.warehouses:
        need = advisor.staffing_need(game, w)
        best = workforce.solve_roster(need, time_limit=1.0)
        waste += max(0.0, workforce.plan_score(w.roster, need) - best.cost) * 52
    return [Finding(
        "Staffing", waste, "Some shifts have too many people and others too few.",
        "Open Staff and press o to let CP-SAT write the weekly plan.", "7",
    )]  # fmt: skip


def _service(game: Game) -> list[Finding]:
    d = game.company.daily
    days = min(28, len(d.get("demand", [])))
    out = []
    if days:
        asked, sold = (float(np.sum(d[k][-days:])) for k in ("demand", "sold"))
        revenue, goods = (float(np.sum(d[k][-days:])) for k in ("revenue", "goods"))
        each = (revenue - goods) / max(1.0, sold)
        out.append(Finding(
            "Empty shelves", (asked - sold) * each * DAYS_PER_YEAR / days,
            f"Shoppers left without {asked - sold:,.0f} cases in the last {days} days.",
            "Raise the reorder level or the store cushion on the Stock screen.", "4",
        ))  # fmt: skip
        cost = float(np.sum(d["spoiled"][-days:])) * 13.0
        out.append(Finding(
            "Spoiled goods", cost * DAYS_PER_YEAR / days,
            f"{np.sum(d['spoiled'][-days:]):,.0f} cases went bad in the last {days} days.",
            "Lower the order-up-to level for bread, milk and greens.", "4",
        ))  # fmt: skip
    return out


def _forecasts(game: Game) -> list[Finding]:
    history = game.market_history()
    start = game.day - len(history)
    gain, names = 0.0, []
    sales = game.company.forecast.sum(axis=0)
    for p, item in enumerate(game.world.products):
        if not game.company.carry[p]:
            continue
        rows = {m: forecasting.backtest(history[:, [p]], m, start_day=start)
                for m in ("average", "smooth", "holt")}  # fmt: skip
        mine = rows.get(game.company.forecast_method[p])
        best = min(rows.values(), key=lambda s: s.mape)
        if mine is not None and mine.mape > best.mape + 0.01:
            names.append(item.name)
            gain += (mine.mape - best.mape) * float(sales[p]) * item.price * 6
    if not names:
        return []
    return [Finding(
        "Forecasts", gain, f"A better method exists for {', '.join(names[:3])}"
        + (" and others." if len(names) > 3 else "."),
        "Open Forecast and press a to use the most accurate method for every product.", "5",
    )]  # fmt: skip


def consultant_report(game: Game) -> list[Finding]:
    """Every waste worth more than $5,000 a year, biggest first."""
    if not game.company.warehouses:
        return [Finding("No warehouses", 0.0, "You are not selling anything yet.",
                        "Open Sites and let the solver suggest a first location.", "3")]  # fmt: skip
    found = [*_sites(game), *_stock(game), *_routes(game), *_staff(game), *_service(game),
             *_forecasts(game)]  # fmt: skip
    return sorted((f for f in found if f.yearly > 5_000), key=lambda f: -f.yearly)
