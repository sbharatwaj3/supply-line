"""The OR toolkit: one screen per tool. Each shows your choice, the solver's, and the distance."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Static

from supplyline.game import advisor
from supplyline.game.game import Result
from supplyline.sim.state import OFF, SIZES, Policy, Warehouse
from supplyline.solvers import facility, forecasting, inventory, queueing, routing, workforce
from supplyline.solvers.echelon import solve_echelon
from supplyline.solvers.result import SolveInfo, distance_from_best
from supplyline.solvers.stochastic import demand_futures, solve_stochastic
from supplyline.types import WEEKDAYS
from supplyline.ui.base import (
    GameScreen,
    Hint,
    Paint,
    Table,
    bindings,
    report_card,
    words_box,
)
from supplyline.ui.draw import Ink, line_chart, many, money, say
from supplyline.ui.mapview import MapLayers, RegionMap
from supplyline.ui.overview import build, close

SIZE_KEYS = tuple(SIZES)


class ToolScreen(GameScreen):
    """A table or chart on the left and the explanation on the right."""

    DEFAULT_CSS = """
    ToolScreen Paint { height: 45%; min-height: 5; }
    ToolScreen #top { height: auto; }
    """

    def body(self) -> ComposeResult:
        """Shared layout."""
        with Horizontal(id="body"):
            with Vertical(classes="main"):
                yield Static(id="top")
                yield from self.middle()
            yield VerticalScroll(Static(id="facts"), classes="side", can_focus=False)

    def middle(self) -> ComposeResult:
        """Left side."""
        yield Table(id="table")
        yield Paint(id="chart")

    def opened(self) -> None:
        """Put the cursor in the table."""
        super().opened()
        for table in self.query(Table):
            table.focus()

    def facts(self, out: Text) -> None:
        """Fill the right side, always ending with the plain-words box."""
        out.append("\n")
        out.append_text(words_box(self.WORDS, self.ink))
        self.query_one("#facts", Static).update(out)


# --- sites -----------------------------------------------------------------------------------


class SitesScreen(ToolScreen):
    """Facility location."""

    NAME = "sites"
    GUIDE = "SITES: where should warehouses go? Tick towns with Enter, then press o."
    WORDS = ("Facility location", "Solver", "Optimality gap", "Stochastic plan")
    HINTS: ClassVar[tuple[Hint, ...]] = (
        ("enter", "tick", ""), ("o", "ask the solver", "solve"), ("u", "unsure future", "futures"),
        ("b", "build", "build"), ("x", "close", "close_site"), ("z", "size", "size"),
        ("m", "map or list", "flip"),
    )  # fmt: skip
    BINDINGS: ClassVar = bindings(HINTS)

    def __init__(self) -> None:
        super().__init__()
        self.size_key = "M"
        self.draft: set[int] = set()  # cities in your plan

    def middle(self) -> ComposeResult:
        """A list and a map that share the space."""
        yield Table(id="table")
        yield RegionMap(self.game, MapLayers(), id="map")

    def prepare(self) -> None:
        """Begin with the sites you have."""
        self.draft = self.app.cache.get(
            "draft", {w.city for w in self.game.company.warehouses}
        )  # keeps your ticks when you come back the same day
        self.app.cache["draft"] = self.draft
        self.size_key = self.app.cache.get("size", "M")
        self._split()

    def on_resize(self) -> None:
        """Small windows show the list or the map, not both."""
        self._split()

    def _split(self) -> None:
        tight = self.app.size.height < 34
        on_map = bool(self.app.cache.get("site map"))
        self.query_one(Table).display = not (tight and on_map)
        self.query_one(RegionMap).display = on_map or not tight

    def action_flip(self) -> None:
        """Swap list and map in small windows."""
        self.app.cache["site map"] = not self.app.cache.get("site map")
        self._split()

    def _plan(self) -> advisor.SitePlan:
        key = f"site plan {self.size_key}"
        if key not in self.app.cache:
            self.app.cache[key] = advisor.site_plan(self.game, self.size_key, candidates=22)
        plan: advisor.SitePlan = self.app.cache[key]
        return plan

    def _yours(self) -> tuple[float, int, bool]:
        """Yearly cost of the ticked plan, cities served, and whether it is feasible."""
        problem = self._plan().problem
        rows = [k for k, c in enumerate(problem.sites) if c in self.draft]
        assign = facility.assign_greedy(problem, rows)
        cost = facility.plan_cost(problem, rows, assign)
        return cost, int((assign >= 0).sum()), facility.is_feasible(problem, rows, assign)

    def show_game(self) -> None:
        """List candidate towns."""
        game, problem = self.game, self._plan().problem
        answer: facility.FacilitySolution | None = self.app.cache.get(f"sites {self.size_key}")
        picks = [problem.sites[i] for i in answer.open_sites] if answer else []
        own = {w.city: w for w in game.company.warehouses}
        rows = []
        for k, city in enumerate(problem.sites):
            town = game.world.cities[city]
            near = float(np.median(game.nets.truck.hours[city]))
            rows.append((
                "[x]" if city in self.draft else "[ ]", town.name,
                f"yours, {own[city].size}" if city in own else "",
                "◆" if city in picks else "", f"{town.population // 1000}k",
                f"{near:.0f} h", money(float(problem.fixed[k])),
            ))  # fmt: skip
        self.query_one(Table).fill(
            ("Plan", "Town", "Now", "Solver", "People", "Drive", "Cost a year"), rows
        )
        view = self.query_one(RegionMap)
        view.over = MapLayers(selected=self._city(), ideas=picks, bases=sorted(self.draft))
        view.refresh()
        self._explain(answer)

    def _city(self) -> int:
        sites, k = self._plan().problem.sites, self.query_one(Table).cursor_row
        return sites[min(max(k, 0), len(sites) - 1)]

    def _explain(self, answer: facility.FacilitySolution | None) -> None:
        cost, served, fits = self._yours()
        ink, out = self.ink, Text()
        size = SIZES[self.size_key].label.lower()
        out.append(
            f"Your plan: {many(len(self.draft), 'site')}, {many(served, 'city')}\n",
            f"bold {ink.base}",
        )
        out.append(f"New sites are {size} (z changes this).\n", ink.soft)
        if not fits:
            out.append("A site in this plan is overloaded.\n", ink.bad)
        out.append("\n")
        if answer is None:
            out.append("Yearly cost of your plan: ")
            out.append(f"${cost:,.0f}\n", "bold")
            out.append(
                "This counts rent, crews, driving, and the profit lost in towns you skip.\n\n"
                "Tick towns with Enter to try ideas. Nothing is built until you press b. Then press "
                "o to see how close you are to the best plan.\n"
            )
        else:
            out.append_text(report_card(answer.info, ink, cost))
        robust = self.app.cache.get(f"futures {self.size_key}")
        if robust is not None:
            names = [self.game.world.cities[self._robust_sites[i]].name for i in robust.open_sites]
            out.append("\n")
            out.append_text(report_card(robust.info, ink))
            out.append("Robust sites: ", "bold")
            out.append(", ".join(names) + "\n")
        self.facts(out)

    @property
    def _robust_sites(self) -> list[int]:
        sites: list[int] = self.app.cache[f"futures sites {self.size_key}"]
        return sites

    def on_data_table_row_highlighted(self) -> None:
        """Show the town on the map."""
        if not self.app.busy:
            view = self.query_one(RegionMap)
            view.over.selected = self._city()
            self.app.city = self._city()
            view.refresh()

    def on_data_table_row_selected(self) -> None:
        """Enter ticks or unticks a town."""
        self._tick(self._city())

    def on_region_map_city_picked(self, event: RegionMap.CityPicked) -> None:
        """Clicking the map ticks a town too, when it is a candidate."""
        if event.city in self._plan().problem.sites:
            self._tick(event.city)
        else:
            self.app.notify("That town is too remote to be a candidate.", severity="warning")

    def _tick(self, city: int) -> None:
        if not self.app.busy:
            self.draft ^= {city}
            self.show_game()

    def action_size(self) -> None:
        """Small, medium, large."""
        self.size_key = SIZE_KEYS[(SIZE_KEYS.index(self.size_key) + 1) % 3]
        self.app.cache["size"] = self.size_key
        self.show_game()

    def action_solve(self) -> None:
        """Solve the facility location problem."""
        problem, key = self._plan().problem, f"sites {self.size_key}"

        def done(answer: facility.FacilitySolution) -> None:
            self.app.cache[key] = answer
            self.app.tutor("solved:sites")
            self.show_all()

        self.app.crunch("Trying every mix of sites", lambda: facility.solve_facility(problem, 10.0),
                        done)  # fmt: skip

    def action_futures(self) -> None:
        """Solve for several possible futures at once."""
        plan = advisor.site_plan(self.game, self.size_key, candidates=10)
        futures = demand_futures(self.game.config.seed, self.game.world.n)
        key = self.size_key

        def done(answer: Any) -> None:
            self.app.cache[f"futures sites {key}"] = plan.problem.sites
            self.app.cache[f"futures {key}"] = answer
            self.show_all()

        self.app.crunch("Planning for four possible futures (up to 20 s)",
                        lambda: solve_stochastic(plan.problem, futures, 8.0), done)  # fmt: skip

    def action_build(self) -> None:
        """Build in the highlighted town."""
        if self.ready():
            build(self, self._city(), self.size_key)

    def action_close_site(self) -> None:
        """Close the highlighted warehouse."""
        close(self, self._city())


# --- stock -----------------------------------------------------------------------------------

KINDS = ("sS", "base", "eoq", "newsvendor")
KIND_NAMES = {
    "sS": "(s, S) rule: at s, fill up to S", "base": "Base stock: top up every day",
    "eoq": "EOQ: fixed best order size", "newsvendor": "Newsvendor: for goods that spoil",
}  # fmt: skip


class StockScreen(ToolScreen):
    """Inventory."""

    NAME = "stock"
    GUIDE = "STOCK: when to reorder and how much. Pick a product, then press o."
    WORDS = ("Reorder level", "Order-up-to level", "Safety stock", "Service level", "EOQ",
             "Base stock", "Newsvendor", "Lead time", "Multi-echelon")  # fmt: skip
    HINTS: ClassVar[tuple[Hint, ...]] = (
        ("o", "ask the solver", "solve"), ("a", "solver for all", "all"),
        ("[", "reorder less", "low(-1)"), ("]", "more", "low(1)"), ("-", "order less", "high(-1)"),
        ("+", "more", "high(1)"), ("k", "method", "kind"), ("f", "safety", "service"),
        ("j", "store cushion", "cushion"), ("u", "supplier", "supplier"),
        ("i", "store or warehouse?", "levels"), ("m", "who decides", "boss"),
        ("n", "next site", "next_base"),
    )  # fmt: skip
    BINDINGS: ClassVar = bindings(HINTS)

    def opened(self) -> None:
        """Start on the product chosen elsewhere."""
        super().opened()
        self.point_at_product()

    def show_game(self) -> None:
        """List products."""
        game, w = self.game, self.base
        self.query_one("#top", Static).update(
            say(f"{self.base_line()}\n{self.boss_line('stock')}", self.ink.soft)
        )
        rows: list[tuple[object, ...]] = []
        for p in self.list_products():
            item = game.world.products[p]
            if w is None:
                rows.append((item.name, "-", "-", "-", "-", "-"))
                continue
            rule, data = w.policies[p], advisor.item_data(game, w, p)
            off = self._distance(data, rule)
            color = self.ink.good if off < 0.02 else self.ink.warn if off < 0.15 else self.ink.bad
            rows.append((
                item.name, f"{int(w.stock[p].sum()):,}", f"{int(w.on_order[p]):,}",
                f"{rule.s:,}{'*' if rule.by_hand else ''}", f"{rule.S:,}",
                say(f"{100 * off:.0f}% worse" if off >= 0.005 else "best", color),
            ))  # fmt: skip
        self.query_one(Table).fill(
            ("Product", "In stock", "Coming", "Reorder at", "Fill up to", "Vs solver"), rows
        )
        self._details()

    @staticmethod
    def _distance(data: inventory.ItemData, rule: Policy) -> float:
        if data.mean <= 0:
            return 0.0
        best = inventory.best_rule(data).info.objective
        return distance_from_best(inventory.rule_cost(data, rule.s, rule.S), best)

    def on_data_table_row_highlighted(self) -> None:
        """Another product was picked."""
        if not self.app.busy:
            self.pick_product()
            self._details()

    def _details(self) -> None:
        ink, w, p = self.ink, self.base, self.app.product
        out, item = Text(), self.game.world.products[p]
        if w is None or not self.game.company.carry[p]:
            out.append("Nothing to stock here. ")
            out.append("Press 3 to build a warehouse.\n" if w is None else "Press p to sell it.\n")
            self.query_one("#chart", Paint).show(lambda *_: say(""))
            self.facts(out)
            return
        rule, data = w.policies[p], advisor.item_data(self.game, w, p)
        best = inventory.best_rule(data)
        yours = inventory.rule_cost(data, rule.s, rule.S)
        out.append(f"{item.name}\n", f"bold {ink.base}")
        out.append(f"{KIND_NAMES[rule.kind]}\n")
        out.append(f"Sells {data.mean:,.0f} a day. An order takes {data.lead:.1f} days.\n")
        pick = self.game.company.supplier[p]
        seller = self.game.sim.pick_supplier(p)
        name = self.game.world.suppliers[seller].name if seller >= 0 else "nobody (all shut!)"
        out.append(f"Supplier: {name}{' (cheapest now)' if pick < 0 else ' (your pick)'}\n")
        out.append(f"Safety {100 * w.service:.1f}%, store cushion {w.store_days:.1f} days\n\n")
        out.append_text(report_card(best.info, ink, yours))
        out.append(f"Solver's rule: at {best.s:,}, fill up to {best.S:,}\n", "bold")
        q = inventory.eoq(data.mean, data.order_cost, data.holding)
        out.append(f"EOQ alone would order {q:,.0f} at a time.\n", ink.soft)
        if item.perishable:
            cost, price = data.unit_cost, data.unit_cost + data.margin
            ratio = (price - cost) / (price - cost * 0.6)
            out.append(f"Newsvendor: cover demand {100 * ratio:.0f}% of the time, since a missed "
                       f"sale costs ${data.margin:,.2f} and a wasted case ${cost * 0.4:,.2f}.\n",
                       ink.soft)  # fmt: skip
        levels = self.app.cache.get(f"levels {w.id} {p}")
        if levels is not None:
            out.append("\n")
            out.append_text(report_card(levels.info, ink))
        self.facts(out)
        sizes, costs = inventory.cost_curve(data, rule.s)
        top = float(sizes[-1])
        mine = min(1.0, max(0.0, (rule.S - rule.s) / top))

        def draw(wide: int, high: int, i: Ink) -> Text:
            head = say("Cost per day for each order size, at your reorder level\n", "bold")
            k = int(np.argmin(costs))
            cap = float(costs[k]) * 4 + 1
            marks = [(float(sizes[k]) / top, "best", i.good), (mine, "you", i.base)]
            shown = [min(float(c), cap) for c in costs]
            return head + line_chart([(shown, i.series[0])], wide, high - 1, i, marks,
                                     xs=("0 cases", f"{top:,.0f}"))  # fmt: skip

        self.query_one("#chart", Paint).show(draw)

    def _rule(self) -> tuple[Warehouse, int] | None:
        w, p = self.base, self.app.product
        if self.app.busy or w is None or not self.game.company.carry[p]:
            return None
        return w, p

    def _set(self, s: int, big_s: int, kind: str = "sS", event: str = "") -> None:
        found = self._rule()
        if found:
            w, p = found
            s = max(0, s)
            self.told(self.game.set_policy(w.id, p, s, max(s + 1, big_s), kind), event)

    def action_low(self, way: int) -> None:
        """Move the reorder level."""
        found = self._rule()
        if found:
            rule = found[0].policies[found[1]]
            step = max(1, round(rule.s * 0.08)) * way
            s = max(0, rule.s + step)
            self._set(s, s + rule.S - rule.s)

    def action_high(self, way: int) -> None:
        """Move the order-up-to level."""
        found = self._rule()
        if found:
            rule = found[0].policies[found[1]]
            self._set(rule.s, rule.S + max(1, round((rule.S - rule.s) * 0.12)) * way)

    def action_solve(self) -> None:
        """Use the solver's rule for this product."""
        found = self._rule()
        if found:
            best = inventory.best_rule(advisor.item_data(self.game, *found))
            self._set(best.s, best.S, event="solved:stock")

    def action_all(self) -> None:
        """Use the solver's rules for everything in this warehouse."""
        w = self.base
        if w is None or self.app.busy:
            return
        for rule in w.policies:
            rule.by_hand = False
        advisor.tune_stock(self.game, w, "solver")
        for p, rule in enumerate(w.policies):
            rule.by_hand = self.game.company.carry[p]
        self.told(Result(True, "Every product here now follows the solver's rule."), "solved:stock")

    def action_kind(self) -> None:
        """Try the next method."""
        found = self._rule()
        if not found:
            return
        w, p = found
        kind = KINDS[(KINDS.index(w.policies[p].kind) + 1) % len(KINDS)]
        if kind == "newsvendor" and not self.game.world.products[p].perishable:
            kind = "sS"
        rule = advisor.make_policy(advisor.item_data(self.game, w, p), kind, w.service)
        self._set(rule.s, rule.S, kind)

    def action_service(self) -> None:
        """Step the safety level."""
        w = self.base
        if w is None or self.app.busy:
            return
        steps = (0.90, 0.95, 0.975, 0.99)
        w.service = steps[(steps.index(w.service) + 1) % len(steps)] if w.service in steps else 0.95
        self.told(Result(True, f"Methods now aim to cover {100 * w.service:.1f}% of waits. Press k "
                               "to apply one."))  # fmt: skip

    def action_cushion(self) -> None:
        """Extra days of goods kept in the stores."""
        w = self.base
        if w is None or self.app.busy:
            return
        steps = (1.0, 2.0, 3.0, 4.0)
        w.store_days = next((x for x in steps if x > w.store_days), steps[0])
        self.told(Result(True, f"Stores now keep {w.store_days:.0f} spare days of goods."))

    def action_supplier(self) -> None:
        """Choose who to buy from."""
        found = self._rule()
        if not found:
            return
        p, c = found[1], self.game.company
        ids = [-1, *(s.id for s in self.game.world.suppliers_of(p))]
        c.supplier[p] = ids[(ids.index(c.supplier[p]) + 1) % len(ids)]
        if c.supplier[p] < 0:
            text = "The cheapest working supplier is picked for you."
        else:
            s = self.game.world.suppliers[c.supplier[p]]
            text = (
                f"{s.name}: price {100 * s.cost_index:.0f}% of normal, about {s.lead_mean:.0f} days "
                f"to prepare, {'comes by sea' if s.overseas else 'made in the region'}."
            )
        self.told(Result(True, text))

    def action_levels(self) -> None:
        """Split safety stock between the warehouse and its stores."""
        found = self._rule()
        if found:
            w, p = found
            if not w.served:
                self.app.notify("This warehouse serves no stores.", severity="warning")
                return
            answer = solve_echelon(advisor.echelon_problem(self.game, w, p))
            self.app.cache[f"levels {w.id} {p}"] = answer
            each = float(answer.store_stock.mean())
            self.app.notify(f"Best split: {answer.warehouse_stock:,.0f} spare cases in the "
                            f"warehouse and about {each:,.0f} in each store.")  # fmt: skip
            self.show_game()

    def action_boss(self) -> None:
        """Hand stock to a rule or solver."""
        self.change_auto("stock")


# --- forecast --------------------------------------------------------------------------------


class ForecastScreen(ToolScreen):
    """Forecasting."""

    NAME = "forecast"
    GUIDE = "FORECAST: guess what people will buy. The smallest miss wins. Press a."
    WORDS = ("Backtest", "MAPE", "Bias")
    HINTS: ClassVar[tuple[Hint, ...]] = (
        ("↑↓", "pick", ""), ("g", "next method", "method"), ("o", "best for this one", "best"),
        ("a", "best for every product", "all"),
    )  # fmt: skip
    BINDINGS: ClassVar = bindings(HINTS)

    def opened(self) -> None:
        """Start on the product chosen elsewhere."""
        super().opened()
        self.point_at_product()

    def show_game(self) -> None:
        """List products."""
        c, rows = self.game.company, []
        for p in self.list_products():
            item = self.game.world.products[p]
            scores = self.app.cache.get(f"scores {p}")
            best = forecasting.METHOD_NAMES[scores[0].method] if scores else "press o"
            rows.append((
                item.name, f"{float(c.forecast[:, p].sum()):,.0f}",
                forecasting.METHOD_NAMES[c.forecast_method[p]], best,
            ))  # fmt: skip
        self.query_one(Table).fill(("Product", "Sold a day", "In use", "Most accurate"), rows)
        self._details()

    def on_data_table_row_highlighted(self) -> None:
        """Another product was picked."""
        if not self.app.busy:
            self.pick_product()
            self._details()

    def _scores(self, p: int) -> list[forecasting.Score]:
        key = f"scores {p}"
        if key not in self.app.cache:
            history = self.game.market_history()
            start = self.game.day - len(history)
            self.app.cache[key] = forecasting.compare(history[:, [p]], start)
        found: list[forecasting.Score] = self.app.cache[key]
        return found

    def _details(self) -> None:
        ink, p, c = self.ink, self.app.product, self.game.company
        method, history = c.forecast_method[p], self.game.market_history()
        start = self.game.day - len(history)
        scores = self._scores(p)
        best = scores[0]
        mine = next(s for s in scores if s.method == method)
        out = say(self.game.world.products[p].name + "\n", f"bold {ink.base}")
        out.append("Each method had to guess 8 past weeks it could not see:\n\n", ink.soft)
        out.append(f"{'Method':<23}{'MAPE':>6}{'Bias':>7}\n", "bold")
        for s in scores:
            mark = "►" if s.method == method else " "
            style = f"bold {ink.good}" if s is best else ""
            out.append(f"{mark}{forecasting.METHOD_NAMES[s.method]:<22}{100 * s.mape:>5.1f}%"
                       f"{100 * s.bias:>+6.1f}%\n", style)  # fmt: skip
        out.append("► is in use. Green is best.\n\n", ink.soft)
        info = SolveInfo("Best forecast", "backtests of all 4 methods", 100 * best.mape,
                         "% average miss", bound=100 * best.mape, proven=True)  # fmt: skip
        info.seconds = sum(s.seconds for s in scores)
        out.append("Average miss (objective)  ", ink.soft)
        out.append(f"{info.objective:.1f}%\n", "bold")
        off = distance_from_best(mine.mape, best.mape)
        out.append("Your method               ", ink.soft)
        out.append(f"{100 * mine.mape:.1f}%", "bold")
        out.append("  the best one\n" if off < 1e-9 else f"  {100 * off:.0f}% worse\n",
                   ink.good if off < 0.05 else ink.warn)  # fmt: skip
        out.append("Optimality gap            ", ink.soft)
        out.append("0% among these 4\n")
        out.append("Runtime                   ", ink.soft)
        out.append(f"{info.seconds:.2f} s\n")
        out.append("Why this answer?\n", f"bold {ink.info}")
        out.append(f" • {forecasting.METHOD_HELP[best.method]}\n")
        if abs(best.bias) > 0.03:
            side = "high" if best.bias > 0 else "low"
            out.append(f" • It still guesses a bit too {side}.\n")
        out.append(" • A smaller miss means less safety stock and fewer empty shelves.\n")
        self.facts(out)
        past = history[-84:, p]
        ahead = forecasting.forecast(method, history[:, [p]], 28, start)[:, 0]
        nan = float("nan")
        real = [*past.tolist(), *([nan] * 28)]
        guess = [*([nan] * (len(past) - 1)), float(past[-1]), *ahead.tolist()]

        def draw(w: int, h: int, i: Ink) -> Text:
            head = say("Region's demand: ", "bold")
            head.append("━━ ", i.series[0])
            head.append("real  ")
            head.append("━━ ", i.series[1])
            head.append("your forecast\n")
            at = (len(past) - 1) / (len(real) - 1)
            return head + line_chart([(real, i.series[0]), (guess, i.series[1])], w, h - 1, i,
                                     [(at, "today", i.soft)],
                                     xs=("12 weeks ago", "4 weeks ahead"))  # fmt: skip

        self.query_one("#chart", Paint).show(draw)

    def _use(self, text: str, event: str = "") -> None:
        self.game._refresh_market()
        self.told(Result(True, text), event)

    def action_method(self) -> None:
        """Try another method."""
        if self.app.busy:
            return
        names, p = list(forecasting.METHODS), self.app.product
        now = names.index(self.game.company.forecast_method[p])
        pick = names[(now + 1) % len(names)]
        self.game.company.forecast_method[p] = pick
        self._use(f"Now using {forecasting.METHOD_NAMES[pick]}. {forecasting.METHOD_HELP[pick]}")

    def action_best(self) -> None:
        """Best method for one product."""
        if self.app.busy:
            return
        p = self.app.product
        self.game.company.forecast_method[p] = self._scores(p)[0].method
        self._use("This product now uses its most accurate method.", "solved:forecast")

    def action_all(self) -> None:
        """Best method for every product."""
        c = self.game.company

        def work() -> None:
            for p, on in enumerate(c.carry):
                if on:
                    c.forecast_method[p] = self._scores(p)[0].method

        self.app.crunch(
            "Testing every method on every product", work,
            lambda _: self._use("Every product now uses its most accurate method.",
                                "solved:forecast"),
        )  # fmt: skip


# --- routes ----------------------------------------------------------------------------------

METHOD_WORDS = {
    "nearest": "quick rule: always drive to the nearest next stop", "two_opt": "2-opt",
    "ortools": "OR-Tools solver", "hand": "your own order",
}  # fmt: skip


class RoutesScreen(ToolScreen):
    """Vehicle routing."""

    NAME = "routes"
    GUIDE = "ROUTES: which truck visits which towns? Compare three ways: y, t and o."
    WORDS = ("Vehicle routing", "Time window", "2-opt", "Capacity", "OTIF")
    HINTS: ClassVar[tuple[Hint, ...]] = (
        ("y", "quick rule", "use('nearest')"), ("t", "2-opt", "use('two_opt')"),
        ("o", "ask the solver", "use('ortools')"), ("[", "stop", "pick_stop(-1)"),
        ("]", "stop", "pick_stop(1)"), (",", "earlier", "shift(-1)"), (".", "later", "shift(1)"),
        (">", "to next truck", "pass_on"), ("+", "buy truck", "fleet(1)"),
        ("-", "sell truck", "fleet(-1)"), ("f", "how often", "often"),
        ("m", "who decides", "boss"), ("n", "next site", "next_base"),
    )  # fmt: skip
    BINDINGS: ClassVar = bindings(HINTS)

    def __init__(self) -> None:
        super().__init__()
        self.at = 0  # chosen stop in the chosen route

    DEFAULT_CSS = "RoutesScreen.-short RegionMap { display: none; }"

    def middle(self) -> ComposeResult:
        """Routes above, map below."""
        yield Table(id="table")
        yield RegionMap(self.game, MapLayers(), id="map")

    def show_game(self) -> None:
        """List routes."""
        w, game = self.base, self.game
        top = f"{self.base_line()}\n{self.boss_line('routes')}"
        self.query_one("#top", Static).update(say(top, self.ink.soft))
        rows: list[tuple[object, ...]] = []
        if w is not None:
            unit = dict(zip(w.served, advisor.expected_loads(game, w), strict=True))
            for k, route in enumerate(w.routes):
                share: dict[int, int] = {}
                for r in w.routes:
                    for c in r:
                        share[c] = share.get(c, 0) + 1
                load = sum(float(unit.get(c, 0)) / share[c] for c in route)
                names = Text()
                for j, c in enumerate(route):
                    if j:
                        names.append(" → ", self.ink.soft)
                    names.append(game.world.cities[c].name, self.ink.series[k % 5])
                rows.append((k + 1, f"{100 * load:.0f}%", game.sim.trip_days(w.city, route), names))
        self.query_one(Table).fill(("Truck", "Full", "Days", "Stops in order"), rows)
        self._details()

    def _route(self) -> int:
        w = self.base
        return min(max(0, self.query_one(Table).cursor_row), len(w.routes) - 1) if w else -1

    def on_data_table_row_highlighted(self) -> None:
        """Another truck was picked."""
        if not self.app.busy:
            self.at = 0
            self._details()

    def _details(self) -> None:
        w, ink, out = self.base, self.ink, Text()
        view = self.query_one(RegionMap)
        if w is None or not w.routes:
            view.over = MapLayers()
            view.refresh()
            out.append("No routes yet. Build a warehouse first (press 3).\n")
            self.facts(out)
            return
        k = self._route()
        route = w.routes[k]
        self.at = min(self.at, len(route) - 1)
        view.over = MapLayers(
            selected=route[self.at], routes=[[w.city, *r, w.city] for r in w.routes], highlight=k
        )
        view.refresh()
        plan = advisor.route_plan(self.game, w)
        yours = routing.total_cost(plan.problem, advisor.to_stops(plan, w.routes))
        answer: routing.VrpSolution | None = self.app.cache.get(f"routes {w.id} ortools")
        need = advisor.trucks_needed(self.game, w)
        out.append(f"{many(w.fleet, 'truck')}, {need} needed. ", f"bold {ink.base}")
        spare = w.fleet - need
        out.append("Buy more with +\n" if spare < 0 else "Sell some with -\n" if spare > 2
                   else "Good.\n", ink.bad if spare < 0 else ink.good)  # fmt: skip
        every = "every day" if w.route_every == 1 else f"every {w.route_every} days"
        out.append(f"Each town gets a visit {every} (f).\n")
        out.append(f"In use: {METHOD_WORDS[w.route_method]}\n")
        town = self.game.world.cities[route[self.at]]
        out.append(f"Chosen stop: {town.name}, open {town.window_open}:00 to "
                   f"{town.window_close}:00\n\n", ink.soft)  # fmt: skip
        tried = [(m, self.app.cache.get(f"routes {w.id} {m}"))
                 for m in ("nearest", "two_opt", "ortools")]  # fmt: skip
        if any(a for _, a in tried):
            low = min(a.cost for _, a in tried if a)
            out.append(f"{'Method':<11}{'Cost a run':>11}{'Worse by':>9}\n", "bold")
            for m, a in tried:
                if a:
                    name = {"nearest": "Quick rule", "two_opt": "2-opt", "ortools": "OR-Tools"}[m]
                    out.append(
                        f"{name:<11}{f'${a.cost:,.0f}':>11}{100 * (a.cost / low - 1):>8.1f}%\n"
                    )
            out.append("\n")
        if answer is not None:
            out.append_text(report_card(answer.info, ink, yours))
            out.append("The gap uses a cautious bound, so the plan is closer to perfect than it "
                       "looks.\n", ink.soft)  # fmt: skip
        else:
            out.append("Your routes cost ")
            out.append(f"${yours:,.0f} a run\n", "bold")
            out.append("Press o to let the solver try to beat them.\n")
        broken = routing.problems_with(plan.problem, advisor.to_stops(plan, w.routes))
        for line in broken[:3]:
            out.append(f"! {line}\n", ink.bad)
        self.facts(out)

    def action_use(self, method: str) -> None:
        """Plan with one of the three methods and use the result."""
        w = self.base
        if w is None or not self.ready():
            return
        plan = advisor.route_plan(self.game, w)

        def work() -> dict[str, routing.VrpSolution]:
            out = {"nearest": routing.solve_nearest(plan.problem)}
            out["two_opt"] = routing.solve_two_opt(plan.problem, out["nearest"].routes)
            if method == "ortools":
                out["ortools"] = routing.solve_ortools(
                    plan.problem, 4.0, begin=out["two_opt"].routes
                )
            return out

        def done(found: dict[str, routing.VrpSolution]) -> None:
            for name, answer in found.items():
                self.app.cache[f"routes {w.id} {name}"] = answer
            w.routes = advisor.to_cities(plan, found[method].routes)
            w.route_method = method
            text = f"Trucks now follow the plan from the {METHOD_WORDS[method].split(':')[0]}."
            self.told(Result(True, text), "solved:routes" if method == "ortools" else "")

        self.app.crunch("Planning routes", work, done)

    def _edit(self) -> tuple[Warehouse, int] | None:
        w = self.base
        if w is None or not w.routes or not self.ready():
            return None
        return w, self._route()

    def _edited(self, w: Warehouse) -> None:
        w.route_method = "hand"
        if self.game.auto["routes"] != "hand":
            self.game.auto["routes"] = "hand"
            self.app.notify("You are planning routes by hand now. Press m to hand them back.")
        self.show_all()

    def action_pick_stop(self, step: int) -> None:
        """Choose another stop."""
        w = self.base
        if w is not None and w.routes:
            self.at = (self.at + step) % len(w.routes[self._route()])
            self._details()

    def action_shift(self, step: int) -> None:
        """Visit a stop earlier or later."""
        found = self._edit()
        if found:
            w, k = found
            route, to = w.routes[k], self.at + step
            if 0 <= to < len(route):
                route[self.at], route[to] = route[to], route[self.at]
                self.at = to
                self._edited(w)

    def action_pass_on(self) -> None:
        """Give a stop to the next truck."""
        found = self._edit()
        if not found:
            return
        w, k = found
        if len(w.routes) < 2:
            w.routes.append([])
        city = w.routes[k].pop(self.at)
        other = w.routes[(k + 1) % len(w.routes)]
        if city not in other:
            other.append(city)
        w.routes = [r for r in w.routes if r]
        self.at = 0
        self._edited(w)

    def action_fleet(self, step: int) -> None:
        """Buy or sell a truck."""
        w = self.base
        if w is not None and not self.app.busy and w.fleet + step >= 0:
            self.told(self.game.set_fleet(w.id, w.fleet + step))

    def action_often(self) -> None:
        """Days between visits."""
        w = self.base
        if w is None or not self.ready():
            return
        w.route_every = w.route_every % 4 + 1
        text = f"Trucks now visit each town every {w.route_every} days. Fewer visits need fuller "
        self.app.cache.clear()
        self.app.crunch("Planning", lambda: self.game.manage(everything=True),
                        lambda _: self.told(Result(True, text + "shelves.")))  # fmt: skip

    def action_boss(self) -> None:
        """Hand routes to a rule or solver."""
        self.change_auto("routes")


# --- staff -----------------------------------------------------------------------------------

LETTERS = {OFF: "·", 0: "M", 1: "E", 2: "N"}


class StaffScreen(ToolScreen):
    """Workforce scheduling."""

    NAME = "staff"
    GUIDE = "STAFF: who works when? Change a shift with Enter, or press o for a plan."
    WORDS = ("CP-SAT", "Solver", "Optimality gap")
    HINTS: ClassVar[tuple[Hint, ...]] = (
        ("arrows", "pick a day", ""), ("enter", "change shift", ""),
        ("o", "ask the solver", "solve"), ("y", "simple rule", "simple"), ("+", "hire", "hire(1)"),
        ("-", "let go", "hire(-1)"), ("m", "who decides", "boss"), ("n", "next site", "next_base"),
    )  # fmt: skip
    BINDINGS: ClassVar = bindings(HINTS)

    def middle(self) -> ComposeResult:
        """Roster above, cover below."""
        yield Table(id="table")
        yield Static(id="cover")

    def prepare(self) -> None:
        """The roster needs a cell cursor."""
        self.query_one(Table).cursor_type = "cell"

    def show_game(self) -> None:
        """Fill the roster."""
        w, ink = self.base, self.ink
        top = f"{self.base_line()}\n{self.boss_line('staff')}"
        self.query_one("#top", Static).update(say(top, ink.soft))
        colors = {OFF: ink.faint, 0: ink.series[0], 1: ink.series[1], 2: ink.rival}
        rows = [
            (f"Worker {k + 1}", *(say(LETTERS[s], f"bold {colors[s]}") for s in row))
            for k, row in enumerate(w.roster if w else [])
        ]
        self.query_one(Table).fill(("", *WEEKDAYS), rows)
        out = Text()
        if w is None:
            out.append("Build a warehouse first (press 3).\n")
            self.facts(out)
            return
        need, have = advisor.staffing_need(self.game, w), workforce.coverage(w.roster)
        cover = say("\nHave/need ", "bold")
        cover.append("".join(f"{d:>5}" for d in WEEKDAYS) + "\n", ink.soft)
        for s in range(3):
            hours = ("6-14", "14-22", "22-6")[s]
            cover.append(f"{LETTERS[s]} {hours:<8}")
            for d in range(7):
                a, b = have[d][s], need[d][s]
                color = ink.bad if a < b else ink.warn if a > b + 1 else ink.good
                cover.append(f"{f'{a}/{b}':>5}", color)
            cover.append("\n")
        self.query_one("#cover", Static).update(cover)
        yours = workforce.plan_score(w.roster, need)
        plan: workforce.StaffPlan | None = self.app.cache.get(f"staff {w.id}")
        out.append(many(len(w.roster), "worker") + "\n", f"bold {ink.base}")
        out.append("M morning, E evening, N night, · day off\n\n", ink.soft)
        if plan is not None:
            out.append_text(report_card(plan.info, ink, yours))
        else:
            out.append("Your plan costs ")
            out.append(f"${yours:,.0f} a week\n", "bold")
            out.append("That is wages, plus $420 for each needed shift nobody works.\n"
                       "Press o to see the solver's plan.\n")  # fmt: skip
        broken = workforce.broken_rules(w.roster)
        out.append("\nLabour rules\n", f"bold {ink.info}")
        for line in workforce.LaborRules().describe():
            out.append(f" • {line}\n", ink.soft)
        if broken:
            for line in broken[:4]:
                out.append(f"✗ {line}\n", ink.bad)
        else:
            out.append("✓ Your plan follows every rule.\n", ink.good)
        self.facts(out)

    def on_data_table_cell_selected(self) -> None:
        """Enter steps a shift: off, morning, evening, night."""
        w, spot = self.base, self.query_one(Table).cursor_coordinate
        if w is None or spot.column < 1 or spot.row >= len(w.roster) or not self.ready():
            return
        row = w.roster[spot.row]
        now = row[spot.column - 1]
        row[spot.column - 1] = 0 if now == OFF else OFF if now == 2 else now + 1
        self._by_hand()

    def _by_hand(self) -> None:
        if self.game.auto["staff"] != "hand":
            self.game.auto["staff"] = "hand"
            self.app.notify("You are planning shifts by hand now. Press m to hand them back.")
        self.show_all()

    def action_hire(self, step: int) -> None:
        """Add or remove a worker."""
        w = self.base
        if w is None or not self.ready():
            return
        if step > 0:
            w.roster.append([0, 0, 0, 0, 0, OFF, OFF])
        elif len(w.roster) > 1:
            w.roster.pop(min(self.query_one(Table).cursor_row, len(w.roster) - 1))
        self._by_hand()

    def action_solve(self) -> None:
        """CP-SAT roster."""
        w = self.base
        if w is None or not self.ready():
            return
        need = advisor.staffing_need(self.game, w)

        def done(plan: workforce.StaffPlan) -> None:
            self.app.cache[f"staff {w.id}"] = plan
            w.roster = [row[:] for row in plan.roster]
            self.told(Result(True, f"{len(plan.roster)} people now follow the solver's plan."),
                      "solved:staff")  # fmt: skip

        self.app.crunch(
            "Writing the weekly plan", lambda: workforce.solve_roster(need, time_limit=4.0), done
        )

    def action_simple(self) -> None:
        """Five-on, two-off rule."""
        w = self.base
        if w is not None and self.ready():
            w.roster = workforce.simple_roster(advisor.staffing_need(self.game, w)).roster
            self.told(Result(True, "Everyone now works five days and rests two."))

    def action_boss(self) -> None:
        """Hand staffing to a rule or solver."""
        self.change_auto("staff")


# --- docks -----------------------------------------------------------------------------------


class DocksScreen(ToolScreen):
    """Queueing."""

    NAME = "docks"
    GUIDE = "DOCKS: do trucks wait for a loading door? Try door counts with + and -."
    WORDS = ("M/M/c", "Utilization", "OTIF")
    HINTS: ClassVar[tuple[Hint, ...]] = (
        ("+", "try one more door", "try_doors(1)"), ("-", "one fewer", "try_doors(-1)"),
        ("b", "build a door ($45k)", "build"), ("n", "next site", "next_base"),
    )  # fmt: skip
    BINDINGS: ClassVar = bindings(HINTS)

    def __init__(self) -> None:
        super().__init__()
        self.extra = 0

    def middle(self) -> ComposeResult:
        """A chart and a table of door counts."""
        yield Paint(id="chart")
        yield VerticalScroll(Static(id="doors"))

    DEFAULT_CSS = "DocksScreen Paint { height: 50%; }"

    def show_game(self) -> None:
        """Compare theory with what the simulation measured."""
        w, ink, out = self.base, self.ink, Text()
        self.query_one("#top", Static).update(say(self.base_line(), ink.soft))
        report = advisor.dock_report(self.game, w) if w else None
        chart, doors = self.query_one("#chart", Paint), self.query_one("#doors", Static)
        if w is None or report is None:
            chart.show(lambda *_: say("The docks need a few days of trucks first. Press w.",
                                       ink.soft))  # fmt: skip
            doors.update("")
            out.append("No measurements yet.\n")
            self.facts(out)
            return
        rate = 1 / report.service
        count = max(1, report.doors + self.extra)
        guess = queueing.mmc(report.arrivals, rate, count)
        now = report.theory
        out.append(f"{report.doors} doors now\n", f"bold {ink.base}")
        out.append(f"{report.arrivals:.2f} trucks arrive an hour. Each needs a door for "
                   f"{60 * report.service:.0f} minutes.\n\n")  # fmt: skip

        def wait(hours: float) -> str:
            return "endless line" if math.isinf(hours) else f"{60 * hours:.0f} min"

        out.append(f"{'Average wait':<18}\n", f"bold {ink.info}")
        out.append(f"  Formula (M/M/c)   {wait(now.wq):>12}\n")
        out.append(f"  Measured          {wait(report.measured_wait):>12}\n", "bold")
        out.append(f"  over the last {report.samples} trucks\n\n", ink.soft)
        out.append(f"Doors busy {100 * min(1.0, now.rho):.0f}% of staffed time. ")
        out.append(f"{100 * now.p_wait:.0f}% of trucks should have to wait.\n\n")
        best = queueing.doors_needed(report.arrivals, rate, 0.25)
        info = SolveInfo("Loading doors", "Erlang C formula", float(best), "doors", float(best),
                         proven=True)  # fmt: skip
        out.append("Fewest doors for a wait under 15 min: ", ink.soft)
        out.append(f"{best}\n", "bold")
        off = report.doors - best
        out.append("Your choice: ", ink.soft)
        words = "exactly right" if off == 0 else f"{abs(off)} {'spare' if off > 0 else 'too few'}"
        out.append(f"{report.doors} doors, {words}\n", ink.bad if off < 0 else ink.good)
        out.append(f"Optimality gap: {info.gap_text()}, instantly\n", ink.soft)
        out.append("\nWhy do the two waits differ?\n", f"bold {ink.info}")
        out.append(" • The formula thinks trucks turn up at random all day. Yours leave in a "
                   "morning rush, so real lines are longer.\n"
                   " • Outgoing trucks go first here. The formula serves in order.\n"
                   " • More morning workers make each door faster too.\n")  # fmt: skip
        self.facts(out)
        least = max(1, math.floor(report.arrivals / rate) + 1)
        options = list(range(least, max(least + 7, count + 2, report.doors + 2)))
        waits = [60 * queueing.mmc(report.arrivals, rate, k).wq for k in options]
        span = options[-1] - options[0]

        def draw(wide: int, high: int, i: Ink) -> Text:
            head = say("Average wait in minutes for each number of doors (formula)\n", "bold")
            marks = [((report.doors - options[0]) / span, "now", i.base)]
            if self.extra:
                marks.append(((count - options[0]) / span, "try", i.info))
            marks = [m for m in marks if 0 <= m[0] <= 1]
            return head + line_chart([(waits, i.series[0])], wide, high - 1, i, marks, zero=True,
                                     xs=(f"{options[0]} doors", f"{options[-1]} doors"))  # fmt: skip

        chart.show(draw)
        text = say(f"\nWith {count} doors: ", "bold")
        text.append(f"wait {wait(guess.wq)}, doors busy {100 * min(1.0, guess.rho):.0f}%, "
                    f"{guess.lq:.1f} trucks in line\n" if guess.stable else
                    "trucks come faster than doors can load, so the line never ends\n",
                    ink.good if guess.stable else ink.bad)  # fmt: skip
        text.append("\nDoors   Average wait   Busy\n", "bold")
        for k, minutes in zip(options, waits, strict=True):
            mark = "► " if k == report.doors else "  "
            busy = 100 * report.arrivals / rate / k
            text.append(f"{mark}{k:>3}{minutes:>12.1f} min{busy:>6.0f}%\n",
                        f"bold {ink.base}" if k == count else "")  # fmt: skip
        doors.update(text)

    def action_try_doors(self, step: int) -> None:
        """What if there were more or fewer doors?"""
        w = self.base
        if w is not None:
            self.extra = max(1 - w.doors, min(20, self.extra + step))
            self.show_game()

    def action_next_base(self) -> None:
        """Forget the trial when changing warehouse."""
        self.extra = 0
        super().action_next_base()

    def action_build(self) -> None:
        """Add a door."""
        w = self.base
        if w is not None and self.ready():
            self.extra = 0
            self.told(self.game.add_door(w.id))


__all__ = [
    "DocksScreen", "ForecastScreen", "RoutesScreen", "SitesScreen",
    "StaffScreen", "StockScreen",
]  # fmt: skip
