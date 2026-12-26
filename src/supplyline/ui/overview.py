"""Screens that show how things are going: map, numbers, money, rivals, deals, prices and more."""

from __future__ import annotations

import time
from typing import ClassVar

import numpy as np
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Static

from supplyline.economy import ledger as L
from supplyline.game import advisor
from supplyline.game.consultant import Finding, consultant_report
from supplyline.game.contracts import ACTIVE, OFFERED, Contract
from supplyline.game.export import export_csv, export_html
from supplyline.game.game import Result
from supplyline.game.rivals import STYLES, contract_chance
from supplyline.sim.state import SIZES, TRUCK_PRICE
from supplyline.solvers.result import SolveInfo
from supplyline.types import DAYS_PER_QUARTER, day_label, many
from supplyline.ui.base import (
    GameScreen,
    Hint,
    Paint,
    Table,
    bindings,
    event_line,
    report_card,
    words_box,
)
from supplyline.ui.draw import Ink, bar_chart, line_chart, money, say, sparkline
from supplyline.ui.mapview import LEGEND, MapLayers, RegionMap, neighbour
from supplyline.ui.menus import Confirm

SIZE_KEYS = tuple(SIZES)


class MapScreen(GameScreen):
    """The region."""

    NAME = "map"
    GUIDE = "MAP: your region right now. Pick a city with the arrow keys, then press d."
    WORDS = ("Fill rate", "OTIF", "Market share")
    HINTS: ClassVar[tuple[Hint, ...]] = (
        ("arrows", "pick city", ""), ("b", "build here", "build"), ("z", "size", "size"),
        ("t", "serve or drop city", "serve"), ("x", "close site", "close_site"),
        ("n", "next site", "jump"),
    )  # fmt: skip
    BINDINGS: ClassVar = [
        *bindings(HINTS),
        ("up", "step(0, -1)"), ("down", "step(0, 1)"), ("left", "step(-1, 0)"),
        ("right", "step(1, 0)"),
    ]  # fmt: skip

    def __init__(self) -> None:
        super().__init__()
        self.size_key = "M"

    def body(self) -> ComposeResult:
        """Map on the left, facts on the right."""
        with Horizontal(id="body"):
            with Vertical(classes="main"):
                yield RegionMap(self.game, MapLayers(selected=self.app.city), id="map")
                yield Static(LEGEND, id="legend", markup=False)
            yield VerticalScroll(Static(id="facts"), classes="side", can_focus=False)

    def show_game(self) -> None:
        """Refresh the map and the city facts."""
        view = self.query_one(RegionMap)
        view.over.selected = self.app.city
        view.refresh()
        self.query_one("#facts", Static).update(self._facts())

    def _facts(self) -> Text:
        game, ink, city = self.game, self.ink, self.app.city
        c, town = game.company, game.world.cities[city]
        out = Text()
        out.append(town.name + "\n", f"bold {ink.base}")
        kind = [w for w, on in (
            ("port", town.is_port), ("rail hub", town.is_rail), ("airport", town.is_airport),
            ("island", town.landmass > 0)) if on]  # fmt: skip
        rich = "rich" if town.income > 1.12 else "poor" if town.income < 0.88 else "average income"
        out.append(f"{town.population:,} people, {', '.join([rich, *kind])}\n")
        out.append(
            f"Shops take trucks {town.window_open}:00 to {town.window_close}:00.\n", ink.soft
        )
        own = next((w for w in c.warehouses if w.city == city), None)
        server = next((w for w in c.warehouses if city in w.served), None)
        if own is not None:
            used = float(own.stock.sum(axis=1) @ game.sim.volume) / own.spec.capacity_m3
            out.append(f"\nYour {own.spec.label.lower()} warehouse\n", "bold")
            out.append(f"{100 * used:.0f}% full, {many(own.fleet, 'truck')}, {many(len(own.roster), 'worker')}, "
                       f"{many(len(own.served), 'city')}\n")  # fmt: skip
        else:
            price = game.build_cost(city, self.size_key)
            out.append(f"\nA {SIZES[self.size_key].label.lower()} warehouse here: ", ink.soft)
            out.append(f"{money(price)}", "bold")
            out.append(f" + trucks at {money(TRUCK_PRICE)}\n", ink.soft)
        if server is not None:
            health = float(game.sim.stock_health()[city])
            color = ink.good if health > 0.66 else ink.warn if health > 0.33 else ink.bad
            out.append(f"Served from {game.world.cities[server.city].name}. Shelves ")
            out.append(f"{100 * health:.0f}% full\n", f"bold {color}")
            out.append(f"Shoppers feel served {100 * c.fill_seen[city]:.0f}%, "
                       f"they know you {100 * c.brand[city]:.0f}%\n", ink.soft)  # fmt: skip
        else:
            out.append("Nobody from your company sells here.\n", ink.soft)
        if game.goals():
            out.append("\nGoals (one star each)\n", f"bold {ink.info}")
            for g in game.goals():
                met = g.met(game.metric(g.metric))
                out.append("★ " if met else "☆ ", ink.good if met else ink.soft)
                out.append(g.text() + "\n")
        out.append(f"\n{many(sum(t.stage in (3, 4) for t in c.trips), 'truck')} on the road, "
                   f"{many(len(c.inbound), 'supplier order')} coming\n")  # fmt: skip
        for s in game.sim.active[:3]:
            out.append(f"! {s.text}\n", ink.warn)
        out.append("\nRoads: ", ink.soft)
        out.append("busy ", ink.warn)
        out.append("jammed\n\n", ink.bad)
        out.append_text(words_box(self.WORDS, ink))
        return out

    def _pick(self, city: int) -> None:
        self.app.city = city
        own = next((w for w in self.game.company.warehouses if w.city == city), None)
        if own is not None:
            self.app.wid = own.id
        self.app.tutor("moved")
        if not self.app.busy:
            self.show_game()

    def action_step(self, dx: int, dy: int) -> None:
        """Move to the next city in a direction."""
        self._pick(neighbour(self.game, self.app.city, dx, dy))

    def on_region_map_city_picked(self, event: RegionMap.CityPicked) -> None:
        """A click on the map."""
        self._pick(event.city)

    def action_jump(self) -> None:
        """Select the next warehouse."""
        self.action_next_base()
        if self.base:
            self._pick(self.base.city)

    def action_size(self) -> None:
        """Small, medium, large."""
        self.size_key = SIZE_KEYS[(SIZE_KEYS.index(self.size_key) + 1) % len(SIZE_KEYS)]
        self.show_game()

    def action_build(self) -> None:
        """Build a warehouse in the selected city."""
        if self.ready():
            build(self, self.app.city, self.size_key)

    def action_close_site(self) -> None:
        """Close the warehouse in the selected city."""
        close(self, self.app.city)

    def action_serve(self) -> None:
        """Serve a city from the chosen warehouse, or drop it."""
        if not self.ready():
            return
        city, base = self.app.city, self.base
        if base is None:
            self.app.notify("Build a warehouse first.", severity="warning")
            return
        served = any(city in w.served for w in self.game.company.warehouses)
        self.app.crunch(
            "Planning", lambda: self.game.toggle_city(city, None if served else base.id), self.told
        )


def build(screen: GameScreen, city: int, size: str) -> None:
    """Ask, then open a warehouse."""
    game = screen.game
    spec, name = SIZES[size], game.world.cities[city].name

    def go(yes: bool | None) -> None:
        if yes:
            screen.app.crunch(
                "Building", lambda: game.open_warehouse(city, size),
                lambda r: _built(screen, city, r),
            )  # fmt: skip

    screen.app.push_screen(
        Confirm(
            f"Build a {spec.label.lower()} warehouse in {name}?",
            f"It costs {money(game.build_cost(city, size))}, plus trucks and opening stock. It "
            f"holds {spec.capacity_m3:,.0f} cubic metres and has {spec.doors} loading doors. "
            f"Running it costs about ${spec.daily_cost:,.0f} a day. "
            f"You have {money(game.company.ledger.cash / 100)}.",
        ),
        go,
    )


def _built(screen: GameScreen, city: int, result: Result) -> None:
    own = next((w for w in screen.game.company.warehouses if w.city == city), None)
    if own is not None:
        screen.app.wid = own.id
    screen.told(result)


def close(screen: GameScreen, city: int) -> None:
    """Ask, then close a warehouse."""
    game = screen.game
    own = next((w for w in game.company.warehouses if w.city == city), None)
    if not screen.ready():
        return
    if own is None:
        screen.app.notify("You have no warehouse in this city.", severity="warning")
        return
    wid = own.id

    def go(yes: bool | None) -> None:
        if yes:
            screen.app.crunch("Closing", lambda: game.close_warehouse(wid), screen.told)

    screen.app.push_screen(
        Confirm(f"Close the {game.world.cities[city].name} warehouse?",
                "The building, trucks and goods are sold for less than you paid. Your other "
                "warehouses take over its cities if they can."), go,
    )  # fmt: skip


PERIODS = ((28, "the last 4 weeks"), (91, "the last quarter"), (364, "the last year"))


class NumbersScreen(GameScreen):
    """The dashboard."""

    NAME = "numbers"
    GUIDE = "NUMBERS: is your company healthy? Fix the row with ! first."
    WORDS = ("Fill rate", "OTIF", "Inventory turns", "Market share")
    HINTS: ClassVar[tuple[Hint, ...]] = (("t", "change period", "period"),)
    BINDINGS: ClassVar = bindings(HINTS)

    def __init__(self) -> None:
        super().__init__()
        self.period = 0

    def body(self) -> ComposeResult:
        """Rows with sparklines, then charts."""
        with VerticalScroll(id="body"):
            yield Static(id="rows")
            with Horizontal(classes="charts"):
                yield Paint(id="chart")
                yield Paint(id="costs")
            yield Static(id="words")

    DEFAULT_CSS = """
    NumbersScreen .charts { height: 12; margin-top: 1; }
    NumbersScreen Paint { height: 12; margin: 0 1; }
    NumbersScreen Paint { text-wrap: nowrap; text-overflow: clip; }
    NumbersScreen #rows { text-wrap: nowrap; text-overflow: ellipsis; }
    """

    def action_period(self) -> None:
        """Four weeks, a quarter or a year."""
        self.period = (self.period + 1) % len(PERIODS)
        self.show_game()

    def show_game(self) -> None:
        """Fill the dashboard."""
        ink, game = self.ink, self.game
        days, label = PERIODS[self.period]
        k, d = game.kpis(days), game.company.daily

        def series(top: str, low: str | None = None) -> list[float]:
            a = np.array(d.get(top, [])[-days:], dtype=np.float64)
            if low is None or not len(a):
                return [float(x) for x in a]
            b = np.array(d[low][-days:], dtype=np.float64)
            return [x / y if y > 0 else 1.0 for x, y in zip(a, b, strict=True)]

        width = 26 if self.app.size.width >= 100 else 14
        rows = [
            ("Fill rate", f"{100 * k['fill']:.1f}%", series("sold", "demand"),
             k["fill"] >= 0.95, "goal 95%: raise stock or add trucks when low"),
            ("OTIF", f"{100 * k['otif']:.1f}%", series("good_drops", "drops"),
             k["otif"] >= 0.88, "goal 88%: more trucks, staff or doors help"),
            ("Inventory turns", f"{k['turns']:.1f} a year", series("stock_value"),
             k["turns"] >= 12, "line shows money in stock; less is leaner"),
            ("Cost per case", f"${k['cost_unit']:.2f}", series("operating", "units"),
             True, "trucks, people, rent, waste"),
            ("Spoiled", f"{100 * k['spoilage']:.1f}%", series("spoiled"),
             k["spoilage"] <= 0.07, "part of sales thrown away"),
            ("Market share", f"{100 * k['share']:.1f}%", series("share"), True,
             "your part of the region"),
            ("Cash", money(k["cash"]), series("cash"), k["cash"] > 0, "money in the bank"),
        ]  # fmt: skip
        out = say(f"Averages over {label} (t changes this)\n", ink.soft)
        for name, value, data, fine, tip in rows:
            out.append("✓ " if fine else "! ", f"bold {ink.good if fine else ink.bad}")
            out.append(f"{name:<16}")
            out.append(f"{value:>13}  ", "bold")
            out.append(sparkline(data, width).ljust(width) + "  ", ink.series[0])
            out.append(tip + "\n", ink.soft)
        self.query_one("#rows", Static).update(out)
        fill = [100 * v for v in series("sold", "demand")]
        first = f"{min(days, len(fill))} days ago"

        def service(w: int, h: int, i: Ink) -> Text:
            head = say("Fill rate, % per day\n", "bold")
            return head + line_chart([(fill, i.series[0])], w, h - 1, i, xs=(first, "today"))

        income = game.company.ledger.quarter_income()
        if game.day % DAYS_PER_QUARTER == 0 and game.company.ledger.statements:
            income = game.company.ledger.statements[-1].income
        costs = sorted(
            ((L.LABELS[a], income[a] / 100) for a in L.EXPENSES if income[a] > 0),
            key=lambda r: -r[1],
        )

        def spending(w: int, h: int, i: Ink) -> Text:
            return say("Where the money goes this quarter\n", "bold") + bar_chart(
                costs[: h - 2], w, i
            )

        self.query_one("#chart", Paint).show(service)
        self.query_one("#costs", Paint).show(spending)
        self.query_one("#words", Static).update(words_box(self.WORDS, ink))


class MoneyScreen(GameScreen):
    """Statements and loans."""

    NAME = "money"
    GUIDE = "MONEY: what came in, what went out, what you own. Borrow with b, repay with y."
    WORDS = ("Income statement", "Balance sheet", "Net worth", "Quarter")
    HINTS: ClassVar[tuple[Hint, ...]] = (
        ("b", "borrow $500k", "borrow"), ("y", "repay $500k", "repay"),
        ("[", "older quarter", "older(1)"), ("]", "newer", "older(-1)"),
        ("x", "save as CSV and web page", "export"),
    )  # fmt: skip
    BINDINGS: ClassVar = bindings(HINTS)

    def __init__(self) -> None:
        super().__init__()
        self.back = 0  # 0 is the running quarter

    def body(self) -> ComposeResult:
        """Two columns of figures."""
        with Horizontal(id="body"):
            yield VerticalScroll(Static(id="income"), classes="main")
            yield VerticalScroll(Static(id="balance"), classes="side")

    def _statement(self) -> L.Statement:
        book = self.game.company.ledger
        if self.back == 0:
            return book.snapshot(self.game.quarter)
        return book.statements[-self.back]

    def show_game(self) -> None:
        """Fill both columns."""
        ink, s, book = self.ink, self._statement(), self.game.company.ledger
        state = "so far" if self.back == 0 else "closed"
        out = say(f"Income statement, quarter {s.quarter + 1} ({state})\n", f"bold {ink.info}")

        def row(name: str, amount: int, bold: bool = False) -> None:
            out.append(f"{name:<31}", "bold" if bold else "")
            color = ink.bad if amount < 0 else ""
            out.append(f"{amount / 100:>11,.0f}\n", f"{'bold ' if bold else ''}{color}".strip())

        for key in L.INCOME:
            if s.income[key]:
                row(L.LABELS[key], s.income[key])
        row("Money in", s.revenue, True)
        for key in sorted(L.EXPENSES, key=lambda k: -s.income[k]):
            if s.income[key]:
                row("  " + L.LABELS[key], -s.income[key])
        row("Profit" if s.profit >= 0 else "Loss", s.profit, True)
        out.append("\nCash\n", f"bold {ink.info}")
        row("Cash at the start", s.opening_cash)
        for key, name in (("operating", "Running the business"), ("investing", "Buildings, trucks"),
                          ("financing", "Loans and owners")):  # fmt: skip
            row("  " + name, s.cash_flow[key])
        row("Cash at the end", s.balance[L.CASH], True)
        self.query_one("#income", Static).update(out)
        out = say("What you own\n", f"bold {ink.info}")

        def line(name: str, amount: int, bold: bool = False) -> None:
            out.append(f"{name:<21}", "bold" if bold else "")
            out.append(f"{amount / 100:>10,.0f}\n", "bold" if bold else "")

        for key in L.ASSETS:
            line(L.LABELS[key], s.balance[key])
        line("Total", s.assets, True)
        out.append("What you owe\n", f"bold {ink.info}")
        line(L.LABELS[L.LOANS], s.balance[L.LOANS])
        line("Your net worth", s.equity, True)
        right = "✓ Both sides match to the cent.\n" if s.balances() else "The books are wrong!\n"
        out.append(right, ink.good if s.balances() else ink.bad)
        room = max(0, L.loan_limit(book.equity) - book.loans) / 100
        rate = 100 * L.loan_rate(book.loans, book.equity)
        out.append(
            f"\nThe bank would lend {money(room)} more. Your rate is {rate:.1f}% a year.\n\n"
        )
        if len(book.statements) > 1:
            out.append("Profit by quarter\n", f"bold {ink.info}")
            out.append_text(bar_chart(
                [(f"Quarter {x.quarter + 1}", x.profit / 100) for x in book.statements[-6:]],
                31, ink,
            ))  # fmt: skip
            out.append("\n\n")
        out.append_text(words_box(self.WORDS, ink))
        self.query_one("#balance", Static).update(out)

    def action_older(self, step: int) -> None:
        """Look at another quarter."""
        self.back = min(len(self.game.company.ledger.statements), max(0, self.back + step))
        self.show_game()

    def action_borrow(self) -> None:
        """Take a loan."""
        if not self.app.busy:
            self.told(self.game.borrow(500_000))

    def action_repay(self) -> None:
        """Pay some back."""
        if not self.app.busy:
            self.told(self.game.repay(500_000))

    def action_export(self) -> None:
        """Write the quarter to files."""
        if self.app.busy:
            return
        quarter = self._statement().quarter
        table, page = export_csv(self.game, quarter), export_html(self.game, quarter)
        self.app.notify(f"Saved {table.name} and {page.name} in {page.parent}", timeout=10)


class RivalsScreen(GameScreen):
    """Market share."""

    NAME = "rivals"
    GUIDE = "RIVALS: who sells how much. Win more with full shelves, fair prices and ads."
    WORDS = ("Market share", "Solver")
    HINTS: ClassVar[tuple[Hint, ...]] = (("p", "change your prices", "app.go('prices')"),)

    def body(self) -> ComposeResult:
        """Chart above, table below."""
        with VerticalScroll(id="body"):
            yield Static(id="key")
            yield Paint(id="chart")
            yield Static(id="table")

    DEFAULT_CSS = "RivalsScreen Paint { height: 11; }"

    def show_game(self) -> None:
        """Fill the chart and the table."""
        ink, game = self.ink, self.game
        rivals, history = game.league.rivals, game.share_history[-104:]
        names = ["You", *(r.name for r in rivals)]
        key = say("Market share in %, week by week:  ", "bold")
        for k, name in enumerate(names):
            key.append("━━ ", f"bold {ink.series[k]}")
            key.append(name + "   ")
        self.query_one("#key", Static).update(key)
        lines = [([100 * row[k] for row in history], k) for k in range(len(names))]

        def draw(w: int, h: int, i: Ink) -> Text:
            if not history:
                return say("The first point appears after one week. Press w.", i.soft)
            return line_chart([(v, i.series[k]) for v, k in lines], w, h, i, zero=True,
                              xs=(f"{len(history)} weeks ago", "now"))  # fmt: skip

        self.query_one("#chart", Paint).show(draw)
        out = say(f"\n{'Company':<20}{'Share':>7}{'Sites':>7}{'Price':>7}{'Week profit':>13}  Style\n",
                   "bold")  # fmt: skip
        k28 = game.kpis(28)
        d = game.company.daily
        week = sum(d["revenue"][-7:]) - sum(d["goods"][-7:]) - sum(d["operating"][-7:]) if d else 0
        price = float(np.mean(game.company.price[np.array(game.company.carry)]))
        out.append(f"{'You':<20}{100 * k28['share']:>6.1f}%{len(game.company.warehouses):>7}"
                   f"{100 * price:>6.0f}%{money(week):>13}  {game.config.company}\n",
                   f"bold {ink.series[0]}")  # fmt: skip
        for r in rivals:
            out.append(f"{r.name:<20}{100 * r.share:>6.1f}%{len(r.sites):>7}{100 * r.price:>6.0f}%"
                       f"{money(r.profit):>13}  {'Closed down' if r.bust else r.spec.motto}\n")  # fmt: skip
        if not rivals:
            out.append("There are no rivals in this game. Small local shops sell the rest.\n")
        news = [n for r in rivals for n in r.news[-2:]]
        if news:
            out.append("\nLatest moves\n", f"bold {ink.info}")
            for n in news:
                out.append(f" • {n}\n")
        if any(STYLES[r.style].solver for r in rivals):
            out.append("\nSimplex & Sons runs the same solvers as you, every quarter.\n", ink.soft)
        out.append("\n")
        out.append_text(words_box(self.WORDS, ink))
        self.query_one("#table", Static).update(out)


class ContractsScreen(GameScreen):
    """The deals board."""

    NAME = "contracts"
    GUIDE = "CONTRACTS: steady deals with fines for late goods. Pick one, then bid."
    WORDS = ("OTIF",)
    HINTS: ClassVar[tuple[Hint, ...]] = (
        ("↑↓", "pick", ""), ("-", "bid low", "bid('low')"), ("f", "bid fair", "bid('fair')"),
        ("+", "bid high", "bid('high')"), ("x", "cancel a running deal", "drop"),
    )  # fmt: skip
    BINDINGS: ClassVar = bindings(HINTS)

    def body(self) -> ComposeResult:
        """Table and details."""
        with Horizontal(id="body"):
            yield Table(id="table")
            yield VerticalScroll(Static(id="facts"), classes="side", can_focus=False)

    def opened(self) -> None:
        """Start on the table."""
        super().opened()
        self.query_one(Table).focus()

    def _rows(self) -> list[Contract]:
        order = {ACTIVE: 0, OFFERED: 1}
        return sorted(self.game.contracts, key=lambda k: (order.get(k.status, 2), -k.id))[:60]

    def _chosen(self) -> Contract | None:
        rows, k = self._rows(), self.query_one(Table).cursor_row
        return rows[k] if 0 <= k < len(rows) else None

    def show_game(self) -> None:
        """List the deals."""
        world, day = self.game.world, self.game.day
        rows = [
            (k.status, k.firm, world.products[k.product].name, world.cities[k.city].name,
             f"{k.cases:,}", k.weeks, f"${k.price:,.2f}",
             f"{k.expires - day} days" if k.status == OFFERED else "")
            for k in self._rows()
        ]  # fmt: skip
        self.query_one(Table).fill(
            ("State", "Retailer", "Goods", "City", "Cases/week", "Weeks", "Pays", "Closes in"), rows
        )
        self._details()

    def on_data_table_row_highlighted(self) -> None:
        """Another row was picked."""
        if not self.app.busy:
            self._details()

    def _details(self) -> None:
        ink, game, k = self.ink, self.game, self._chosen()
        out = Text()
        if k is None:
            out.append("No deals yet. New ones appear most weeks. Press w to play a week.\n")
        else:
            item = game.world.products[k.product]
            out.append(f"{k.firm}\n", f"bold {ink.base}")
            out.append(f"Wants {k.cases:,} cases of {item.name} in {game.world.cities[k.city].name} "
                       f"every week for {k.weeks} weeks, within {k.days_allowed} days.\n")  # fmt: skip
            out.append("Fine for each late or missing case: ")
            out.append(f"${k.penalty:,.2f}\n", f"bold {ink.bad}")
            left = (k.price - item.unit_cost) * k.cases * k.weeks
            out.append(f"Goods cost ${item.unit_cost:,.2f}, so at this price ")
            out.append(f"{money(left)}", "bold")
            out.append(" is left for driving and profit.\n")
            if k.status == OFFERED and game.company.warehouses:
                near = min(float(game.nets.truck.hours[w.city, k.city])
                           for w in game.company.warehouses)  # fmt: skip
                out.append(f"Your nearest warehouse is {near:.0f} hours away.\n\n")
                for name, ratio in (("low", 0.94), ("fair", 1.0), ("high", 1.06)):
                    chance = 0.95
                    if game.league.rivals:
                        chance = contract_chance(ratio, game.kpis(28)["otif"])
                    out.append(f"Bid {name:<5}", "bold")
                    out.append(f"${k.price * ratio:>8,.2f}  wins about {100 * chance:.0f}%\n")
            elif k.status != OFFERED:
                out.append(f"\nOn time so far: {100 * k.on_time_rate():.0f}%\n")
                out.append(f"Earned ${k.earned:,.0f}, fined ${k.fined:,.0f}\n")
        out.append("\n")
        out.append_text(words_box(self.WORDS, ink))
        self.query_one("#facts", Static).update(out)

    def action_bid(self, level: str) -> None:
        """Send a bid."""
        k = self._chosen()
        if k is not None and not self.app.busy:
            self.told(self.game.bid(k.id, level))

    def action_drop(self) -> None:
        """Cancel a running contract."""
        k = self._chosen()
        if k is not None and not self.app.busy:
            self.told(self.game.cancel_contract(k.id))


class PricesScreen(GameScreen):
    """Prices and ads."""

    NAME = "prices"
    GUIDE = "PRICES: cheaper sells more, dearer earns more on each. Try + and -, or o."
    WORDS = ("Elasticity", "Market share", "Solver")
    HINTS: ClassVar[tuple[Hint, ...]] = (
        ("↑↓", "pick", ""), ("+", "dearer", "price(0.02)"), ("-", "cheaper", "price(-0.02)"),
        ("o", "ask the solver", "best"), ("a", "best for all", "all"), ("g", "ads", "ads"),
        ("t", "sell or drop", "carry"),
    )  # fmt: skip
    BINDINGS: ClassVar = bindings(HINTS)

    def body(self) -> ComposeResult:
        """Table, curve, facts."""
        with Horizontal(id="body"):
            with Vertical(classes="main"):
                yield Table(id="table")
                yield Paint(id="chart")
            yield VerticalScroll(Static(id="facts"), classes="side", can_focus=False)

    DEFAULT_CSS = "PricesScreen Paint { height: 45%; }"

    def opened(self) -> None:
        """Start on the table."""
        super().opened()
        table = self.query_one(Table)
        self.point_at_product()
        table.focus()

    def show_game(self) -> None:
        """List prices."""
        c, rows = self.game.company, []
        for p in self.list_products(everything=True):
            item = self.game.world.products[p]
            daily = float(c.forecast[:, p].sum())
            price = item.price * float(c.price[p])
            rows.append((item.name if c.carry[p] else f"({item.name})", f"${item.unit_cost:,.2f}",
                         f"${price:,.2f}", f"{100 * c.price[p]:.0f}%", f"{daily:,.0f}",
                         "yes" if c.carry[p] else "no"))  # fmt: skip
        self.query_one(Table).fill(
            ("Product", "You pay", "You charge", "Level", "Sold a day", "Selling?"), rows
        )
        self._details()

    def on_data_table_row_highlighted(self) -> None:
        """Another product was picked."""
        if not self.app.busy:
            self.pick_product()
            self._details()

    def _solve(self, p: int) -> tuple[list[float], list[float], SolveInfo, float]:
        start = time.perf_counter()
        levels, profit = advisor.price_curve(self.game, p)
        k, item = int(np.argmax(profit)), self.game.world.products[p]
        info = SolveInfo("Best price", "Full search", float(profit[k]), bound=float(profit[k]),
                         proven=True, maximize=True)  # fmt: skip
        info.seconds = time.perf_counter() - start
        info.why = [
            f"At {100 * levels[k]:.0f}% of the normal price, one more dollar scares away as much "
            "profit as it brings.",
            f"Elasticity {item.elasticity:.1f}: "
            + ("buyers run from high prices." if item.elasticity > 1.6 else
               "buyers barely mind the price." if item.elasticity < 1.3 else
               "buyers notice the price."),
            "It assumes that rivals keep their prices.",
        ]  # fmt: skip
        return levels.tolist(), profit.tolist(), info, float(levels[k])

    def _details(self) -> None:
        ink, p, c = self.ink, self.app.product, self.game.company
        levels, profit, info, best = self._solve(p)
        mine = float(c.price[p])
        yours = float(np.interp(mine, levels, profit))
        span = levels[-1] - levels[0]

        def draw(w: int, h: int, i: Ink) -> Text:
            head = say(f"Yearly profit from {self.game.world.products[p].name} at each price\n",
                        "bold")  # fmt: skip
            marks = [((best - levels[0]) / span, "best", i.good),
                     ((min(max(mine, levels[0]), levels[-1]) - levels[0]) / span, "you", i.base)]  # fmt: skip
            return head + line_chart([(profit, i.series[0])], w, h - 1, i, marks,
                                     xs=("70% of normal price", "145%"))  # fmt: skip

        self.query_one("#chart", Paint).show(draw)
        ads = ("none", "local", "regional", "everywhere")[c.marketing]
        out = say(f"Ads: {ads} (g changes it)\n\n")
        out.append_text(report_card(info, ink, yours))
        out.append("\n")
        out.append_text(words_box(self.WORDS, ink))
        self.query_one("#facts", Static).update(out)

    def action_price(self, change: float) -> None:
        """Nudge the price."""
        if not self.app.busy:
            p = self.app.product
            self.told(self.game.set_price(p, float(self.game.company.price[p]) + change))

    def action_best(self) -> None:
        """Use the solver's price."""
        if not self.app.busy:
            self.told(self.game.set_price(self.app.product, self._solve(self.app.product)[3]))

    def action_all(self) -> None:
        """Use the solver's price for everything you sell."""
        if self.app.busy:
            return
        for p, on in enumerate(self.game.company.carry):
            if on:
                self.game.set_price(p, self._solve(p)[3])
        self.told(Result(True, "Every product now has its most profitable price."))

    def action_ads(self) -> None:
        """Step through the ad levels."""
        if not self.app.busy:
            self.told(self.game.set_marketing((self.game.company.marketing + 1) % 4))

    def action_carry(self) -> None:
        """Start or stop selling a product."""
        if self.ready():
            p = self.app.product
            on = not self.game.company.carry[p]
            self.app.crunch("Planning", lambda: self.game.set_carry(p, on), self.told)


class LogScreen(GameScreen):
    """Everything that happened."""

    NAME = "log"
    GUIDE = "LOG: everything that happened and why, newest first. Press t to filter."
    WORDS = ()
    HINTS: ClassVar[tuple[Hint, ...]] = (("↑↓", "scroll", ""), ("t", "filter", "filter"))
    BINDINGS: ClassVar = bindings(HINTS)
    FILTERS = ("everything", "problems", "late trucks", "empty shelves", "decisions", "rivals")

    def __init__(self) -> None:
        super().__init__()
        self.pick = 0

    def opened(self) -> None:
        """Let the arrow keys scroll."""
        super().opened()
        self.query_one("#body").focus()

    def action_filter(self) -> None:
        """Next filter."""
        self.pick = (self.pick + 1) % len(self.FILTERS)
        self.show_game()

    def show_game(self) -> None:
        """List events."""
        kind = self.FILTERS[self.pick]
        out = say(f"Showing: {kind} (t changes it)\n", self.ink.soft)
        count = 0
        for e in reversed(self.game.company.log):
            keep = {
                "everything": True, "problems": e.level in ("bad", "warn"),
                "late trucks": e.kind == "late", "empty shelves": e.kind == "stockout",
                "decisions": e.kind == "decision", "rivals": e.kind == "rival",
            }[kind]  # fmt: skip
            if keep:
                out.append_text(event_line(e, self.ink, long=True))
                out.append("\n")
                count += 1
            if count >= 300:
                break
        if not count:
            out.append("Nothing here yet.")
        self.query_one("#text", Static).update(out)


class ReportScreen(GameScreen):
    """The consultant."""

    NAME = "report"
    GUIDE = "REPORT: a consultant finds your biggest wastes. Press o for a fresh look."
    WORDS = ("Solver", "Optimality gap")
    HINTS: ClassVar[tuple[Hint, ...]] = (("o", "check again", "study"),)
    BINDINGS: ClassVar = bindings(HINTS)

    def opened(self) -> None:
        """Start the study at once."""
        super().opened()
        if "report" not in self.app.cache:
            self.call_after_refresh(self.action_study)

    def action_study(self) -> None:
        """Run every solver on the present network."""
        if self.app.busy or self.game.mid_day:
            if self.game.mid_day:
                self.query_one("#text", Static).update("Finish the day first: press d, then o.")
            return
        self.query_one("#text", Static).update(
            "The consultant is walking through your warehouses. This takes a few seconds..."
        )
        self.app.crunch("Studying your network", lambda: consultant_report(self.game), self._done)

    def _done(self, found: list[Finding]) -> None:
        self.app.cache["report"] = found
        self.app.refresh_view()

    def show_game(self) -> None:
        """Show the findings."""
        found: list[Finding] | None = self.app.cache.get("report")
        if found is None:
            return
        ink, out = self.ink, Text()
        if not found:
            out.append("Nothing worth fixing. Your network is close to the best it can be!\n",
                       f"bold {ink.good}")  # fmt: skip
        else:
            total = sum(f.yearly for f in found)
            out.append(f"Possible savings: about {money(total)} a year\n", f"bold {ink.base}")
            out.append("Some fixes overlap, so expect a bit less.\n\n", ink.soft)
            out.append_text(bar_chart([(f.area, f.yearly) for f in found], 72, ink))
            out.append("\n\n")
            for k, f in enumerate(found, start=1):
                out.append(f"{k}. {f.area}: {money(f.yearly)} a year\n", "bold")
                out.append(f"   Problem: {f.problem}\n   Fix: {f.fix} ")
                out.append(f"(press {f.screen})\n\n", f"bold {ink.info}")
        out.append_text(words_box(self.WORDS, ink))
        self.query_one("#text", Static).update(out)


class ReplayScreen(GameScreen):
    """Look back over the last year."""

    NAME = "replay"
    GUIDE = "REPLAY: a film of your last year. Space plays it, left and right move a day."
    WORDS = ("Fill rate",)
    HINTS: ClassVar[tuple[Hint, ...]] = (
        ("space", "play film", "film"), ("←→", "one day", ""), ("↑↓", "one month", ""),
        ("home", "start", "seek(-9999)"), ("end", "today", "seek(9999)"),
    )  # fmt: skip
    BINDINGS: ClassVar = [
        *bindings(HINTS), ("left", "seek(-1)"), ("right", "seek(1)"), ("up", "seek(28)"),
        ("down", "seek(-28)"),
    ]  # fmt: skip

    def __init__(self) -> None:
        super().__init__()
        self.at = 9999  # the newest picture; show_game keeps it in range
        self.rolling = False

    def body(self) -> ComposeResult:
        """Map, time bar and chart."""
        with Vertical(id="body"):
            yield RegionMap(self.game, MapLayers(), id="map")
            yield Static(id="line")
            yield Paint(id="chart")

    DEFAULT_CSS = "ReplayScreen Paint { height: 5; }"

    def opened(self) -> None:
        """Start the projector."""
        super().opened()
        self.set_interval(0.08, self._roll)

    def _roll(self) -> None:
        if self.rolling and not self.app.busy:
            if self.at >= len(self.game.sim.frames) - 1:
                self.rolling = False
            self.action_seek(1)

    def action_film(self) -> None:
        """Play or pause."""
        self.rolling = not self.rolling
        if self.rolling and self.at >= len(self.game.sim.frames) - 1:
            self.at = 0
        self.show_game()

    def action_seek(self, days: int) -> None:
        """Jump through time."""
        self.at = min(max(0, len(self.game.sim.frames) - 1), max(0, self.at + days))
        self.show_game()

    def show_game(self) -> None:
        """Draw one day."""
        frames, view = self.game.sim.frames, self.query_one(RegionMap)
        if not frames:
            self.query_one("#line", Static).update("No film yet. Press w to play a week first.")
            return
        self.at = min(self.at, len(frames) - 1)
        f = frames[self.at]
        view.over = MapLayers(
            trucks=[(float(x), float(y)) for x, y in f["trucks"]],
            health=[h / 100 for h in f["health"]], bases=f["bases"],
        )  # fmt: skip
        view.refresh()
        fill = 100 * f["sold"] / f["demand"] if f["demand"] else 100.0
        mark = "▶" if self.rolling else "Ⅱ"
        self.query_one("#line", Static).update(
            f"{mark} {day_label(f['day'])}   cash {money(f['cash'])}   shelves {fill:.0f}%   "
            f"{len(f['trucks'])} trucks out   picture {self.at + 1} of {len(frames)}"
        )
        cash = [float(x["cash"]) for x in frames]
        at = self.at / max(1, len(frames) - 1)

        def draw(w: int, h: int, i: Ink) -> Text:
            return line_chart([(cash, i.series[0])], w, h, i, [(at, "cash", i.base)])

        self.query_one("#chart", Paint).show(draw)
