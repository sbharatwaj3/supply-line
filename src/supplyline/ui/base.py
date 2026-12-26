"""Shared parts of every game screen: header, tutorial, event log and key hints."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.markup import escape
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import DataTable, Static

from supplyline.game.game import MODE_TEXT, MODES, Game, Result
from supplyline.sim.state import LogEvent, Warehouse
from supplyline.solvers.result import SolveInfo, distance_from_best
from supplyline.types import WEEKDAYS
from supplyline.ui.draw import Ink, money, say
from supplyline.ui.text import GLOSSARY, STEPS

if TYPE_CHECKING:
    from supplyline.ui.app import SupplyLineApp

Hint = tuple[str, str, str]  # key, words, action
KeyList = list[Binding | tuple[str, str] | tuple[str, str, str]]

# Name, key and short label of every main screen, in menu order.
NAV: tuple[tuple[str, str, str], ...] = (
    ("map", "1", "Map"), ("numbers", "2", "Numbers"), ("sites", "3", "Sites"),
    ("stock", "4", "Stock"), ("forecast", "5", "Forecast"), ("routes", "6", "Routes"),
    ("staff", "7", "Staff"), ("docks", "8", "Docks"), ("money", "9", "Money"),
    ("rivals", "0", "Rivals"), ("contracts", "c", "Deals"), ("prices", "p", "Prices"),
    ("log", "l", "Log"), ("report", "r", "Report"), ("replay", "v", "Replay"),
)  # fmt: skip

GLOBAL_HINTS: tuple[Hint, ...] = (
    ("space", "play", "app.play"), ("d", "day", "app.skip(1)"), ("w", "week", "app.skip(7)"),
    ("e", "quarter", "app.skip_quarter"), ("s", "save", "app.save_menu"),
    ("?", "help", "app.help"), ("q", "menu", "app.leave"),
)  # fmt: skip

KEY_NAMES = {
    "?": "question_mark", "+": "plus,equals_sign", "-": "minus", "[": "left_square_bracket",
    "]": "right_square_bracket", ",": "comma", ".": "full_stop", "<": "less_than_sign",
    ">": "greater_than_sign", "↑↓": "", "←→": "", "arrows": "",
}  # fmt: skip
MARKS = {"good": "✓", "info": "•", "warn": "!", "bad": "✗"}


def bindings(hints: Iterable[Hint]) -> KeyList:
    """Make key bindings from hints, so that the hint bar can never disagree with the keys."""
    out: KeyList = []
    for key, words, action in hints:
        name = KEY_NAMES.get(key, key)
        if name and action:
            out.append(Binding(name, action, words, show=False))
    return out


def hint_markup(hints: Iterable[Hint], width: int = 200) -> str:
    """Clickable key hints, broken into lines between hints and never inside one."""
    lines, used = [""], 0
    for key, words, action in hints:
        cap = key.replace("[", "\\[")
        face = f"[reverse]{cap}[/] {escape(words)}"
        if action:
            target = action if "." in action.split("(")[0] else f"screen.{action}"
            face = f'[@click="{target}"]{face}[/]'
        size = len(key) + len(words) + 3
        if used and used + size - 2 > width:
            lines.append("")
            used = 0
        lines[-1] += face + "  "
        used += size
    return "\n".join(x.rstrip() for x in lines)


class Paint(Widget):
    """A box that redraws itself to fit its size. Used for every chart."""

    DEFAULT_CSS = "Paint { width: 1fr; height: 8; }"

    def __init__(
        self, draw: Callable[[int, int, Ink], Text] | None = None, id: str | None = None
    ) -> None:
        super().__init__(id=id)
        self.draw = draw

    def show(self, draw: Callable[[int, int, Ink], Text]) -> None:
        """Change the picture."""
        self.draw = draw
        self.refresh()

    def render(self) -> Text:
        """Draw at the present size."""
        if self.draw is None or self.size.width < 4:
            return Text("")
        return self.draw(self.size.width, self.size.height, Ink(self.app.current_theme.dark))


class Table(DataTable[Any]):
    """A table with a row cursor that remembers its place when it is refilled."""

    def __init__(self, id: str | None = None) -> None:
        super().__init__(id=id, cursor_type="row", zebra_stripes=True)

    def fill(self, columns: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
        """Replace everything in the table."""
        row, column = self.cursor_coordinate
        with self.prevent(DataTable.RowHighlighted, DataTable.CellHighlighted):
            self.clear(columns=True)
            self.add_columns(*columns)
            for r in rows:
                self.add_row(*[c if isinstance(c, Text) else Text(str(c)) for c in r])
            if rows:
                self.move_cursor(row=min(row, len(rows) - 1), column=column, animate=False)


def report_card(info: SolveInfo, ink: Ink, yours: float | None = None) -> Text:
    """The box every solver answer comes with: objective, gap, runtime and why."""
    out = Text()
    out.append(f"{info.tool}: the answer\n", f"bold {ink.info}")
    unit = info.unit.replace("$", "").strip()

    def amount(v: float) -> str:
        return f"${v:,.2f} {unit}" if abs(v) < 1000 else f"${v:,.0f} {unit}"

    word = "Profit" if info.maximize else "Cost"
    out.append(f"{word} (objective)  ", ink.soft)
    out.append(amount(info.objective) + "\n", "bold")
    if yours is not None:
        off = distance_from_best(yours, info.objective, info.maximize)
        out.append("Your choice         "[: len(word) + 14], ink.soft)
        out.append(amount(yours), "bold")
        color = ink.good if off < 0.02 else ink.warn if off < 0.15 else ink.bad
        side = "same as the solver" if off < 0.0005 else f"{100 * off:.1f}% worse than the solver"
        out.append(f"  {side}\n", f"bold {color}")
    out.append("Optimality gap      "[: len(word) + 14], ink.soft)
    out.append(info.gap_text() + "\n")
    out.append("Runtime             "[: len(word) + 14], ink.soft)
    out.append(f"{info.seconds:.2f} s with {info.engine}\n")
    out.append("Why this answer?\n", f"bold {ink.info}")
    for line in info.why:
        out.append(f" • {line}\n")
    return out


def words_box(terms: Sequence[str], ink: Ink) -> Text:
    """Short explanations of the terms used on a screen."""
    out = Text()
    if terms:
        out.append("Plain words\n", f"bold {ink.info}")
    for term in terms:
        out.append(term, "bold")
        out.append(f": {GLOSSARY[term]}.\n", ink.soft)
    return out


def event_line(e: LogEvent, ink: Ink, long: bool = False) -> Text:
    """One line of the event log."""
    when = f"{WEEKDAYS[e.day % 7]} {e.hour:02d}:00"
    out = say(f"day {e.day + 1:>3} " if long else "", ink.soft)
    out.append(f"{when} ", ink.soft)
    out.append(f"{MARKS[e.level]} ", f"bold {ink.level(e.level)}")
    out.append(e.text)
    return out


class GameScreen(Screen[None]):
    """Base of every main screen."""

    NAME: ClassVar[str] = "map"
    GUIDE: ClassVar[str] = ""  # what you see, and what to do next
    WORDS: ClassVar[tuple[str, ...]] = ()
    HINTS: ClassVar[tuple[Hint, ...]] = ()
    items: list[int]  # product behind each table row

    DEFAULT_CSS = """
    GameScreen { layout: vertical; }
    GameScreen #status { height: 1; background: $primary; color: $text; text-style: bold; }
    GameScreen #nav { height: 1; background: $panel; }
    GameScreen #guide { height: 1; color: $accent; text-style: bold; }
    GameScreen #tutor { height: auto; background: $boost; border-left: thick $success;
                        padding: 0 1; }
    GameScreen #body { height: 1fr; min-height: 5; }
    GameScreen #events { height: 3; background: $surface; }
    GameScreen #keys { height: auto; background: $panel; }
    GameScreen Static { link-style: none; link-style-hover: reverse;
                        link-background-hover: $accent; link-color: $text; }
    GameScreen VerticalScroll, GameScreen Table { scrollbar-size: 1 1; }
    GameScreen .side { width: 46; padding: 0 1; }
    GameScreen .main { width: 1fr; }
    GameScreen .title { text-style: bold; color: $accent; height: auto; }
    GameScreen Table { height: 1fr; }
    GameScreen.-narrow .side { width: 35; }
    GameScreen.-short #events { height: 1; }
    GameScreen #events, GameScreen #top, GameScreen #legend { text-wrap: nowrap; text-overflow: ellipsis; }
    """

    if TYPE_CHECKING:
        app: SupplyLineApp

    @property
    def game(self) -> Game:
        """The game being played."""
        game = self.app.game
        assert game is not None
        return game

    @property
    def ink(self) -> Ink:
        """Colours for the present theme."""
        return Ink(self.app.current_theme.dark)

    @property
    def base(self) -> Warehouse | None:
        """The warehouse this screen is about. All screens share the choice."""
        own = self.game.company.warehouses
        return self.game.company.warehouse(self.app.wid) or (own[0] if own else None)

    def compose(self) -> ComposeResult:
        """Header, body, log and hints. Subclasses fill in ``body``."""
        yield Static(id="status")
        yield Static(id="nav")
        yield Static(id="guide", markup=False)
        yield Static(id="tutor")
        yield from self.body()
        yield Static(id="events")
        yield Static(id="keys")

    def body(self) -> ComposeResult:
        """The middle of the screen."""
        yield VerticalScroll(Static(id="text"), id="body")

    def on_mount(self) -> None:
        """Fill everything in once the widgets exist."""
        self.prepare()
        self.query_one("#guide", Static).update(self.GUIDE)
        self.show_bars()
        self.show_all()
        self.opened()
        self.app.tutor(f"screen:{self.NAME}")

    def show_bars(self) -> None:
        """The row of screens at the top and the key hints at the bottom."""
        wide = self.app.size.width
        gap = " " if wide >= 130 else ""
        hidden = NAV[10:]
        fits = wide >= 114
        shown = (
            NAV if fits else hidden + NAV[:4] if self.NAME in [n[0] for n in hidden] else NAV[:10]
        )
        nav = "".join(
            f"[@click=\"app.go('{name}')\"]"
            + (f"[reverse]{key}{gap}{label}[/]" if name == self.NAME
               else f"[b $accent]{key}[/]{gap}{label}")
            + "[/] "
            for name, key, label in shown
        )  # fmt: skip
        self.query_one("#nav", Static).update(nav)
        own = {key for key, _, _ in self.HINTS}
        common = [h for h in GLOBAL_HINTS if h[0] not in own]
        if not fits:
            common.append((" ".join(key for _, key, _ in hidden), "more", "app.help"))
        lines = [hint_markup(self.HINTS, wide), hint_markup(common, wide)]
        self.query_one("#keys", Static).update("\n".join(x for x in lines if x))

    def on_resize(self) -> None:
        """Fit the bars to the new width."""
        self.show_bars()
        self.show_tutor()

    def prepare(self) -> None:
        """Runs before the first drawing."""

    def opened(self) -> None:
        """Runs after the first drawing. Textual calls ``on_mount`` of every parent class by itself,
        so subclasses use this instead."""

    def show_all(self) -> None:
        """Redraw everything after the game changed."""
        self.show_frame()
        self.show_game()

    def show_game(self) -> None:
        """Redraw the middle. Subclasses override this."""

    def show_frame(self) -> None:
        """Redraw the parts that every screen has."""
        self.show_status()
        self.show_tutor()
        ink, events = self.ink, self.game.company.log[-3:]
        lines = [event_line(e, ink) for e in reversed(events)]
        text = Text("\n", no_wrap=True, overflow="ellipsis").join(lines)
        text.no_wrap, text.overflow = True, "ellipsis"
        self.query_one("#events", Static).update(text)

    def show_status(self) -> None:
        """The top line: date, money and service, or what the computer is busy with."""
        app, game = self.app, self.game
        if app.busy:
            text = f" ⏳ {app.busy}   (esc stops it)"
        else:
            k = game.kpis(28)
            hour = int(game.sim.now) % 24 if game.mid_day else 0
            stars = "".join("★" if g.met(game.metric(g.metric)) else "☆" for g in game.goals())
            left = f" {game.last_day - game.day}d left" if game.last_day else ""
            mark = "▶" if app.playing else "Ⅱ"
            text = (
                f" {mark} {game.label} {hour:02d}:00{left}  {money(game.company.ledger.cash / 100)}"
                f"  shelves {100 * k['fill']:.0f}%  on time {100 * k['otif']:.0f}%  {stars}"
            )
        self.query_one("#status", Static).update(escape(text))

    def show_tutor(self) -> None:
        """The first-run guide."""
        panel, k = self.query_one("#tutor", Static), self.game.tutorial_step
        panel.display = self.app.teaching and k < len(STEPS)
        if not panel.display:
            return
        step = STEPS[k]
        done = "  [b $success]✓ Done![/]" if self.app.step_done else ""
        buttons = (
            "[@click=app.next_lesson][reverse]F2[/] next[/]  "
            "[@click=app.hide_lessons][reverse]F3[/] hide lessons[/]"
        )
        panel.update(
            f"[b]Lesson {k + 1} of {len(STEPS)}: {escape(step.title)}[/]{done}   {buttons}\n"
            f"{escape(step.text)}"
        )

    def told(self, result: Result, event: str = "") -> None:
        """Show the outcome of a decision and refresh."""
        self.app.notify(result.text, severity="information" if result.ok else "warning")
        if result.ok and event:
            self.app.tutor(event)
        self.show_all()

    def ready(self) -> bool:
        """True when a decision can be made now. Says why when it cannot."""
        if self.app.busy:
            self.app.notify("One moment, I am still busy.", severity="warning")
            return False
        if self.game.over:
            self.app.notify("This game is over. Press q for the menu.", severity="warning")
            return False
        if self.game.mid_day:
            self.app.notify("Finish the day first: press d.", severity="warning")
            return False
        return True

    def list_products(self, everything: bool = False) -> list[int]:
        """Product numbers in table order: what you sell first."""
        carry = self.game.company.carry
        self.items = [p for p, on in enumerate(carry) if on]
        if everything:
            self.items += [p for p, on in enumerate(carry) if not on]
        if self.app.product not in self.items:
            self.app.product = self.items[0]
        return self.items

    def pick_product(self) -> None:
        """The table cursor chooses the product for every screen."""
        row = self.query_one(Table).cursor_row
        if 0 <= row < len(self.items):
            self.app.product = self.items[row]

    def point_at_product(self) -> None:
        """Put the table cursor on the chosen product."""
        self.query_one(Table).move_cursor(row=self.items.index(self.app.product), animate=False)

    def action_next_base(self) -> None:
        """Switch to the next warehouse."""
        own = [w.id for w in self.game.company.warehouses]
        if own and self.base:
            self.app.wid = own[(own.index(self.base.id) + 1) % len(own)]
            self.show_game()

    def change_auto(self, area: str) -> None:
        """Step through: by hand, simple rule, solver."""
        if not self.ready():
            return
        mode = MODES[(MODES.index(self.game.auto[area]) + 1) % len(MODES)]
        self.app.crunch("Handing over the work", lambda: self.game.set_auto(area, mode), self.told)

    def boss_line(self, area: str) -> str:
        """Who runs this area now."""
        return f"(m) {MODE_TEXT[self.game.auto[area]]}"

    def base_line(self) -> str:
        """Name of the chosen warehouse."""
        w = self.base
        if w is None:
            return "You have no warehouse yet. Press 3 to choose a place."
        many = len(self.game.company.warehouses)
        more = f"  (n: next of {many})" if many > 1 else ""
        return f"{self.game.world.cities[w.city].name}, {w.spec.label.lower()} warehouse{more}"
