"""Menus and pop-ups: everything outside the main game screens."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Button, Input, Label, OptionList, Static
from textual.widgets.option_list import Option

from supplyline import paths
from supplyline.game.game import Game
from supplyline.game.realdata import DataError, DataReport, analyse, load_csv, write_sample
from supplyline.game.rivals import STYLES
from supplyline.game.scenarios import SCENARIOS, GameConfig, daily_config
from supplyline.saves.store import AUTOSAVE, SLOTS, board_for
from supplyline.solvers.forecasting import METHOD_HELP, METHOD_NAMES
from supplyline.ui.draw import Ink, say
from supplyline.ui.text import GLOSSARY

if TYPE_CHECKING:
    from supplyline.ui.app import SupplyLineApp

LOGO = r"""
   ___                 _        _    _
  / __|_  _ _ __ _ __ | |_  _  | |  (_)_ _  ___
  \__ \ || | '_ \ '_ \| | || | | |__| | ' \/ -_)
  |___/\_,_| .__/ .__/|_|\_, | |____|_|_||_\___|
           |_|  |_|      |__/
  ■━━━▪━━━●━━━▪━━●    ■━━▪━━━●━━━━▪━━━●━━━▪━■
"""


class Page(Screen[None]):
    """A page with a guide line, a middle and a hint bar. Escape goes back."""

    GUIDE: ClassVar[str] = ""
    KEYS: ClassVar[str] = (
        "[b $accent]↑↓[/] pick  [b $accent]enter[/] choose  [@click=screen.back][b $accent]esc[/] back[/]"
    )
    BINDINGS: ClassVar = [Binding("escape", "back", "back", show=False)]
    DEFAULT_CSS = """
    Page #guide { height: 1; background: $primary; color: $text; text-style: bold; padding: 0 1; }
    Page #keys { height: 1; background: $panel; padding: 0 1; link-style: none; }
    Page #body { height: 1fr; padding: 0 1; }
    Page OptionList, Page OptionList:focus { height: 1fr; border: none; background: $background; }
    Page OptionList, Page VerticalScroll { scrollbar-size: 1 1; }
    Page #logo { height: auto; color: $accent; }
    Page Input { width: 60; }
    Page Label { margin-top: 1; }
    Page Button { margin: 1 1 0 0; }
    """

    if TYPE_CHECKING:
        app: SupplyLineApp

    def compose(self) -> ComposeResult:
        """Frame around the middle."""
        yield Static(self.GUIDE, id="guide", markup=False)
        yield from self.middle()
        yield Static(self.KEYS, id="keys")

    def middle(self) -> ComposeResult:
        """The page's content."""
        yield VerticalScroll(id="body")

    def action_back(self) -> None:
        """Leave the page."""
        self.app.pop_screen()

    def begin(self, make: Callable[[], Game]) -> None:
        """Create a game in the background, then play it."""
        self.app.notify("Building your region...")

        def ready(game: Game) -> None:
            while len(self.app.screen_stack) > 2:
                self.app.pop_screen()
            self.app.start_game(game)

        self.app.crunch("Building your region", make, ready)


class MainMenu(Page):
    """The first thing you see."""

    GUIDE = "MAIN MENU: pick what to play. New here? Choose Campaign, then scenario 1."
    KEYS = (
        "[b $accent]↑↓[/] pick  [b $accent]enter[/] choose  "
        "[@click=app.help][b $accent]?[/] help[/]  [@click=app.next_theme][b $accent]F4[/] colours[/]  "
        "[@click=app.quit][b $accent]q[/] quit[/]"
    )
    BINDINGS: ClassVar = [
        Binding("q", "app.quit", "quit", show=False),
        Binding("escape", "nothing", "", show=False),
    ]

    def middle(self) -> ComposeResult:
        """Logo and choices."""
        with Vertical(id="body"):
            if self.app.size.height >= 26:
                yield Static(LOGO, id="logo", markup=False)
            yield OptionList(*self._options())

    def _options(self) -> list[Option]:
        saved = {s.slot: s for s in self.app.store.saved_games()}
        stars = sum(self.app.store.best_stars().values())
        out = []
        if AUTOSAVE in saved:
            s = saved[AUTOSAVE]
            out.append(Option(f"Continue          {s.title}, {s.label}", id="continue"))
        out += [
            Option(f"Campaign          12 missions, each teaches one tool ({stars} of 36 stars)",
                   id="campaign"),
            Option("Sandbox           make your own region and play as long as you like",
                   id="sandbox"),
            Option("Daily challenge   everyone gets the same region today", id="daily"),
            Option("Load a game       open one of your saves", id="load"),
            Option("Leaderboard       your best scores", id="scores"),
            Option("Real data         run the tools on your own CSV file", id="data"),
            Option("Settings          name, colours, speed, lessons", id="settings"),
            Option("Help              keys, tools and plain-word meanings", id="help"),
            Option("Quit", id="quit"),
        ]  # fmt: skip
        return out

    def on_mount(self) -> None:
        """Ready for the arrow keys."""
        self.query_one(OptionList).focus()

    def on_screen_resume(self) -> None:
        """Refresh the save line when coming back from another page."""
        menu = self.query_one(OptionList)
        at = menu.highlighted
        menu.clear_options()
        menu.add_options(self._options())
        menu.highlighted = at or 0

    def action_nothing(self) -> None:
        """Escape has nowhere to go from here."""

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Open what was chosen."""
        pick = event.option.id
        pages: dict[str, Callable[[], Screen[Any]]] = {
            "campaign": CampaignMenu, "sandbox": SandboxMenu, "load": LoadMenu,
            "scores": ScoresPage, "data": DataPage, "settings": SettingsPage, "help": HelpScreen,
        }  # fmt: skip
        if pick == "continue":
            load(self, AUTOSAVE)
        elif pick == "daily":
            today = date.today()
            config = daily_config(today.year, today.month, today.day)
            config.company = self.app.store.get("company", config.company)
            self.begin(lambda: Game(config))
        elif pick == "quit":
            self.app.run_worker(self.app.action_quit())
        elif pick in pages:
            self.app.push_screen(pages[pick]())


def load(page: Page, slot: str) -> None:
    """Open a saved game."""

    def ready(game: Game) -> None:
        while len(page.app.screen_stack) > 2:
            page.app.pop_screen()
        page.app.start_game(game, fresh=False)

    page.app.crunch("Opening your save", lambda: page.app.store.load(slot), ready)


class CampaignMenu(Page):
    """The 12 scenarios."""

    GUIDE = "CAMPAIGN: pick a mission. Reach its three goals to earn three stars."

    def middle(self) -> ComposeResult:
        """List and details."""
        best = self.app.store.best_stars()
        with Horizontal(id="body"):
            yield OptionList(*(
                Option(f"{s.number:>2}. {s.name:<22} {'★' * best.get(s.number, 0):☆<3}")
                for s in SCENARIOS
            ))  # fmt: skip
            yield VerticalScroll(Static(id="facts"), can_focus=False)

    def on_mount(self) -> None:
        """Highlight the first mission without three stars."""
        best, menu = self.app.store.best_stars(), self.query_one(OptionList)
        todo = [s.number for s in SCENARIOS if best.get(s.number, 0) == 0]
        menu.highlighted = todo[0] - 1 if todo else 0
        menu.focus()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        """Describe the mission."""
        s, ink = SCENARIOS[event.option_index], Ink(self.app.current_theme.dark)
        c = s.make_config()
        out = say(f"Mission {s.number}: {s.name}\n\n", f"bold {ink.base}")
        out.append(f"{s.story}\n\n")
        out.append("You learn: ", "bold")
        out.append(f"{s.lesson}\n\n")
        out.append("Goals, one star each\n", f"bold {ink.info}")
        for g in s.goals:
            out.append(f" ☆ {g.text()}\n")
        rivals = ", ".join(STYLES[r].company for r in c.rivals) or "none"
        out.append(f"\n{c.cities} cities, {c.quarters} quarters, ${c.cash:,.0f} to start\n"
                   f"Rivals: {rivals}\n", ink.soft)  # fmt: skip
        self.query_one("#facts", Static).update(out)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Start the mission."""
        config = SCENARIOS[event.option_index].make_config()
        config.company = self.app.store.get("company", config.company)
        self.begin(lambda: Game(config))


class SandboxMenu(Page):
    """Free play."""

    GUIDE = "SANDBOX: choose your region. The same seed number always makes the same map."
    KEYS = "[b $accent]tab[/] next box  [b $accent]enter[/] start  [@click=screen.back][b $accent]esc[/] back[/]"

    def middle(self) -> ComposeResult:
        """A short form."""
        with VerticalScroll(id="body"):
            yield Label("Seed (any whole number)")
            yield Input("7", type="integer", id="seed", max_length=9)
            yield Label("Cities (30 to 80)")
            yield Input("40", type="integer", id="cities", max_length=2)
            yield Label("Rivals (2 to 4, or 0 for a calm game)")
            yield Input("2", type="integer", id="rivals", max_length=1)
            yield Label("Starting money in millions (1 to 20)")
            yield Input("4", type="number", id="cash", max_length=4)
            yield Label("Surprises such as storms and strikes (0 none, 1 normal, 2 wild)")
            yield Input("1", type="number", id="shocks", max_length=3)
            yield Button("Start", variant="success", id="start")

    def on_button_pressed(self) -> None:
        """Start."""
        self._start()

    def on_input_submitted(self) -> None:
        """Enter in any box starts too."""
        self._start()

    def _start(self) -> None:
        limits = {"seed": (0, 999_999_999), "cities": (30, 80), "rivals": (0, 4),
                  "cash": (1, 20), "shocks": (0, 2)}  # fmt: skip
        values: dict[str, float] = {}
        for name, (low, high) in limits.items():
            try:
                values[name] = float(self.query_one(f"#{name}", Input).value)
            except ValueError:
                values[name] = low - 1
            if not low <= values[name] <= high:
                self.app.notify(f"{name.capitalize()} must be from {low} to {high}.",
                                severity="warning")  # fmt: skip
                self.query_one(f"#{name}", Input).focus()
                return
        if values["rivals"] == 1:
            self.app.notify("Pick 0 rivals, or 2 to 4.", severity="warning")
            return
        styles = ["cheap", "fast", "optimizer", "copycat"][: int(values["rivals"])]
        config = GameConfig(
            seed=int(values["seed"]), cities=int(values["cities"]), rivals=styles,
            cash=values["cash"] * 1e6, shock_rate=values["shocks"],
            company=self.app.store.get("company", "Your company"),
        )  # fmt: skip
        self.begin(lambda: Game(config))


class LoadMenu(Page):
    """Saved games."""

    GUIDE = "LOAD A GAME: pick a save and press Enter. Press x to delete one."
    KEYS = Page.KEYS + "  [@click=screen.delete][b $accent]x[/] delete[/]"
    BINDINGS: ClassVar = [Binding("x", "delete", "delete", show=False)]

    def middle(self) -> ComposeResult:
        """The list."""
        with Vertical(id="body"):
            yield OptionList()

    def on_mount(self) -> None:
        """Fill it."""
        self._fill()
        self.query_one(OptionList).focus()

    def _fill(self) -> None:
        menu = self.query_one(OptionList)
        menu.clear_options()
        rows = self.app.store.saved_games()
        for s in rows:
            slot = "Autosave" if s.slot == AUTOSAVE else f"Slot {s.slot}"
            menu.add_option(Option(f"{slot:<9} {s.title:<34} {s.label:<22} ${s.cash:,}  "
                                   f"{s.saved_at}", id=s.slot))  # fmt: skip
        if not rows:
            menu.add_option(Option("No saves yet. Press Esc to go back.", disabled=True))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Open it."""
        if event.option.id:
            load(self, event.option.id)

    def action_delete(self) -> None:
        """Ask, then delete a save."""
        menu = self.query_one(OptionList)
        if menu.highlighted is None:
            return
        slot = menu.get_option_at_index(menu.highlighted).id
        if slot is None:
            return

        def go(yes: bool | None) -> None:
            if yes:
                self.app.store.delete(slot)
                self._fill()

        self.app.push_screen(Confirm("Delete this save?", "You cannot get it back."), go)


class ScoresPage(Page):
    """Leaderboard."""

    GUIDE = "LEADERBOARD: your ten best games of each kind. Finish a game to get a score."
    KEYS = "[b $accent]↑↓[/] scroll  [@click=screen.back][b $accent]esc[/] back[/]"

    def middle(self) -> ComposeResult:
        """One table per board."""
        rows = self.app.store.scores(limit=1000)
        ink, out = Ink(self.app.current_theme.dark), Text()
        boards: dict[str, list[Any]] = {}
        for r in rows:
            boards.setdefault(r.board, []).append(r)

        def order(name: str) -> tuple[int, int]:
            kind, _, number = name.partition("-")
            return ({"campaign": 0, "daily": 1}.get(kind, 2), int(number or 0))

        for board in sorted(boards, key=order):
            kind, _, number = board.partition("-")
            title = {"campaign": "Mission", "daily": "Daily challenge", "sandbox": "Sandbox seed"}
            name = f"{title.get(kind, kind)} {number}"
            if kind == "campaign":
                name += f": {SCENARIOS[int(number) - 1].name}"
            out.append(f"\n{name}\n", f"bold {ink.info}")
            for k, r in enumerate(boards[board][:10], start=1):
                stars = f"{'★' * r.stars:☆<3}"
                out.append(f"{k:>3}. {r.name:<18}{r.score:>8,}  {stars}  {r.played_at}\n")
        if not rows:
            out.append("\nNo scores yet. Finish a mission or a daily challenge first.")
        out.append("\n\nScore = growth in net worth, plus points for full shelves, on-time trucks "
                   "and stars.", ink.soft)  # fmt: skip
        yield VerticalScroll(Static(out), id="body")

    def on_mount(self) -> None:
        """Let the arrows scroll."""
        self.query_one("#body").focus()


class SettingsPage(Page):
    """Preferences."""

    GUIDE = "SETTINGS: pick a line and press Enter to change it."

    def middle(self) -> ComposeResult:
        """List and name boxes."""
        with Vertical(id="body"):
            yield OptionList()
            yield Label("Your name on the leaderboard (Enter saves it)")
            yield Input(self.app.store.get("name", "Player"), id="name", max_length=18)
            yield Label("Company name (Enter saves it)")
            yield Input(self.app.store.get("company", "Your company"), id="company", max_length=24)

    def on_mount(self) -> None:
        """Fill the list."""
        self._fill()
        self.query_one(OptionList).focus()

    def _fill(self) -> None:
        store, menu = self.app.store, self.query_one(OptionList)
        at = menu.highlighted or 0
        menu.clear_options()
        lessons = "on" if store.get("lessons", "on") == "on" else "off"
        menu.add_options([
            Option(f"Colours: {self.app.theme}", id="theme"),
            Option(f"Speed of hour-by-hour play: {store.get('speed', 'normal')}", id="speed"),
            Option(f"Lessons for new players: {lessons}", id="lessons"),
            Option(f"Your files are in {paths.home()}", disabled=True),
        ])  # fmt: skip
        menu.highlighted = at

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Change one setting."""
        from supplyline.ui.app import SPEEDS

        store = self.app.store
        if event.option.id == "theme":
            self.app.action_next_theme()
        elif event.option.id == "speed":
            names = list(SPEEDS)
            now = names.index(store.get("speed", "normal"))
            self.app.set_speed(names[(now + 1) % len(names)])
        elif event.option.id == "lessons":
            store.set("lessons", "off" if store.get("lessons", "on") == "on" else "on")
        self._fill()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Save a name."""
        if event.input.id and event.value.strip():
            self.app.store.set(event.input.id, event.value.strip())
            self.app.notify("Saved.")


HELP_KEYS = """[b $accent]Time[/]
  space  play or pause, hour by hour      d  finish the day
  w      play a week                      e  play to the end of the quarter
  esc    stop a long skip

[b $accent]Screens[/]
  1 Map       2 Numbers   3 Sites     4 Stock     5 Forecast
  6 Routes    7 Staff     8 Docks     9 Money     0 Rivals
  c Contracts p Prices    l Log       r Report    v Replay

[b $accent]Always[/]
  s  save in a slot      q  save and go to the menu     ctrl+q  quit
  ?  this page           F4 change colours              ctrl+p  search every command
  F2 next lesson         F3 hide the lessons

  The bar at the bottom always shows what works right now. You can click it too.
"""
HELP_PLAY = """[b $accent]How a game goes[/]
  1. Build a warehouse where many people live close by (3, then o).
  2. Goods come from suppliers, wait in the warehouse, and trucks bring them to towns.
  3. Shoppers buy what is on the shelf. An empty shelf is a lost sale.
  4. Look at Numbers (2) once a week. Fix the line with the ! first.
  5. Press r when you are stuck. The consultant shows your most expensive problem.

[b $accent]Who does the work?[/]
  Stock, routes and staff can be run three ways. Press m on those screens to change it.
    By hand      nothing changes unless you change it
    Simple rule  a rule of thumb keeps things going
    Solver       real optimisation re-tunes it for you every week or two
  Whatever you pick, the screen shows how far you are from the best answer.
"""


class HelpScreen(Page):
    """Keys, how to play and the glossary."""

    GUIDE = "HELP: scroll with the arrow keys. Press Esc to go back to your game."
    KEYS = "[b $accent]↑↓[/] scroll  [@click=screen.back][b $accent]esc[/] back[/]"

    def middle(self) -> ComposeResult:
        """One long page."""
        words = say("Plain words\n", "bold")
        for term, meaning in GLOSSARY.items():
            words.append(f"  {term}", "bold")
            words.append(f": {meaning}.\n")
        yield VerticalScroll(Static(HELP_PLAY), Static(HELP_KEYS), Static(words), id="body")

    def on_mount(self) -> None:
        """Let the arrows scroll."""
        self.query_one("#body").focus()


class DataPage(Page):
    """Run the toolkit on the player's own file."""

    GUIDE = "REAL DATA: type the path of a CSV with store demand, then press Enter."
    KEYS = (
        "[b $accent]enter[/] run  [b $accent]tab[/] move  "
        "[@click=screen.back][b $accent]esc[/] back[/]"
    )

    def middle(self) -> ComposeResult:
        """A box and the answer."""
        with VerticalScroll(id="body"):
            yield Static(
                "The first line must name the columns date, store and demand. You can add product, "
                "and x and y (each store's place in km) to unlock the site and route tools.\n"
                "Your file stays on this computer."
            )
            yield Input(placeholder="for example ~/demand.csv", id="path")
            with Horizontal(classes="buttons"):
                yield Button("Run the tools", variant="success", id="run")
                yield Button("Make a sample file", id="sample")
            yield Static(id="answer")

    DEFAULT_CSS = "DataPage .buttons { height: 4; } DataPage #answer { margin-top: 1; }"

    def on_mount(self) -> None:
        """Ready to type."""
        self.query_one("#path").focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Run, or write the sample."""
        if event.button.id == "sample":
            path = write_sample(paths.exports() / "sample_demand.csv")
            self.query_one("#path", Input).value = str(path)
            self.app.notify(f"Sample written to {path}. Press Run to try it.")
        else:
            self._run_tools()

    def on_input_submitted(self) -> None:
        """Enter runs."""
        self._run_tools()

    def _run_tools(self) -> None:
        text = self.query_one("#path", Input).value.strip().strip("'\"")
        box = self.query_one("#answer", Static)
        if not text or self.app.busy:
            return
        box.update("Reading the file and running every tool. This takes a few seconds...")

        def work() -> DataReport | str:
            try:
                return analyse(load_csv(Path(text)))
            except (DataError, OSError) as error:
                return str(error)

        self.app.crunch("Studying your data", work, self._show)

    def _show(self, found: DataReport | str) -> None:
        from supplyline.ui.base import report_card

        ink, out = Ink(self.app.current_theme.dark), Text()
        if isinstance(found, str):
            out.append(f"✗ {found}", ink.bad)
            self.query_one("#answer", Static).update(out)
            return
        best = found.scores[0]
        out.append("Forecast\n", f"bold {ink.info}")
        for s in found.scores:
            out.append(f"  {METHOD_NAMES[s.method]:<24} average miss {100 * s.mape:5.1f}%   "
                       f"bias {100 * s.bias:+5.1f}%\n",
                       f"bold {ink.good}" if s is best else "")  # fmt: skip
        out.append(f"  Best: {METHOD_NAMES[best.method]}. {METHOD_HELP[best.method]}\n"
                   f"  Expect to sell {found.next_week:,.0f} units in the next 7 days.\n\n")  # fmt: skip
        out.append("Stock rules\n", f"bold {ink.info}")
        for name, rule in found.rules[:20]:
            out.append(
                f"  {name:<20} when stock falls to {rule.s:,}, order back up to {rule.S:,}\n"
            )
        out.append("  This assumes a 4-day wait, $120 per order and $6 profit per unit.\n\n",
                   ink.soft)  # fmt: skip
        if found.site_info is not None:
            out.append_text(report_card(found.site_info, ink))
            out.append(f"  Put warehouses at: {', '.join(found.sites)}\n\n", "bold")
        else:
            out.append("Add x and y columns to see the site and route tools.\n", ink.soft)
        if found.route_info is not None:
            out.append_text(report_card(found.route_info, ink, None))
            out.append(f"  The quick rule would cost ${found.simple_route_cost:,.0f} a run.\n")
            for k, r in enumerate(found.routes[:12], start=1):
                out.append(f"  Truck {k}: {' → '.join(r)}\n")
        self.query_one("#answer", Static).update(out)


# --- pop-ups ---------------------------------------------------------------------------------


class Popup(ModalScreen[Any]):
    """Base for small boxes in the middle."""

    DEFAULT_CSS = """
    Popup { align: center middle; }
    Popup > Vertical { width: 70; max-width: 95%; height: auto; max-height: 95%; padding: 1 2;
                       background: $panel; border: round $accent; }
    Popup .title { text-style: bold; color: $accent; margin-bottom: 1; }
    Popup Horizontal { height: auto; margin-top: 1; }
    Popup Button { margin-right: 2; }
    Popup OptionList { height: auto; max-height: 14; border: none !important; background: $panel; }
    """
    if TYPE_CHECKING:
        app: SupplyLineApp


class Confirm(Popup):
    """Yes or no."""

    BINDINGS: ClassVar = [
        Binding("y", "answer(True)", "yes", show=False),
        Binding("n,escape", "answer(False)", "no", show=False),
    ]

    def __init__(self, title: str, text: str) -> None:
        super().__init__()
        self.words = (title, text)

    def compose(self) -> ComposeResult:
        """Question and two buttons."""
        with Vertical():
            yield Static(self.words[0], classes="title", markup=False)
            yield Static(self.words[1], markup=False)
            with Horizontal():
                yield Button("Yes (y)", variant="success", id="yes")
                yield Button("No (n)", id="no")

    def on_mount(self) -> None:
        """Enter means yes."""
        self.query_one("#yes").focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """A click."""
        self.dismiss(event.button.id == "yes")

    def action_answer(self, yes: bool) -> None:
        """A key."""
        self.dismiss(yes)


class SaveMenu(Popup):
    """Pick a slot."""

    BINDINGS: ClassVar = [Binding("escape", "dismiss(None)", "close", show=False)]

    def compose(self) -> ComposeResult:
        """Six slots."""
        saved = {s.slot: s for s in self.app.store.saved_games()}
        with Vertical():
            yield Static("Save where? Enter picks a slot, Esc closes this.", classes="title")
            yield OptionList(*(
                Option(f"Slot {k}   {saved[k].title}, {saved[k].label}" if k in saved
                       else f"Slot {k}   empty", id=k)
                for k in SLOTS
            ))  # fmt: skip

    def on_mount(self) -> None:
        """Ready for the arrow keys."""
        self.query_one(OptionList).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Done."""
        self.dismiss(event.option.id)


class EndScreen(Popup):
    """The result of a finished game."""

    BINDINGS: ClassVar = [
        Binding("escape,enter", "look", "look around", show=False),
        Binding("q", "menu", "menu", show=False),
    ]

    def __init__(self, game: Game) -> None:
        super().__init__()
        self.finished = game

    def compose(self) -> ComposeResult:
        """Stars, goals and score."""
        game, ink = self.finished, Ink(self.app.current_theme.dark)
        out = Text()
        if game.over == "bankrupt":
            out.append("The bank closed your company. Try again with fewer trucks, smaller "
                       "warehouses, or a loan before the cash runs out.\n\n", ink.bad)  # fmt: skip
        for g in game.goals():
            met = g.met(game.metric(g.metric)) and game.over != "bankrupt"
            out.append("★ " if met else "☆ ", f"bold {ink.good if met else ink.soft}")
            out.append(g.text() + "\n")
        out.append(f"\nScore: {game.score():,}\n", f"bold {ink.base}")
        best = self.app.store.scores(board_for(game), 1)
        if best:
            out.append(f"Your best here: {best[0].score:,}\n", ink.soft)
        with Vertical():
            title = (
                "Bankrupt" if game.over == "bankrupt" else f"Finished! {game.won_stars} of 3 stars"
            )
            yield Static(title, classes="title")
            yield Static(out)
            with Horizontal():
                yield Button("Look around", id="look")
                yield Button("Main menu (q)", variant="success", id="menu")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """A click."""
        if event.button.id == "menu":
            self.action_menu()
        else:
            self.action_look()

    def action_look(self) -> None:
        """Stay and read the reports."""
        self.dismiss(None)

    def action_menu(self) -> None:
        """Back to the menu."""
        self.dismiss(None)
        self.app.call_later(self.app.action_leave)
