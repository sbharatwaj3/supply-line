"""The full-screen app: it owns the game, the clock, saving and moving between screens."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, ClassVar, TypeVar

from textual.app import App, SystemCommand
from textual.binding import Binding
from textual.screen import Screen
from textual.theme import Theme
from textual.worker import Worker, WorkerState

from supplyline.game.game import Game
from supplyline.saves.store import AUTOSAVE, Store, board_for
from supplyline.ui.base import GLOBAL_HINTS, NAV, GameScreen, bindings
from supplyline.ui.mapview import RegionMap
from supplyline.ui.text import STEPS

T = TypeVar("T")

THEMES = (
    Theme(
        "harbor-night", primary="#1f4e79", secondary="#2a9d8f", accent="#ffcf5c",
        foreground="#e8edf2", background="#0c1219", surface="#121b25", panel="#1b2835",
        success="#4fc98a", warning="#f0b429", error="#ff6b6b", dark=True,
    ),
    Theme(
        "paper-day", primary="#b9d3ea", secondary="#00695f", accent="#8a4b00",
        foreground="#1b2024", background="#faf8f3", surface="#f1eee6", panel="#e4dfd3",
        success="#0b7a3e", warning="#9a6200", error="#c02424", dark=False,
    ),
    Theme(
        "green-screen", primary="#0f4d24", secondary="#3ddc72", accent="#d6ff5c",
        foreground="#b8f7c8", background="#041007", surface="#07180b", panel="#0c2612",
        success="#3ddc72", warning="#ffd84d", error="#ff7a5c", dark=True,
    ),
    Theme(
        "high-contrast", primary="#003a8c", secondary="#00ffff", accent="#ffff00",
        foreground="#ffffff", background="#000000", surface="#000000", panel="#1a1a1a",
        success="#00ff66", warning="#ffcc00", error="#ff5555", dark=True,
    ),
)  # fmt: skip
SPEEDS = {"slow": 0.8, "normal": 0.35, "fast": 0.12}


class SupplyLineApp(App[None]):
    """Supply Line."""

    TITLE = "Supply Line"
    ENABLE_COMMAND_PALETTE = True
    HORIZONTAL_BREAKPOINTS = [
        (0, "-narrow"), (100, "-wide"),
    ]  # fmt: skip
    VERTICAL_BREAKPOINTS = [(0, "-short"), (30, "-tall")]
    BINDINGS: ClassVar[list[Any]] = [
        *bindings(GLOBAL_HINTS),
        *(Binding(key, f"go('{name}')", label, show=False) for name, key, label in NAV),
        Binding("f2", "next_lesson", "next lesson", show=False),
        Binding("f3", "hide_lessons", "hide lessons", show=False),
        Binding("f4", "next_theme", "change colours", show=False),
        Binding("escape", "stop", "stop", show=False),
    ]
    CSS = """
    Toast { width: 50; }
    """

    def __init__(self, store: Store | None = None) -> None:
        super().__init__()
        self.store = store or Store()
        self.game: Game | None = None
        self.busy = ""  # what a worker is doing, or empty
        self.playing = False
        self.wid = 0  # chosen warehouse
        self.city = 0  # chosen city
        self.product = 0  # chosen product
        self.cache: dict[str, Any] = {}  # solver answers for today
        self.teaching = False
        self.step_done = False
        self._halt = False
        self._then: Callable[[Any], None] | None = None
        self._scored = False
        for theme in THEMES:
            self.register_theme(theme)

    # --- start and end ------------------------------------------------------------------------

    def on_mount(self) -> None:
        """Open the main menu."""
        from supplyline.ui.menus import MainMenu

        wanted = self.store.get("theme", "harbor-night")
        self.theme = wanted if wanted in self.available_themes else "harbor-night"
        self._clock = self.set_interval(SPEEDS[self.store.get("speed", "normal")], self._tick)
        self.push_screen(MainMenu())

    def start_game(self, game: Game, fresh: bool = True) -> None:
        """Begin or resume playing."""
        self.game, self.playing, self._scored = game, False, bool(game.over)
        self.cache.clear()
        own = game.company.warehouses
        self.wid = own[0].id if own else 0
        self.city = own[0].city if own else int(game.world.population.argmax())
        self.product = game.company.carry.index(True)
        self.teaching = self.store.get("lessons", "on") == "on"
        self.step_done = False
        self.switch_screen(self._make("map"))
        if fresh:
            self.store.save(game)

    def _make(self, name: str) -> GameScreen:
        from supplyline.ui import overview, tools

        table: dict[str, type[GameScreen]] = {
            "map": overview.MapScreen, "numbers": overview.NumbersScreen,
            "sites": tools.SitesScreen, "stock": tools.StockScreen,
            "forecast": tools.ForecastScreen, "routes": tools.RoutesScreen,
            "staff": tools.StaffScreen, "docks": tools.DocksScreen, "money": overview.MoneyScreen,
            "rivals": overview.RivalsScreen, "contracts": overview.ContractsScreen,
            "prices": overview.PricesScreen, "log": overview.LogScreen,
            "report": overview.ReportScreen, "replay": overview.ReplayScreen,
        }  # fmt: skip
        return table[name]()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Game keys only work while a game is on screen."""
        del parameters
        game_only = ("go", "play", "skip", "skip_quarter", "save_menu", "leave", "next_lesson",
                     "hide_lessons")  # fmt: skip
        return isinstance(self.screen, GameScreen) if action in game_only else True

    def view(self) -> GameScreen | None:
        """The game screen under any pop-up."""
        return next((s for s in reversed(self.screen_stack) if isinstance(s, GameScreen)), None)

    def refresh_view(self) -> None:
        """Redraw the present game screen."""
        view = self.view()
        if view is not None and view.is_mounted:
            view.show_all()

    def action_go(self, name: str) -> None:
        """Open a main screen."""
        if self.busy:
            self.notify("One moment, I am still busy.", severity="warning")
        else:
            self.switch_screen(self._make(name))

    def action_help(self) -> None:
        """Open the help page."""
        from supplyline.ui.menus import HelpScreen

        if not isinstance(self.screen, HelpScreen):
            self.push_screen(HelpScreen())

    def action_leave(self) -> None:
        """Save and go back to the main menu."""
        from supplyline.ui.menus import MainMenu

        if self.busy:
            self.notify("One moment, I am still busy.", severity="warning")
            return
        self.playing = False
        self.autosave()
        self.switch_screen(MainMenu())
        self.game = None

    async def action_quit(self) -> None:
        """Save, then close."""
        self._halt = True
        if self.busy:
            await self.workers.wait_for_complete()
        self.autosave()
        self.exit()

    # --- saving --------------------------------------------------------------------------------

    def autosave(self) -> None:
        """Keep a copy of the present game."""
        if self.game is not None and not self.busy:
            self.store.save(self.game, AUTOSAVE)

    def action_save_menu(self) -> None:
        """Choose a slot to save in."""
        from supplyline.ui.menus import SaveMenu

        if self.busy or self.game is None:
            return
        self.playing = False

        def chosen(slot: str | None) -> None:
            if slot and self.game is not None:
                self.store.save(self.game, slot)
                self.notify(f"Saved in slot {slot}.")
                self.refresh_view()

        self.push_screen(SaveMenu(), chosen)

    # --- the clock -----------------------------------------------------------------------------

    def set_speed(self, name: str) -> None:
        """How fast hour-by-hour play runs."""
        self.store.set("speed", name)
        self._clock.stop()
        self._clock = self.set_interval(SPEEDS[name], self._tick)

    def action_play(self) -> None:
        """Start or pause hour-by-hour play."""
        if self.busy or self.game is None:
            return
        if self.game.over:
            self.show_end()
            return
        self.playing = not self.playing
        self.refresh_view()

    def _tick(self) -> None:
        game = self.game
        if not self.playing or self.busy or game is None or not isinstance(self.screen, GameScreen):
            return
        if game.sim.env is not None and int(game.sim.now) - game.day * 24 == 23:
            # Midnight can start weekly solver work, so it runs in the background.
            self.crunch("Closing the day", game.step_hour, lambda _: self._day_over())
            return
        game.step_hour()
        self.refresh_view()

    def _day_over(self) -> None:
        game = self.game
        assert game is not None
        self.cache.clear()
        if game.day % 7 == 0:
            self.autosave()
        self.tutor("day")
        self.refresh_view()
        if game.over:
            self.show_end()

    def action_skip(self, days: int) -> None:
        """Play some days in one go."""
        game = self.game
        if self.busy or game is None:
            return
        if game.over:
            self.show_end()
            return
        self.playing, self._halt = False, False
        before = len(game.company.ledger.statements)

        def tick(done: int, total: int) -> bool:
            if total > 1:
                self.call_from_thread(self._progress, done, total)
            return self._halt

        def finished(_: int) -> None:
            self._day_over()
            books = game.company.ledger.statements
            if len(books) > before:
                self.notify(
                    f"The quarter is over. Profit: ${books[-1].profit / 100:,.0f}. "
                    "Press 9 for the report, or r for advice.", title="Quarter finished", timeout=8,
                )  # fmt: skip

        self.crunch("Playing", lambda: game.advance(days, tick), finished)

    def action_skip_quarter(self) -> None:
        """Play to the end of the quarter."""
        if self.game is not None:
            self.action_skip(self.game.days_left_in_quarter())

    def _progress(self, done: int, total: int) -> None:
        filled = round(20 * done / total)
        self.busy = f"Playing day {done} of {total}  {'█' * filled}{'░' * (20 - filled)}"
        view = self.view()
        if view is not None and view.is_mounted:
            view.show_status()

    def action_stop(self) -> None:
        """Stop a long skip, or pause."""
        self._halt = True
        if self.playing:
            self.playing = False
            self.refresh_view()

    # --- background work -------------------------------------------------------------------------

    def crunch(self, label: str, work: Callable[[], T], then: Callable[[T], None]) -> None:
        """Run slow work beside the screen, then hand the answer to ``then``."""
        if self.busy:
            return
        self.busy, self._then = label, then
        self._freeze(True)
        view = self.view()
        if view is not None and view.is_mounted:
            view.show_status()
        self.run_worker(work, name="crunch", thread=True, exit_on_error=False)

    def _freeze(self, on: bool) -> None:
        view = self.view()
        if view is not None:
            for m in view.query(RegionMap):
                m.frozen = on

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        """Deliver the answer of finished background work."""
        if event.worker.name != "crunch" or event.state not in (
            WorkerState.SUCCESS, WorkerState.ERROR, WorkerState.CANCELLED,
        ):  # fmt: skip
            return
        self.busy = ""
        self._freeze(False)
        then, self._then = self._then, None
        if event.state == WorkerState.SUCCESS and then is not None:
            then(event.worker.result)
        elif event.state == WorkerState.ERROR:
            self.playing = False
            self.log.error(event.worker.error)
            self.notify(
                f"That did not work: {event.worker.error}. Your game is still safe.",
                severity="error", timeout=10,
            )  # fmt: skip
            self.refresh_view()

    # --- lessons ---------------------------------------------------------------------------------

    def tutor(self, event: str) -> None:
        """Tell the guide what the player just did."""
        game = self.game
        if game is None or not self.teaching:
            return
        k = game.tutorial_step
        if self.step_done and k + 1 < len(STEPS) and STEPS[k + 1].done == event:
            game.tutorial_step += 1  # they moved on without pressing F2
        elif k >= len(STEPS) or STEPS[k].done != event:
            return
        self.step_done = True
        view = self.view()
        if view is not None and view.is_mounted:
            view.show_tutor()

    def action_next_lesson(self) -> None:
        """Go to the next lesson."""
        game = self.game
        if game is None or not self.teaching:
            return
        game.tutorial_step += 1
        self.step_done = False
        if game.tutorial_step >= len(STEPS):
            self.action_hide_lessons()
            self.notify("Lessons finished. You can switch them on again in Settings.")
        self.refresh_view()

    def action_hide_lessons(self) -> None:
        """Hide the lessons for good. Settings can bring them back."""
        self.teaching = False
        self.store.set("lessons", "off")
        self.refresh_view()

    # --- end of a game ---------------------------------------------------------------------------

    def show_end(self) -> None:
        """Final score."""
        from supplyline.ui.menus import EndScreen

        game = self.game
        if game is None:
            return
        self.playing = False
        if not self._scored:
            self._scored = True
            name = self.store.get("name", "Player")
            self.store.add_score(board_for(game), name, game.score(), game.won_stars)
            self.store.save(game, AUTOSAVE)
        self.push_screen(EndScreen(game))

    # --- themes and the command palette ----------------------------------------------------------

    def action_next_theme(self) -> None:
        """Change colours."""
        names = [t.name for t in THEMES]
        k = names.index(self.theme) if self.theme in names else -1
        self.set_theme(names[(k + 1) % len(names)])

    def set_theme(self, name: str) -> None:
        """Use a theme and remember it."""
        self.theme = name
        self.store.set("theme", name)
        self.refresh_view()

    def get_system_commands(self, screen: Screen[Any]) -> Iterable[SystemCommand]:
        """Everything you can do, for the ctrl+p search box."""
        if isinstance(screen, GameScreen):
            for name, key, label in NAV:
                yield SystemCommand(
                    f"Go to {label}", f"Same as pressing {key}", lambda n=name: self.action_go(n)
                )
            for key, words, action in (*screen.HINTS, *GLOBAL_HINTS):
                if action:
                    target = action if action.startswith("app.") else f"screen.{action}"
                    yield SystemCommand(
                        words.capitalize(), f"Same as pressing {key}",
                        lambda a=target: self.call_later(self.run_action, a),
                    )  # fmt: skip
        for theme in THEMES:
            yield SystemCommand(
                f"Colours: {theme.name}", "Change how the game looks",
                lambda n=theme.name: self.set_theme(n),
            )  # fmt: skip
        yield SystemCommand("Quit", "Save and close the game", self.action_quit)
