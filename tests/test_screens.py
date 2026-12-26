"""The full-screen interface, driven by a robot at the keyboard."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from rich.cells import cell_len
from textual.pilot import Pilot
from textual.widgets import Static

from supplyline.game.game import Game
from supplyline.game.scenarios import scenario
from supplyline.saves.store import Store
from supplyline.ui import draw, menus
from supplyline.ui.app import SupplyLineApp
from supplyline.ui.base import GLOBAL_HINTS, NAV, GameScreen
from supplyline.ui.mapview import RegionMap, neighbour
from supplyline.ui.text import GLOSSARY, STEPS
from tests.helpers import small_game

SCREENS = {name: key for name, key, _ in NAV}
SIZES = [(80, 24), (120, 36), (180, 50)]


async def settle(app: SupplyLineApp, pilot: Pilot[None]) -> None:
    """Wait until the solver thread is done."""
    for _ in range(600):
        await pilot.pause(0.02)
        if not app.busy:
            break
    assert not app.busy
    await pilot.pause()


async def begin(app: SupplyLineApp, pilot: Pilot[None], game: Game | None = None) -> Game:
    game = game or small_game()
    app.start_game(game)
    await settle(app, pilot)
    return game


def words(app: SupplyLineApp, where: str) -> str:
    widget = app.screen.query_one(where, Static)
    return "\n".join(strip.text for strip in widget.render_lines(widget.size.region))


@pytest.mark.parametrize("name", list(SCREENS))
async def test_tutorial_and_key_bar_on_every_screen(name: str) -> None:
    game = small_game()
    for size in SIZES:
        app = SupplyLineApp()
        async with app.run_test(size=size) as pilot:
            await begin(app, pilot, game)
            await pilot.press(SCREENS[name])
            await settle(app, pilot)
            check_bars(app, name, size)


def check_bars(app: SupplyLineApp, name: str, size: tuple[int, int]) -> None:
    """Header, lesson, key bar and event log are on screen and say the right things."""
    screen = app.screen
    assert isinstance(screen, GameScreen)
    assert name == screen.NAME
    guide = words(app, "#guide").strip()
    assert ":" in guide
    assert guide.endswith((".", "!", "?"))
    assert "Lesson 1 of 13" in words(app, "#tutor")
    keys = words(app, "#keys")
    for _, label, _ in GLOBAL_HINTS[1:]:
        assert label in keys
    for key, label, _ in screen.HINTS:
        assert label in keys, f"{key} is not shown"
    assert words(app, "#events").strip()
    for spot in ("#status", "#guide", "#tutor", "#keys", "#events"):
        region = screen.query_one(spot).region
        assert region.height > 0
        assert region.bottom <= size[1]


def test_each_header_fits_one_line_and_says_what_to_do() -> None:
    app = SupplyLineApp()
    for name in SCREENS:
        kind = type(app._make(name))
        assert len(kind.GUIDE) <= 80
        assert kind.GUIDE.count(":") >= 1
        assert kind.HINTS
        assert all(word in GLOSSARY for word in kind.WORDS)


async def test_lessons_can_be_finished_by_playing() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 40)) as pilot:
        game = await begin(app, pilot)
        seen = []
        for keys in (["right"], ["d"], ["2"], ["3", "o"], ["4", "o"], ["5", "a"], ["6", "o"],
                     ["7", "o"], ["8"], ["9"], ["0"], ["r"], ["1", "d"]):  # fmt: skip
            seen.append(game.tutorial_step)
            for key in keys:
                await pilot.press(key)
                await settle(app, pilot)
            assert app.step_done, f"lesson {game.tutorial_step + 1} was not ticked off"
            await pilot.press("f2")
            await settle(app, pilot)
        assert seen == list(range(13))
        assert not app.teaching


async def test_lessons_can_be_hidden_and_stay_hidden() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await begin(app, pilot)
        await pilot.press("f3")
        await pilot.pause()
        assert not app.screen.query_one("#tutor").display
        await pilot.press("2")
        await settle(app, pilot)
        assert not app.screen.query_one("#tutor").display


async def test_time_keys() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        game = await begin(app, pilot)
        await pilot.press("d")
        await settle(app, pilot)
        assert game.day == 1
        await pilot.press("w")
        await settle(app, pilot)
        assert game.day == 8
        await pilot.press("e")
        await settle(app, pilot)
        assert game.day == 91


async def test_watching_hour_by_hour() -> None:
    app = SupplyLineApp()
    app.store.set("speed", "fast")
    async with app.run_test(size=(120, 36)) as pilot:
        game = await begin(app, pilot)
        await pilot.press("space")
        assert app.playing
        for _ in range(100):
            await pilot.pause(0.05)
            if game.sim.now > game.sim.day * 24 + 1 or game.day:
                break
        await pilot.press("space")
        await settle(app, pilot)
        assert not app.playing
        assert game.sim.now > 0


async def test_long_skip_can_be_stopped() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        game = await begin(app, pilot)
        app.action_skip(364)
        await pilot.pause(0.1)
        await pilot.press("escape")
        await settle(app, pilot)
        assert game.day < 364


async def test_build_a_warehouse_from_the_map() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        game = await begin(app, pilot, small_game(sites=(), cash=6_000_000))
        await pilot.press("b")
        await settle(app, pilot)
        if isinstance(app.screen, menus.Confirm):
            await pilot.press("y")
            await settle(app, pilot)
        assert len(game.company.warehouses) == 1


@pytest.mark.parametrize("name", ["sites", "stock", "routes", "staff", "forecast", "prices"])
async def test_solver_screens_show_the_full_report_card(name: str) -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(160, 60)) as pilot:
        await begin(app, pilot)
        await pilot.press(SCREENS[name], "o")
        await settle(app, pilot)
        text = "\n".join(
            "".join(s.text for s in line) for line in app.screen._compositor.render_strips()
        )
        for part in ("objective", "Optimality gap", "Runtime", "Why this answer?"):
            assert part in text


async def test_mouse_on_the_key_bar_and_the_map() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        game = await begin(app, pilot)
        line = words(app, "#nav")
        await pilot.click("#nav", offset=(line.index("Money") + 1, 0))
        await settle(app, pilot)
        assert isinstance(app.screen, GameScreen)
        assert app.screen.NAME == "money"
        await pilot.press("1")
        await settle(app, pilot)
        rows = words(app, "#keys").splitlines()
        row = next(k for k, text in enumerate(rows) if "day" in text)
        await pilot.click("#keys", offset=(rows[row].index("day") + 1, row))
        await settle(app, pilot)
        assert game.day == 1


async def test_arrow_keys_walk_the_map() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await begin(app, pilot)
        start = app.city
        for key in ("right", "down", "left", "up"):
            await pilot.press(key)
            await pilot.pause()
        assert 0 <= app.city < 30
        await pilot.press("right")
        await pilot.pause()
        assert app.city != start or app.step_done


@pytest.mark.parametrize("theme", ["harbor-night", "paper-day", "green-screen", "high-contrast"])
async def test_themes(theme: str) -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        app.set_theme(theme)
        await begin(app, pilot)
        for key in SCREENS.values():
            await pilot.press(key)
            await settle(app, pilot)
        assert app.theme == theme
        assert Store().get("theme") == theme


async def test_command_palette_finds_screens() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await begin(app, pilot)
        names = [c.title for c in app.get_system_commands(app.screen)]
        assert sum(n.startswith("Go to") for n in names) == len(NAV)


async def test_save_slot_and_continue() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await begin(app, pilot)
        await pilot.press("d")
        await settle(app, pilot)
        await pilot.press("s", "enter")
        await settle(app, pilot)
        assert Store().load("1").day == 1
        await pilot.press("q")
        await settle(app, pilot)
        if isinstance(app.screen, menus.Confirm):
            await pilot.press("y")
            await settle(app, pilot)
        assert isinstance(app.screen, menus.MainMenu)
        await pilot.press("home", "enter")
        await settle(app, pilot)
        assert app.game is not None
        assert app.game.day == 1


async def test_end_screen_records_the_score() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        game = Game(scenario(1).make_config())
        game.advance(181)
        await begin(app, pilot, game)
        await pilot.press("d")
        await settle(app, pilot)
        assert isinstance(app.screen, menus.EndScreen)
        assert len(Store().scores("campaign-1")) == 1


MENUS: list[tuple[int, Callable[[], type]]] = [
    (0, lambda: menus.CampaignMenu), (1, lambda: menus.SandboxMenu), (3, lambda: menus.LoadMenu),
    (4, lambda: menus.ScoresPage), (5, lambda: menus.DataPage), (6, lambda: menus.SettingsPage),
    (7, lambda: menus.HelpScreen),
]  # fmt: skip


@pytest.mark.parametrize(("row", "kind"), MENUS)
async def test_menu_pages(row: int, kind: Callable[[], type]) -> None:
    size = (80, 24)
    app = SupplyLineApp()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        await pilot.press("home", *["down"] * row, "enter")
        await settle(app, pilot)
        assert isinstance(app.screen, kind())
        guide, keys = (app.screen.query_one(w).region for w in ("#guide", "#keys"))
        assert guide.height == 1
        assert keys.bottom <= size[1]
        await pilot.press("escape")
        await settle(app, pilot)
        assert isinstance(app.screen, menus.MainMenu)


async def test_start_a_mission_from_the_menu() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        await pilot.press("home", "enter")
        await settle(app, pilot)
        await pilot.press("enter")
        await settle(app, pilot)
        assert app.game is not None
        assert app.game.config.scenario == 1


async def test_help_explains_every_word() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await begin(app, pilot)
        await pilot.press("question_mark")
        await settle(app, pilot)
        assert isinstance(app.screen, menus.HelpScreen)
        await pilot.press("escape")
        await settle(app, pilot)
        assert isinstance(app.screen, GameScreen)


@pytest.mark.parametrize("name", list(SCREENS))
async def test_every_shown_key_is_safe_to_press(name: str) -> None:
    """Press every key on the screen's bar once. Nothing may crash."""
    app = SupplyLineApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await begin(app, pilot, small_game(cash=8_000_000))
        await pilot.press("w")
        await settle(app, pilot)
        found = [b if isinstance(b, tuple) else (b.key,) for b in app._make(name).BINDINGS]
        keys = [str(b[0]).split(",")[0] for b in found]
        for key in [*keys, "enter", "up", "down"]:
            await pilot.press(SCREENS[name])
            await settle(app, pilot)
            await pilot.press(key)
            await settle(app, pilot)
            for _ in range(3):
                if isinstance(app.screen, GameScreen):
                    break
                await pilot.press("escape")
                await settle(app, pilot)
            assert isinstance(app.screen, GameScreen), f"{name}: {key}"


# --- drawing helpers ----------------------------------------------------------------------------


@pytest.mark.parametrize(("width", "height"), [(20, 4), (40, 9), (97, 6)])
def test_line_chart_fits_its_box(width: int, height: int) -> None:
    ink = draw.Ink(True)
    chart = draw.line_chart([([1, 5, 3, 9.5], ink.series[0])], width, height, ink)
    lines = chart.plain.split("\n")
    assert len(lines) <= height
    assert max(map(cell_len, lines)) <= width


def test_charts_with_no_data_do_not_crash() -> None:
    ink = draw.Ink(False)
    assert draw.line_chart([([], "red")], 30, 5, ink) is not None
    assert draw.bar_chart([], 30, ink).plain
    assert draw.sparkline([], 10) is not None
    assert draw.line_chart([([4.0, 4.0], "red")], 30, 5, ink).plain


def test_bars_grow_with_the_value() -> None:
    assert len(draw.bar(9, 10, 20).strip()) > len(draw.bar(3, 10, 20).strip())
    assert cell_len(draw.bar(10, 10, 20)) == 20


@pytest.mark.parametrize(
    ("value", "text"), [(950, "$950"), (12_300, "$12.3k"), (4_000_000, "$4.0M"), (-1500, "-$1.5k")]
)
def test_short_money(value: float, text: str) -> None:
    assert draw.money(value) == text


async def test_map_shows_warehouses_rivals_and_cities() -> None:
    app = SupplyLineApp()
    async with app.run_test(size=(140, 45)) as pilot:
        game = await begin(app, pilot, small_game(rivals=["cheap", "fast"]))
        picture = app.screen.query_one(RegionMap).render().plain
        assert picture.count("■") >= 1
        assert picture.count("▲") >= 1
        assert picture.count("●") + picture.count("◐") >= 10
        assert any("\u2800" < ch <= "\u28ff" for ch in picture)  # braille roads
        assert game.world.cities[app.city].name in picture


def test_neighbour_moves_the_right_way() -> None:
    game = small_game()
    towns = game.world.cities
    middle = min(towns, key=lambda c: abs(c.x - 500) + abs(c.y - 280)).id
    right, left = neighbour(game, middle, 1, 0), neighbour(game, middle, -1, 0)
    assert towns[right].x > towns[middle].x > towns[left].x


def test_lessons_and_glossary_are_plain() -> None:
    assert len(STEPS) == 13
    assert {s.screen for s in STEPS} <= set(SCREENS)
    for step in STEPS:
        assert len(step.text) < 230
    for meaning in GLOSSARY.values():
        assert 10 < len(meaning) < 140
