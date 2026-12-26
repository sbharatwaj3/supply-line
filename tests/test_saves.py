"""Saves, settings, scores and old save formats."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from supplyline import paths
from supplyline.game.scenarios import GameConfig
from supplyline.saves.migrations import CURRENT, DOWN, UP, migrate
from supplyline.saves.store import SLOTS, Store, board_for
from tests.helpers import small_game

rules = st.fixed_dictionaries({
    "kind": st.sampled_from(["sS", "base"]), "s": st.integers(0, 9999), "S": st.integers(1, 9999)
})  # fmt: skip
old_saves = st.fixed_dictionaries({
    "day": st.integers(0, 5000),
    "company": st.fixed_dictionaries({
        "name": st.text(max_size=12),
        "warehouses": st.lists(
            st.fixed_dictionaries({"id": st.integers(0, 9), "policies": st.lists(rules, max_size=4)}),
            max_size=4,
        ),
    }),
})  # fmt: skip


@settings(max_examples=40)
@given(old_saves)
def test_migrations_round_trip(data: dict[str, object]) -> None:
    before = json.dumps(data, sort_keys=True)
    new = migrate(data, 1)
    assert json.dumps(migrate(new, CURRENT, 1), sort_keys=True) == before
    assert json.dumps(data, sort_keys=True) == before  # the input is left alone
    assert "auto" in new
    assert "frames" in new


@pytest.mark.parametrize("version", range(1, CURRENT + 1))
def test_every_format_still_loads(version: int) -> None:
    game = small_game()
    game.advance(3)
    game.sim.frames.clear()
    store = Store()
    store.write_raw("1", migrate(game.to_json(), CURRENT, version), version)
    again = store.load("1")
    again.sim.frames.clear()
    assert again.to_json() == game.to_json()


@pytest.mark.parametrize("version", [0, CURRENT + 1, 99])
def test_future_formats_get_a_clear_message(version: int) -> None:
    with pytest.raises(ValueError, match="update Supply Line"):
        migrate({}, version)


def test_every_step_has_a_way_back() -> None:
    assert set(UP) == set(range(1, CURRENT))
    assert set(DOWN) == set(range(2, CURRENT + 1))


def test_loaded_game_plays_on_the_same_way() -> None:
    game = small_game(7, ("M", "S"), rivals=["cheap", "optimizer"])
    game.advance(45)
    store = Store()
    store.save(game, "2")
    copy = store.load("2")
    assert copy.to_json() == game.to_json()
    game.advance(50)
    copy.advance(50)
    assert copy.to_json() == game.to_json()


def test_slots() -> None:
    store, game = Store(), small_game()
    assert store.saved_games() == []
    for slot in SLOTS:
        store.save(game, slot)
    store.save(game)
    assert len(store.saved_games()) == 7
    store.delete("3")
    assert "3" not in {s.slot for s in store.saved_games()}
    with pytest.raises(KeyError):
        store.load("3")


def test_saving_again_replaces() -> None:
    store, game = Store(), small_game()
    store.save(game, "1")
    game.advance(2)
    store.save(game, "1")
    assert len(store.saved_games()) == 1
    assert store.load("1").day == 2


def test_saving_in_the_middle_of_a_day_finishes_it() -> None:
    store, game = Store(), small_game()
    game.step_hour()
    store.save(game, "1")
    assert store.load("1").day == 1


def test_settings_are_remembered() -> None:
    Store().set("theme", "paper-day")
    assert Store().get("theme") == "paper-day"
    assert Store().get("nothing", "x") == "x"


def test_leaderboard_order() -> None:
    store = Store()
    for score, stars in [(10, 1), (30, 3), (20, 2)]:
        store.add_score("campaign-4", "A", score, stars)
    store.add_score("daily-1", "B", 99, 1)
    assert [r.score for r in store.scores("campaign-4")] == [30, 20, 10]
    assert store.scores()[0].score == 99
    assert store.best_stars() == {4: 3}


def test_leaderboard_is_limited() -> None:
    store = Store()
    for k in range(15):
        store.add_score("x", "A", k, 0)
    assert len(store.scores("x")) == 10


@pytest.mark.parametrize(
    ("config", "board"),
    [
        (GameConfig(mode="campaign", scenario=3, cities=30), "campaign-3"),
        (GameConfig(mode="daily", seed=20260301, cities=30), "daily-20260301"),
        (GameConfig(seed=9, cities=30), "sandbox-9"),
    ],
)
def test_board_names(config: GameConfig, board: str) -> None:
    from supplyline.game.game import Game

    assert board_for(Game(config)) == board


def test_everything_lives_in_the_home_folder(own_home: Path) -> None:
    Store()
    assert paths.database().parent == own_home
    assert paths.exports().is_relative_to(own_home)


def test_default_home_is_dot_supplyline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SUPPLYLINE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert paths.home() == tmp_path / ".supplyline"
