"""Every mission runs from the first day to the last without a screen."""

from __future__ import annotations

import pytest

from supplyline.game.bot import play
from supplyline.game.game import Game
from supplyline.game.scenarios import SCENARIOS, Scenario

LEAST_STARS = 1


@pytest.mark.slow
@pytest.mark.parametrize("scene", SCENARIOS, ids=lambda s: s.name)
def test_mission_runs_to_completion(scene: Scenario) -> None:
    game = play(Game(scene.make_config()))
    assert game.over == "finished"
    assert game.day == game.last_day
    assert LEAST_STARS <= game.won_stars <= 3
    assert len(game.company.ledger.statements) == scene.make_config().quarters
    for s in game.company.ledger.statements:
        assert s.balances()
    assert (game.company.store >= 0).all()
    assert game.score() > 0


@pytest.mark.slow
@pytest.mark.parametrize("scene", SCENARIOS, ids=lambda s: s.name)
def test_doing_nothing_does_not_win(scene: Scenario) -> None:
    game = Game(scene.make_config())
    game.advance(game.last_day)
    assert game.over
    assert game.stars() < 3
