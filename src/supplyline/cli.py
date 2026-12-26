"""The ``supplyline`` command."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def _check() -> int:
    """Play a short game without a screen, to prove that the install works."""
    from supplyline import paths
    from supplyline.game.bot import play
    from supplyline.game.game import Game
    from supplyline.game.scenarios import scenario
    from supplyline.solvers.engines import available

    print(f"Your saves live in {paths.home()}")
    for name, ready in available().items():
        print(f"  {'ok     ' if ready else 'missing'} {name}")
    game = play(Game(scenario(1).make_config()), days=14)
    fine = game.day == 14 and game.company.ledger.snapshot(0).balances()
    print("Played 14 test days. " + ("Everything works." if fine else "Something is wrong."))
    return 0 if fine else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Start the game."""
    from supplyline import __version__

    parser = argparse.ArgumentParser(
        prog="supplyline", description="Supply Line: a terminal tycoon game with real OR solvers."
    )
    parser.add_argument("--version", action="version", version=f"supplyline {__version__}")
    parser.add_argument("--check", action="store_true", help="test the install without a screen")
    args = parser.parse_args(argv)
    if args.check:
        return _check()
    if not sys.stdout.isatty() or not sys.stdin.isatty():
        print("Supply Line needs a real terminal window. Open one and type: supplyline")
        return 2
    from supplyline.ui.app import SupplyLineApp

    SupplyLineApp().run()
    return 0
