"""Save format versions, and the steps that convert between them.

* Version 1 had no record of who runs each area and no replay frames.
* Version 2 added ``auto`` (hand, simple rule or solver) and the ``by_hand`` mark on order rules.
* Version 3 added replay ``frames``, extra loading doors and the position in the tutorial.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

from supplyline.types import Json

CURRENT = 3


def _up_1(data: Json) -> Json:
    data["auto"] = {"stock": "simple", "routes": "simple", "staff": "simple"}
    for w in data["company"]["warehouses"]:
        for rule in w["policies"]:
            rule["by_hand"] = False
    return data


def _down_2(data: Json) -> Json:
    del data["auto"]
    for w in data["company"]["warehouses"]:
        for rule in w["policies"]:
            del rule["by_hand"]
    return data


def _up_2(data: Json) -> Json:
    data["frames"] = []
    data["tutorial_step"] = 0
    for w in data["company"]["warehouses"]:
        w["extra_doors"] = 0
    return data


def _down_3(data: Json) -> Json:
    del data["frames"]
    del data["tutorial_step"]
    for w in data["company"]["warehouses"]:
        del w["extra_doors"]
    return data


UP: dict[int, Callable[[Json], Json]] = {1: _up_1, 2: _up_2}
DOWN: dict[int, Callable[[Json], Json]] = {2: _down_2, 3: _down_3}


def migrate(data: Json, version: int, target: int = CURRENT) -> Json:
    """Convert a saved game from ``version`` to ``target``, one step at a time."""
    if not 1 <= version <= CURRENT or not 1 <= target <= CURRENT:
        raise ValueError(
            f"This save uses format {version}, and this game knows formats 1 to {CURRENT}. "
            "Please update Supply Line."
        )
    out = copy.deepcopy(data)
    while version < target:
        out = UP[version](out)
        version += 1
    while version > target:
        out = DOWN[version](out)
        version -= 1
    return out
