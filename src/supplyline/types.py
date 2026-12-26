"""Shared type aliases, calendar constants and random-stream ids."""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

IntArray: TypeAlias = NDArray[np.int64]
FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]
Json: TypeAlias = dict[str, Any]

HOURS_PER_DAY = 24
DAYS_PER_WEEK = 7
DAYS_PER_QUARTER = 91  # 13 weeks
DAYS_PER_YEAR = 364  # 4 quarters, 52 whole weeks

WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

# Each kind of randomness gets its own stream, so using one never disturbs another.
STREAM_WORLD = 1
STREAM_NAMES = 2
STREAM_DEMAND = 3
STREAM_SHOCKS = 4
STREAM_SALES = 5
STREAM_TRIPS = 6
STREAM_TRAFFIC = 7
STREAM_SUPPLY = 8
STREAM_RIVALS = 9
STREAM_CONTRACTS = 10
STREAM_PROMO = 11


def make_rng(seed: int, stream: int, *extra: int) -> np.random.Generator:
    """Return a generator that depends only on its arguments (never on call order)."""
    return np.random.default_rng([seed & 0xFFFFFFFF, stream, *[e & 0xFFFFFFFF for e in extra]])


def day_label(day: int) -> str:
    """Turn a day number into a friendly calendar label."""
    year, rest = divmod(day, DAYS_PER_YEAR)
    quarter, in_quarter = divmod(rest, DAYS_PER_QUARTER)
    week, weekday = divmod(in_quarter, DAYS_PER_WEEK)
    return f"Year {year + 1} Q{quarter + 1} week {week + 1} {WEEKDAYS[weekday]}"


def many(count: int, word: str) -> str:
    """A number with its noun: 1 truck, 2 trucks, 3 cities."""
    if count == 1:
        return f"1 {word}"
    return f"{count:,} {word[:-1] + 'ies' if word.endswith('ty') else word + 's'}"
