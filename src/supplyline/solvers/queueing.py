"""Waiting lines: the M/M/c formulas for dock doors."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QueueResult:
    """Long-run averages for a line with ``c`` identical doors. Times are in hours."""

    rho: float  # share of the time the doors are busy
    p_wait: float  # chance that a truck has to wait
    lq: float  # trucks waiting
    wq: float  # hours waiting
    w: float  # hours waiting plus being served
    l: float  # trucks waiting or being served  # noqa: E741
    p0: float  # chance that the dock is empty

    @property
    def stable(self) -> bool:
        """False when trucks arrive faster than the doors can handle."""
        return self.rho < 1


def mmc(arrivals: float, service_rate: float, doors: int) -> QueueResult:
    """M/M/c: random arrivals per hour, random service times, ``doors`` servers."""
    if arrivals < 0 or service_rate <= 0 or doors < 1:
        raise ValueError("Need arrivals >= 0, service rate > 0 and at least one door.")
    a = arrivals / service_rate
    rho = a / doors
    if rho >= 1:
        inf = math.inf
        return QueueResult(rho, 1.0, inf, inf, inf, inf, 0.0)
    # Erlang B by its stable recursion, then Erlang C from it.
    b = 1.0
    for k in range(1, doors + 1):
        b = a * b / (k + a * b)
    p_wait = b / (1 - rho * (1 - b))
    lq = p_wait * rho / (1 - rho)
    wq = lq / arrivals if arrivals > 0 else 0.0
    terms = sum(a**k / math.factorial(k) for k in range(doors))
    p0 = 1 / (terms + a**doors / (math.factorial(doors) * (1 - rho)))
    return QueueResult(rho, p_wait, lq, wq, wq + 1 / service_rate, lq + a, p0)


def doors_needed(arrivals: float, service_rate: float, max_wait: float, limit: int = 60) -> int:
    """Fewest doors that keep the average wait at or under ``max_wait`` hours."""
    for doors in range(1, limit + 1):
        result = mmc(arrivals, service_rate, doors)
        if result.stable and result.wq <= max_wait:
            return doors
    return limit
