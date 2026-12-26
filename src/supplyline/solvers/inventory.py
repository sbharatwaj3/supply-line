"""How much to stock: EOQ, reorder rules, safety stock and the newsvendor."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtri

from supplyline.solvers.result import SolveInfo
from supplyline.types import FloatArray

_ROOT_2PI = math.sqrt(2 * math.pi)


def normal_cdf(z: float) -> float:
    """Chance that a standard normal number is below ``z``."""
    return 0.5 * math.erfc(-z / math.sqrt(2))


def eoq(demand: float, order_cost: float, holding: float) -> float:
    """Economic order quantity: the order size with the lowest ordering plus holding cost."""
    if demand <= 0:
        return 0.0
    if order_cost < 0 or holding <= 0:
        raise ValueError("Holding cost must be positive and order cost cannot be negative.")
    return math.sqrt(2 * demand * order_cost / holding)


def eoq_cost(q: float, demand: float, order_cost: float, holding: float) -> float:
    """Yearly ordering plus holding cost for an order size."""
    return demand / q * order_cost + holding * q / 2


def z_for(service: float) -> float:
    """Safety factor for a service level, for example 0.95 gives 1.645."""
    return float(ndtri(min(0.9999, max(0.0001, service))))


def lead_time_sigma(mean: float, sigma: float, lead: float, lead_sd: float) -> float:
    """Spread of demand during the wait for an order."""
    return math.sqrt(max(0.0, lead) * sigma**2 + (mean * lead_sd) ** 2)


def safety_stock(
    service: float, mean: float, sigma: float, lead: float, lead_sd: float = 0.0
) -> float:
    """Extra stock that covers bad luck during the wait for an order."""
    return z_for(service) * lead_time_sigma(mean, sigma, lead, lead_sd)


def expected_short(z: float) -> float:
    """Average shortage in standard deviations (the normal loss function)."""
    return math.exp(-z * z / 2) / _ROOT_2PI - z * (1 - normal_cdf(z))


@dataclass(frozen=True, slots=True)
class ItemData:
    """What the inventory tools need to know about one product in one warehouse."""

    mean: float  # cases per day
    sigma: float  # daily spread
    lead: float  # days, including the wait until the next check
    lead_sd: float
    order_cost: float  # dollars per order
    holding: float  # dollars per case per day
    margin: float  # dollars lost for each sale missed
    life: int | None = None
    unit_cost: float = 0.0

    @property
    def sigma_lead(self) -> float:
        """Spread of demand while waiting for an order."""
        return max(1e-6, lead_time_sigma(self.mean, self.sigma, self.lead, self.lead_sd))


def rule_cost(item: ItemData, s: float, big_s: float) -> float:
    """Average dollars per day for the rule 'at s, order up to S'.

    Three parts: paperwork for orders, keeping goods on the shelf, and sales lost when the
    stock runs out during the wait. Goods that sit longer than their shelf life are thrown away.
    """
    if item.mean <= 0:
        return 0.0
    q = max(1.0, big_s - s)
    safety = s - item.mean * item.lead
    sl = item.sigma_lead
    short = sl * expected_short(safety / sl)
    cycles = item.mean / (q + short)
    kept = q / 2 + safety + short
    cost = cycles * item.order_cost + item.holding * max(0.0, kept) + cycles * short * item.margin
    if item.life is not None:
        # The last case of a batch waits for the safety stock and the whole batch to sell.
        limit = 0.75 * item.life * item.mean
        spoiled = max(0.0, max(0.0, safety) + q - limit)
        cost += cycles * spoiled * item.unit_cost
    return cost


@dataclass(slots=True)
class RuleSolution:
    """The best reorder rule for one item."""

    s: int
    S: int
    q: float
    safety: float
    service: float
    info: SolveInfo


def best_rule(item: ItemData, service: float | None = None) -> RuleSolution:
    """Find the cheapest (s, S) rule. Give ``service`` to fix the safety level yourself."""
    start = time.perf_counter()
    if item.mean <= 0:
        info = SolveInfo("Stock rule", "Closed form", 0.0, "$ a day", 0.0, proven=True)
        return RuleSolution(0, 0, 0.0, 0.0, 1.0, info)
    sl = item.sigma_lead
    base = item.mean * item.lead

    def best_s(q: float) -> float:
        if service is not None:
            return base + z_for(service) * sl
        found = minimize_scalar(
            lambda z: rule_cost(item, base + z * sl, base + z * sl + q),
            bounds=(-1.0, 4.5), method="bounded", options={"xatol": 1e-3},
        )  # fmt: skip
        return base + float(found.x) * sl

    low = max(1.0, item.mean * 0.5)
    q0 = eoq(item.mean, item.order_cost, item.holding)
    high = max(low + 1, q0 * 4 + sl)

    def total(log_q: float) -> float:
        q = math.exp(log_q)
        s = best_s(q)
        return rule_cost(item, s, s + q)

    grid = np.linspace(math.log(low), math.log(high), 13)
    values = [total(float(g)) for g in grid]
    k = int(np.argmin(values))
    lo, hi = float(grid[max(0, k - 1)]), float(grid[min(len(grid) - 1, k + 1)])
    fine = minimize_scalar(total, bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
    q = math.exp(float(fine.x) if fine.fun <= values[k] else float(grid[k]))
    s = best_s(q)
    si, bi = max(0, math.ceil(s)), max(1, math.ceil(s + q))
    cost = rule_cost(item, si, bi)
    z = (si - base) / sl
    info = SolveInfo("Stock rule", "SciPy search over the cost formula", cost, "$ a day")
    info.bound, info.seconds = min(cost, float(fine.fun), values[k]), time.perf_counter() - start
    level = normal_cdf(z)
    info.why = [
        f"You sell about {item.mean:,.0f} a day and wait about {item.lead:.1f} days for an order, "
        f"so {base:,.0f} cases sell while you wait.",
        f"Safety stock of {max(0, si - base):,.0f} more covers bad luck in {100 * level:.0f}% of "
        "waits. A missed sale costs "
        f"${item.margin:,.2f}, while keeping a case costs ${item.holding * 30:,.2f} a month.",
        f"Ordering {q:,.0f} at a time balances paperwork and freight against shelf cost.",
    ]
    if item.life is not None:
        info.why.append(f"It spoils after {item.life} days, so orders must stay small.")
    return RuleSolution(si, bi, q, si - base, level, info)


def base_stock_level(item: ItemData, service: float) -> int:
    """Order-up-to level when you order every single day."""
    cover = item.lead + 1
    sigma = lead_time_sigma(item.mean, item.sigma, cover, item.lead_sd)
    return max(0, math.ceil(item.mean * cover + z_for(service) * sigma))


def newsvendor(
    mean: float, sigma: float, cost: float, price: float, salvage: float = 0.0
) -> tuple[float, float]:
    """One-shot order for goods that spoil. Returns the best amount and its critical ratio."""
    if not salvage < cost < price:
        raise ValueError("The newsvendor needs salvage < cost < price.")
    ratio = (price - cost) / (price - salvage)
    return max(0.0, mean + sigma * float(ndtri(ratio))), ratio


def newsvendor_profit(
    q: float, mean: float, sigma: float, cost: float, price: float, salvage: float = 0.0
) -> float:
    """Average profit from stocking ``q`` cases for one selling period."""
    if sigma <= 0:
        sold = min(q, mean)
    else:
        sold = mean - sigma * expected_short((q - mean) / sigma)
    return price * sold + salvage * (q - sold) - cost * q


def cost_curve(item: ItemData, s: int, points: int = 60) -> tuple[FloatArray, FloatArray]:
    """Order sizes and the daily cost of each, for drawing the classic U-shaped curve."""
    best = best_rule(item)
    top = max(best.q * 3, 10.0)
    sizes = np.linspace(max(1.0, top / points), top, points)
    costs = np.array([rule_cost(item, s, s + float(q)) for q in sizes])
    return sizes, costs
