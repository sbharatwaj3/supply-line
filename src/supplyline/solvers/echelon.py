"""Safety stock across two levels: should it sit in the warehouse or in the stores?

This is the guaranteed-service model. The warehouse promises to ship within some number of days.
A long promise means little stock in the warehouse but more in every store. A promise of zero
days means the opposite. The tool tries every promise and keeps the cheapest.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from supplyline.solvers.inventory import z_for
from supplyline.solvers.result import SolveInfo
from supplyline.types import FloatArray


@dataclass(slots=True)
class EchelonProblem:
    """One product: a supplier feeds a warehouse, which feeds several stores."""

    supplier_days: float
    store_days: FloatArray  # truck time plus the gap between visits, per store
    store_sigma: FloatArray  # daily demand spread, per store
    warehouse_hold: float  # dollars to keep one case for a year
    store_hold: float
    service: float = 0.95


@dataclass(slots=True)
class EchelonSolution:
    """Where the safety stock goes."""

    promise: int  # days the warehouse may take before it ships
    warehouse_stock: float
    store_stock: FloatArray
    cost: float
    separate_cost: float  # cost when every place protects itself against everything
    curve: list[tuple[int, float]]
    info: SolveInfo


def stock_for_promise(p: EchelonProblem, promise: int) -> tuple[float, FloatArray, float]:
    """Safety stock at each level and its yearly cost for one promise."""
    z = z_for(p.service)
    pooled = float(np.sqrt((p.store_sigma**2).sum()))
    warehouse = z * pooled * math.sqrt(max(0.0, p.supplier_days - promise))
    stores = z * p.store_sigma * np.sqrt(p.store_days + promise)
    cost = p.warehouse_hold * warehouse + p.store_hold * float(stores.sum())
    return warehouse, np.asarray(stores, dtype=np.float64), cost


def solve_echelon(p: EchelonProblem) -> EchelonSolution:
    """Try every promise the warehouse could make, and keep the cheapest."""
    start = time.perf_counter()
    options = range(math.ceil(p.supplier_days) + 1)
    curve = [(k, stock_for_promise(p, k)[2]) for k in options]
    promise = min(curve, key=lambda c: (c[1], c[0]))[0]
    warehouse, stores, cost = stock_for_promise(p, promise)
    z = z_for(p.service)
    alone = z * p.store_sigma * np.sqrt(p.store_days + p.supplier_days)
    apart = p.store_hold * float(alone.sum())
    apart += p.warehouse_hold * stock_for_promise(p, 0)[0]
    info = SolveInfo("Stock across levels", "Full search", cost, bound=cost, proven=True)
    info.seconds = time.perf_counter() - start
    share = p.warehouse_hold * warehouse / max(cost, 1e-9)
    info.why = [
        "Good days in one town cancel out bad days in another, so one shared pile in the warehouse "
        "can be smaller than many separate piles in the stores.",
        f"Best promise: ship within {promise} day{'s' if promise != 1 else ''}. "
        f"Then {100 * share:.0f}% of the safety money sits in the warehouse.",
        f"If every place guarded against everything alone, it would cost ${apart:,.0f} a year "
        f"instead of ${cost:,.0f}.",
    ]
    return EchelonSolution(promise, warehouse, stores, cost, apart, curve, info)
