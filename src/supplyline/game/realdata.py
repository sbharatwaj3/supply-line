"""Run the toolkit on your own numbers: a CSV file of store demand.

Needed columns: ``date`` (or ``day``), ``store`` and ``demand``. Optional: ``product``, and ``x``
and ``y`` (store position in km), which unlock the site and route tools.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from supplyline.solvers import facility, forecasting, inventory, routing
from supplyline.solvers.result import SolveInfo
from supplyline.types import FloatArray


class DataError(ValueError):
    """The file cannot be used. The message says why in plain words."""


@dataclass(slots=True)
class DemandTable:
    """Demand by day and store, summed over products."""

    stores: list[str]
    products: list[str]
    demand: FloatArray  # day by store
    by_product: FloatArray  # day by product
    places: FloatArray | None  # store by (x, y)


def load_csv(path: Path) -> DemandTable:
    """Read and check a demand file."""
    path = path.expanduser()
    if not path.is_file():
        raise DataError(f"There is no file at {path}.")
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            names = {(n or "").strip().lower(): n for n in reader.fieldnames or []}
            rows = list(reader)
    except (UnicodeDecodeError, csv.Error) as error:
        raise DataError("That file is not a readable CSV text file.") from error
    when = "date" if "date" in names else "day"
    missing = [c for c in (when, "store", "demand") if c not in names]
    if missing:
        raise DataError(f"The first line must name these columns too: {', '.join(missing)}.")
    entries: list[tuple[int, str, str, float]] = []
    spots: dict[str, tuple[float, float]] = {}
    for line, row in enumerate(rows, start=2):
        try:
            stamp = (row[names[when]] or "").strip()
            day = date.fromisoformat(stamp).toordinal() if when == "date" else int(stamp)
            amount = float(row[names["demand"]])
        except (TypeError, ValueError) as error:
            raise DataError(
                f"Line {line} has a date or number I cannot read. Dates look like 2026-03-31."
            ) from error
        if not math.isfinite(amount) or amount < 0:
            raise DataError(f"Line {line} has a demand below zero or not a number.")
        store = (row[names["store"]] or "").strip()
        product = (row[names["product"]] or "").strip() if "product" in names else "everything"
        entries.append((day, store, product, amount))
        if "x" in names and "y" in names and store not in spots:
            try:
                spots[store] = (float(row[names["x"]]), float(row[names["y"]]))
            except (TypeError, ValueError) as error:
                raise DataError(f"Line {line} has an x or y that is not a number.") from error
    if not entries:
        raise DataError("The file has no rows of data.")
    first, last = min(e[0] for e in entries), max(e[0] for e in entries)
    if last - first < 34:
        raise DataError("Please give at least 35 days of history, so forecasts can be tested.")
    if last - first > 3660:
        raise DataError("The dates span more than ten years. Check for a typo in a date.")
    stores = sorted({e[1] for e in entries})
    products = sorted({e[2] for e in entries})
    demand = np.zeros((last - first + 1, len(stores)))
    by_product = np.zeros((last - first + 1, len(products)))
    s_at, p_at = {s: k for k, s in enumerate(stores)}, {p: k for k, p in enumerate(products)}
    for day, store, product, amount in entries:
        demand[day - first, s_at[store]] += amount
        by_product[day - first, p_at[product]] += amount
    places = np.array([spots[s] for s in stores]) if spots else None
    return DemandTable(stores, products, demand, by_product, places)


@dataclass(slots=True)
class Costs:
    """Prices to use with your data. Change them to match your business."""

    order_cost: float = 120.0
    hold_per_day: float = 0.02
    margin: float = 6.0
    lead_days: float = 4.0
    lead_sd: float = 1.0
    truck_units: float = 600.0
    km_cost: float = 1.9
    site_cost_day: float = 900.0


@dataclass(slots=True)
class DataReport:
    """Everything the toolkit found in your file."""

    scores: list[forecasting.Score]
    next_week: float
    rules: list[tuple[str, inventory.RuleSolution]]
    sites: list[str] = field(default_factory=list)
    site_info: SolveInfo | None = None
    routes: list[list[str]] = field(default_factory=list)
    route_info: SolveInfo | None = None
    simple_route_cost: float = 0.0


def analyse(table: DemandTable, costs: Costs | None = None) -> DataReport:
    """Forecast, set stock rules, and place sites and routes when positions are known."""
    c = costs or Costs()
    total = table.demand.sum(axis=1)
    scores = forecasting.compare(total)
    ahead = forecasting.forecast(scores[0].method, total, 7)
    rules = []
    for k, name in enumerate(table.products):
        series = table.by_product[:, k]
        recent = series[-90:]
        item = inventory.ItemData(float(recent.mean()), float(recent.std()), c.lead_days + 1,
                                  c.lead_sd, c.order_cost, c.hold_per_day, c.margin)  # fmt: skip
        rules.append((name, inventory.best_rule(item)))
    out = DataReport(scores, float(ahead.sum()), rules)
    n = len(table.stores)
    if table.places is None or n < 2:
        return out
    gap = table.places[:, None, :] - table.places[None, :, :]
    km = np.hypot(gap[..., 0], gap[..., 1]) * 1.25
    daily = table.demand[-90:].mean(axis=0)
    loads = daily / c.truck_units
    heavy = np.argsort(-daily, kind="stable")[:30]
    problem = facility.FacilityProblem(
        [int(i) for i in heavy], np.full(len(heavy), c.site_cost_day),
        np.full(len(heavy), 1e12), loads, km[heavy] * 2 * c.km_cost * loads[None, :],
        np.full(n, 1e9),
    )  # fmt: skip
    answer = facility.solve_facility(problem, 5.0)
    answer.info.unit = "$ a day"
    out.sites = [table.stores[problem.sites[i]] for i in answer.open_sites]
    out.site_info = answer.info
    base = problem.sites[answer.open_sites[0]]
    mine = [j for j in range(n) if answer.assign[j] == answer.open_sites[0] and j != base]
    mine = [j for j in mine if loads[j] > 0][:120]
    if mine:
        stops, share = [base], [0.0]
        for j in mine:
            parts = max(1, math.ceil(loads[j] - 1e-9))
            stops += [j] * parts
            share += [float(loads[j]) / parts] * parts
        at = np.array(stops)
        size = len(stops)
        trip = routing.VrpProblem(
            km[np.ix_(at, at)] * c.km_cost, km[np.ix_(at, at)] / 60, np.array(share),
            np.array([[0.0, 1000.0]] * size), np.where(np.arange(size) > 0, 0.4, 0.0),
        )  # fmt: skip
        best = routing.solve_ortools(trip, 3.0)
        out.simple_route_cost = routing.solve_nearest(trip).cost
        out.routes = [[table.stores[stops[k]] for k in r] for r in best.routes]
        out.route_info = best.info
    return out


def write_sample(path: Path) -> Path:
    """Create a small example file that shows the right layout."""
    rng = np.random.default_rng(5)
    with path.open("w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["date", "store", "product", "demand", "x", "y"])
        start = date(2026, 1, 5).toordinal()
        spots = rng.uniform(0, 200, (12, 2)).round(1)
        size = rng.uniform(20, 120, 12)
        for d in range(120):
            for s in range(12):
                for k, product in enumerate(("Widgets", "Gizmos")):
                    mean = size[s] * (1 + 0.25 * (d % 7 >= 5)) * (1 - 0.4 * k)
                    out.writerow([date.fromordinal(start + d).isoformat(), f"Store {s + 1:02d}",
                                  product, int(rng.poisson(mean)), *spots[s]])  # fmt: skip
    return path
