"""Choosing warehouses when demand is uncertain: two-stage stochastic programming.

First you choose sites. Then one of several possible futures happens, and only then do you decide
who serves whom. A plan is judged by its average cost over all futures.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from ortools.linear_solver import pywraplp

from supplyline.solvers.facility import FacilityProblem
from supplyline.solvers.result import SolveInfo
from supplyline.types import FloatArray


@dataclass(slots=True)
class Scenario:
    """One possible future: demand in each city is multiplied by ``factor``."""

    name: str
    chance: float
    factor: FloatArray


@dataclass(slots=True)
class StochasticSolution:
    """The robust plan, and how it compares with planning for the average."""

    open_sites: list[int]
    expected_cost: float
    average_plan_sites: list[int]
    average_plan_cost: float  # what the 'plan for the average' sites really cost on average
    perfect_cost: float  # average cost if you could see the future
    info: SolveInfo

    @property
    def value_of_planning(self) -> float:
        """Dollars saved a year by planning for many futures (the VSS)."""
        return max(0.0, self.average_plan_cost - self.expected_cost)

    @property
    def value_of_knowing(self) -> float:
        """Most you should pay for a perfect forecast (the EVPI)."""
        return max(0.0, self.expected_cost - self.perfect_cost)


def _solve(
    problem: FacilityProblem,
    futures: list[Scenario],
    forced: list[int] | None,
    limit: float,
) -> tuple[list[int], float, float, bool]:
    """Solve the big model with one copy of the deliveries for each future."""
    solver = pywraplp.Solver.CreateSolver("SCIP")
    solver.SetTimeLimit(int(limit * 1000))
    sites = range(len(problem.sites)) if forced is None else forced
    y = {i: solver.BoolVar(f"y{i}") for i in sites}
    objective = [float(problem.fixed[i]) * y[i] for i in sites]
    constant = 0.0
    for i in sites:
        if forced is not None:
            solver.Add(y[i] == 1)
    for k, f in enumerate(futures):
        load: dict[int, list[Any]] = {i: [] for i in sites}
        for j, demand in enumerate(problem.demand):
            scale = float(f.factor[j])
            skip = float(problem.skip_cost[j]) * scale
            constant += f.chance * skip
            parts = []
            for i in sites:
                gain = float(problem.cost[i, j]) * scale - skip
                if gain >= 0:
                    continue
                # Second-stage deliveries may be split, so this part is a plain linear program.
                x = solver.NumVar(0, 1, f"x{k}_{i}_{j}")
                solver.Add(x <= y[i])
                parts.append(x)
                load[i].append(float(demand) * scale * x)
                objective.append(f.chance * gain * x)
            if parts:
                solver.Add(sum(parts) <= 1)
        for i in sites:
            if load[i]:
                solver.Add(sum(load[i]) <= float(problem.capacity[i]) * y[i])
    solver.Minimize(sum(objective) + constant)
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError("The solver found no plan in the time allowed.")
    chosen = [i for i in sites if y[i].solution_value() > 0.5]
    value, bound = solver.Objective().Value(), solver.Objective().BestBound()
    return chosen, float(value), float(bound), status == pywraplp.Solver.OPTIMAL


def solve_stochastic(
    problem: FacilityProblem, futures: list[Scenario], time_limit: float = 20.0
) -> StochasticSolution:
    """Find the sites with the lowest average cost over every future."""
    if abs(sum(f.chance for f in futures) - 1) > 1e-6:
        raise ValueError("The chances of all futures must add up to 1.")
    start = time.perf_counter()
    chosen, cost, bound, proven = _solve(problem, futures, None, time_limit)
    mean = np.asarray(sum(f.chance * f.factor for f in futures), dtype=np.float64)
    average = [Scenario("average", 1.0, mean)]
    simple, *_ = _solve(problem, average, None, time_limit / 2)
    _, simple_cost, *_ = _solve(problem, futures, simple, time_limit / 2)
    perfect = sum(
        f.chance * _solve(problem, [Scenario(f.name, 1.0, f.factor)], None, time_limit / 2)[1]
        for f in futures
    )
    if simple_cost < cost:  # only possible when time ran out
        chosen, cost = simple, simple_cost
    info = SolveInfo("Sites under uncertainty", "OR-Tools SCIP", cost, bound=bound, proven=proven)
    out = StochasticSolution(chosen, cost, simple, simple_cost, perfect, info)
    info.seconds = time.perf_counter() - start
    info.why = [
        f"It looked at {len(futures)} possible futures at once: "
        + ", ".join(f"{f.name} ({100 * f.chance:.0f}%)" for f in futures) + ".",
        f"Planning for the average future alone would cost ${out.value_of_planning:,.0f} more a "
        "year. That difference is called the value of the stochastic solution.",
        f"A crystal ball would save another ${out.value_of_knowing:,.0f} a year, so never pay more "
        "than that for a better forecast.",
    ]  # fmt: skip
    return out


def demand_futures(seed: int, n: int, spread: float = 0.35) -> list[Scenario]:
    """Four futures: business as usual, boom, slump, and a shift toward some towns."""
    rng = np.random.default_rng([seed, 77])
    shift = np.exp(rng.normal(0, spread, n))
    return [
        Scenario("business as usual", 0.4, np.ones(n)),
        Scenario("boom", 0.2, np.full(n, 1 + spread * 1.2)),
        Scenario("slump", 0.2, np.full(n, 1 - spread)),
        Scenario("people move around", 0.2, shift / shift.mean()),
    ]
