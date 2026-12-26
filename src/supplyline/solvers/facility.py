"""Where to put warehouses: the capacitated facility location problem.

Pick which sites to open and which open site serves each customer. A customer may also be left
out, which costs the profit you would have made there. Everything is in dollars a year.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from ortools.linear_solver import pywraplp

from supplyline.solvers.result import SolveInfo
from supplyline.types import FloatArray, IntArray

UNSERVED = -1


@dataclass(slots=True)
class FacilityProblem:
    """Input data. ``cost[i, j]`` is the yearly cost of serving customer j from site i."""

    sites: list[int]
    fixed: FloatArray
    capacity: FloatArray
    demand: FloatArray
    cost: FloatArray
    skip_cost: FloatArray  # yearly profit lost if customer j is not served

    def __post_init__(self) -> None:
        rows, cols = len(self.sites), len(self.demand)
        if self.cost.shape != (rows, cols) or len(self.fixed) != rows:
            raise ValueError("The facility problem's tables do not match in size.")


@dataclass(slots=True)
class FacilitySolution:
    """Which sites are open, who serves whom, and the report card."""

    open_sites: list[int]  # positions in problem.sites
    assign: IntArray  # position of the serving site for each customer, or -1
    objective: float
    info: SolveInfo


def plan_cost(problem: FacilityProblem, open_sites: list[int], assign: IntArray) -> float:
    """Yearly cost of a complete plan."""
    total = float(problem.fixed[open_sites].sum()) if open_sites else 0.0
    for j, i in enumerate(assign):
        total += float(problem.skip_cost[j] if i == UNSERVED else problem.cost[i, j])
    return total


def is_feasible(problem: FacilityProblem, open_sites: list[int], assign: IntArray) -> bool:
    """Every serving site is open and no site is overloaded."""
    used = [int(i) for i in assign if i != UNSERVED]
    if not set(used) <= set(open_sites):
        return False
    return all(
        problem.demand[assign == i].sum() <= problem.capacity[i] * (1 + 1e-6) for i in set(used)
    )


def assign_greedy(problem: FacilityProblem, open_sites: list[int]) -> IntArray:
    """Give each customer its cheapest open site with room, most urgent customers first."""
    n = len(problem.demand)
    out = np.full(n, UNSERVED, dtype=np.int64)
    if not open_sites:
        return out
    cost = problem.cost[open_sites]
    best = np.minimum(cost.min(axis=0), problem.skip_cost)
    options = np.vstack([cost, problem.skip_cost[None, :]])
    second = np.sort(options, axis=0)[1]
    room = {i: float(problem.capacity[i]) for i in open_sites}
    for j in np.argsort(best - second, kind="stable"):
        for k in np.argsort(cost[:, j], kind="stable"):
            i = open_sites[int(k)]
            if cost[k, j] >= problem.skip_cost[j]:
                break
            if room[i] >= problem.demand[j]:
                room[i] -= float(problem.demand[j])
                out[j] = i
                break
    return out


def solve_greedy(problem: FacilityProblem) -> FacilitySolution:
    """Rule of thumb: keep adding whichever site saves the most until nothing helps."""
    start = time.perf_counter()
    chosen: list[int] = []
    assign = assign_greedy(problem, chosen)
    best = plan_cost(problem, chosen, assign)
    while True:
        trials = []
        for i in range(len(problem.sites)):
            if i not in chosen:
                a = assign_greedy(problem, [*chosen, i])
                trials.append((plan_cost(problem, [*chosen, i], a), i, a))
        if not trials:
            break
        cost, i, a = min(trials, key=lambda t: t[:2])
        if cost >= best - 1e-9:
            break
        best, assign, chosen = cost, a, [*chosen, i]
    info = SolveInfo("Warehouse sites", "Greedy rule of thumb", best)
    info.seconds = time.perf_counter() - start
    return FacilitySolution(sorted(chosen), assign, best, info)


def _pairs(problem: FacilityProblem, sites: list[int]) -> list[tuple[int, int]]:
    """Site and customer pairs that could ever be worth using."""
    return [
        (i, j)
        for i in sites
        for j in range(len(problem.demand))
        if problem.cost[i, j] < problem.skip_cost[j] and problem.demand[j] <= problem.capacity[i]
    ]


def _solve_ortools(
    problem: FacilityProblem,
    forced: list[int] | None,
    limit: float,
    engine: str,
    good_enough: float,
) -> tuple[list[int], IntArray, float, bool] | None:
    solver = pywraplp.Solver.CreateSolver(engine)
    if solver is None:
        return None
    solver.SetTimeLimit(int(limit * 1000))
    settings = pywraplp.MPSolverParameters()
    settings.SetDoubleParam(pywraplp.MPSolverParameters.RELATIVE_MIP_GAP, good_enough)
    sites = forced if forced is not None else list(range(len(problem.sites)))
    pairs = _pairs(problem, sites)
    y = {i: solver.BoolVar(f"y{i}") for i in sites}
    x = {(i, j): solver.BoolVar(f"x{i}_{j}") for i, j in pairs}
    by_site: dict[int, list[int]] = {i: [] for i in sites}
    by_customer: dict[int, list[int]] = {}
    for i, j in pairs:
        by_site[i].append(j)
        by_customer.setdefault(j, []).append(i)
        solver.Add(x[i, j] <= y[i])
    for j, options in by_customer.items():
        solver.Add(sum(x[i, j] for i in options) <= 1)
    for i in sites:
        if forced is not None:
            solver.Add(y[i] == 1)
        load = sum(float(problem.demand[j]) * x[i, j] for j in by_site[i])
        solver.Add(load <= float(problem.capacity[i]) * y[i])
    base = float(problem.skip_cost.sum())
    saving = sum(
        float(problem.cost[i, j] - problem.skip_cost[j]) * var for (i, j), var in x.items()
    )
    solver.Minimize(sum(float(problem.fixed[i]) * y[i] for i in sites) + saving + base)
    status = solver.Solve(settings)
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return None
    chosen = [i for i in sites if y[i].solution_value() > 0.5]
    assign = np.full(len(problem.demand), UNSERVED, dtype=np.int64)
    for (i, j), var in x.items():
        if var.solution_value() > 0.5:
            assign[j] = i
    return (
        chosen,
        assign,
        float(solver.Objective().BestBound()),
        status == 0 and good_enough <= 1e-4,
    )


def _solve_pulp(
    problem: FacilityProblem, forced: list[int] | None, limit: float
) -> tuple[list[int], IntArray, float | None, bool] | None:
    """Same model written in PuLP and solved by CBC. Used when OR-Tools cannot help."""
    import pulp

    solver = pulp.COIN_CMD(msg=False, timeLimit=limit)
    if not solver.available():
        return None
    sites = forced if forced is not None else list(range(len(problem.sites)))
    pairs = _pairs(problem, sites)
    model = pulp.LpProblem("sites", pulp.LpMinimize)
    y = {i: model.add_variable(f"y{i}", cat="Binary") for i in sites}
    x = {(i, j): model.add_variable(f"x{i}_{j}", cat="Binary") for i, j in pairs}
    model += (
        pulp.lpSum(float(problem.fixed[i]) * y[i] for i in sites)
        + pulp.lpSum(float(problem.cost[k] - problem.skip_cost[k[1]]) * v for k, v in x.items())
        + float(problem.skip_cost.sum())
    )
    for i, j in pairs:
        model += x[i, j] <= y[i]
    for j in {j for _, j in pairs}:
        model += pulp.lpSum(x[i, k] for i, k in pairs if k == j) <= 1
    for i in sites:
        if forced is not None:
            model += y[i] == 1
        load = pulp.lpSum(float(problem.demand[j]) * x[k, j] for k, j in pairs if k == i)
        model += load <= float(problem.capacity[i]) * y[i]
    stats = model.solve(solver)
    if not stats.has_solution:
        return None
    chosen = [i for i in sites if (y[i].varValue or 0) > 0.5]
    assign = np.full(len(problem.demand), UNSERVED, dtype=np.int64)
    for (i, j), var in x.items():
        if (var.varValue or 0) > 0.5:
            assign[j] = i
    proven = stats.status_str.lower() == "optimal"
    return chosen, assign, None, proven


def solve_facility(
    problem: FacilityProblem,
    time_limit: float = 10.0,
    forced: list[int] | None = None,
    engine: str = "auto",
    good_enough: float = 1e-4,
) -> FacilitySolution:
    """Find the cheapest plan. ``forced`` fixes the open sites and only assigns customers.

    ``good_enough`` lets the search stop once it is provably within that fraction of the best.
    """
    start = time.perf_counter()
    if forced is None:
        backup = solve_greedy(problem)
    else:
        a = assign_greedy(problem, forced)
        cost = plan_cost(problem, forced, a)
        backup = FacilitySolution(list(forced), a, cost, SolveInfo("Warehouse sites", "", cost))
    found: tuple[list[int], IntArray, float | None, bool] | None = None
    used = ""
    if engine in ("auto", "ortools"):
        found, used = (
            _solve_ortools(problem, forced, time_limit, "SCIP", good_enough),
            "OR-Tools SCIP",
        )
    if found is None and engine in ("auto", "pulp"):
        found, used = _solve_pulp(problem, forced, time_limit), "PuLP with CBC"
    if found is None:
        found, used = (
            _solve_ortools(problem, forced, time_limit, "CBC", good_enough),
            "OR-Tools CBC",
        )
    info = SolveInfo("Warehouse sites", used, backup.objective)
    chosen, assign = backup.open_sites, backup.assign
    if found is not None:
        cost = plan_cost(problem, found[0], found[1])
        info.bound, info.proven = found[2], found[3]
        if cost <= backup.objective + 1e-6:
            chosen, assign, info.objective = found[0], found[1], cost
    else:
        info.engine = "Greedy rule of thumb (no solver answered in time)"
    info.seconds = time.perf_counter() - start
    if forced is None:
        info.why = explain_sites(problem, chosen, assign)
    return FacilitySolution(chosen, assign, info.objective, info)


def explain_sites(problem: FacilityProblem, chosen: list[int], assign: IntArray) -> list[str]:
    """Say why this number of sites is the sweet spot."""
    served = assign != UNSERVED
    fixed = float(problem.fixed[chosen].sum()) if chosen else 0.0
    moving = float(sum(problem.cost[i, j] for j, i in enumerate(assign) if i != UNSERVED))
    lines = [
        f"More warehouses cost more to run but sit closer to shoppers. This plan spends "
        f"${fixed:,.0f} a year on buildings and ${moving:,.0f} on moving goods.",
        f"It serves {int(served.sum())} of {len(assign)} cities. "
        "A city is skipped when driving there costs more than it earns.",
    ]
    if chosen:
        drops = []
        for i in chosen:
            rest = [k for k in chosen if k != i]
            drops.append((plan_cost(problem, rest, assign_greedy(problem, rest)), i))
        worst = min(drops)
        extra = worst[0] - plan_cost(problem, chosen, assign)
        lines.append(f"Closing even the least useful site would cost about ${extra:,.0f} more.")
    return lines
