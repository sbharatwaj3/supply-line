"""Truck routes: nearest neighbour, 2-opt and Google OR-Tools, all on the same problem.

This is the capacitated vehicle routing problem with time windows (CVRPTW). Node 0 is the
warehouse. Costs are dollars, times are hours and demand is a fraction of a truck.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from scipy.sparse.csgraph import floyd_warshall, minimum_spanning_tree

from supplyline.solvers.result import SolveInfo
from supplyline.types import FloatArray

Routes = list[list[int]]
_EPS = 1e-6


@dataclass(slots=True)
class VrpProblem:
    """One day of deliveries from one warehouse."""

    cost: FloatArray  # dollars from node to node
    hours: FloatArray
    demand: FloatArray  # share of a truck; node 0 is 0
    windows: FloatArray  # earliest and latest arrival per node
    service: FloatArray  # hours to unload
    start: float = 8.0
    truck_cost: float = 95.0  # dollars for using one more truck
    capacity: float = 1.0

    @property
    def n(self) -> int:
        """Number of nodes, counting the warehouse."""
        return len(self.demand)


@dataclass(slots=True)
class VrpSolution:
    """Routes (without the warehouse at each end) and the report card."""

    routes: Routes
    cost: float
    info: SolveInfo


def route_cost(p: VrpProblem, route: list[int]) -> float:
    """Dollars for one truck driving one route and coming home."""
    path = [0, *route, 0]
    return p.truck_cost + float(sum(p.cost[a, b] for a, b in itertools.pairwise(path)))


def total_cost(p: VrpProblem, routes: Routes) -> float:
    """Dollars for all routes."""
    return sum(route_cost(p, r) for r in routes if r)


def route_ok(p: VrpProblem, route: list[int]) -> bool:
    """Check that one route fits the truck and meets every time window."""
    if sum(float(p.demand[k]) for k in route) > p.capacity + _EPS:
        return False
    clock, here = p.start, 0
    for k in route:
        clock = max(clock + float(p.hours[here, k]), float(p.windows[k, 0]))
        if clock > p.windows[k, 1] + _EPS:
            return False
        clock += float(p.service[k])
        here = k
    return True


def problems_with(p: VrpProblem, routes: Routes) -> list[str]:
    """List every broken rule, in plain words. An empty list means the plan is valid."""
    out = []
    seen = sorted(k for r in routes for k in r)
    if seen != list(range(1, p.n)):
        out.append("Every stop must be visited exactly once.")
    for n, r in enumerate(routes, start=1):
        if sum(float(p.demand[k]) for k in r) > p.capacity + _EPS:
            out.append(f"Route {n} is too full for one truck.")
        elif not route_ok(p, r):
            out.append(f"Route {n} reaches a store after it stops taking deliveries.")
    return out


def solve_nearest(p: VrpProblem) -> VrpSolution:
    """Rule of thumb: always drive to the closest store that still fits."""
    start = time.perf_counter()
    left = set(range(1, p.n))
    routes: Routes = []
    while left:
        route: list[int] = []
        here = 0
        while True:
            options = [k for k in left if route_ok(p, [*route, k])]
            if not options:
                break
            here = min(options, key=lambda k: (float(p.cost[here, k]), k))
            route.append(here)
            left.remove(here)
        if not route:
            bad = min(left)
            raise ValueError(f"Stop {bad} cannot be served even by its own truck.")
        routes.append(route)
    cost = total_cost(p, routes)
    info = SolveInfo("Truck routes", "Nearest neighbour", cost, "$ a run", lower_bound(p))
    info.seconds = time.perf_counter() - start
    info.why = ["Quick, but greedy: it often leaves far-away stores for a long, lonely last trip."]
    return VrpSolution(routes, cost, info)


def two_opt(p: VrpProblem, routes: Routes, moves: int = 4000) -> Routes:
    """Improve routes by flipping stretches and moving stops, until nothing helps."""
    routes = [list(r) for r in routes if r]
    for _ in range(moves):
        if not (_flip(p, routes) or _move(p, routes)):
            break
        routes = [r for r in routes if r]
    return routes


def _flip(p: VrpProblem, routes: Routes) -> bool:
    c = p.cost
    for r in routes:
        path = [0, *r, 0]
        for i in range(1, len(path) - 2):
            for j in range(i + 1, len(path) - 1):
                a, b, d, e = path[i - 1], path[i], path[j], path[j + 1]
                if c[a, d] + c[b, e] - c[a, b] - c[d, e] < -_EPS:
                    trial = r[: i - 1] + r[i - 1 : j][::-1] + r[j:]
                    if route_cost(p, trial) < route_cost(p, r) - _EPS and route_ok(p, trial):
                        r[:] = trial
                        return True
    return False


def _move(p: VrpProblem, routes: Routes) -> bool:
    """Move one stop to a better place, maybe on another truck."""
    c = p.cost
    loads = [sum(float(p.demand[k]) for k in r) for r in routes]
    for x, r in enumerate(routes):
        for i, k in enumerate(r):
            before = r[i - 1] if i else 0
            after = r[i + 1] if i + 1 < len(r) else 0
            saved = float(c[before, k] + c[k, after] - c[before, after])
            if len(r) == 1:
                saved += p.truck_cost
            rest = r[:i] + r[i + 1 :]
            for y, other in enumerate(routes):
                if y != x and loads[y] + float(p.demand[k]) > p.capacity + _EPS:
                    continue
                target = rest if y == x else other
                path = [0, *target, 0]
                for j in range(len(path) - 1):
                    added = float(c[path[j], k] + c[k, path[j + 1]] - c[path[j], path[j + 1]])
                    if added < saved - 1e-4:
                        trial = [*target[:j], k, *target[j:]]
                        if route_ok(p, trial) and (y == x or not rest or route_ok(p, rest)):
                            if y == x:
                                r[:] = trial
                            else:
                                other[:] = trial
                                r[:] = rest
                            return True
    return False


def solve_two_opt(p: VrpProblem, begin: Routes | None = None) -> VrpSolution:
    """Nearest neighbour followed by 2-opt style improvements."""
    start = time.perf_counter()
    first = begin if begin is not None else solve_nearest(p).routes
    routes = two_opt(p, first)
    cost = total_cost(p, routes)
    info = SolveInfo("Truck routes", "2-opt improvement", cost, "$ a run", lower_bound(p))
    info.seconds = time.perf_counter() - start
    info.why = ["It untangles crossing roads one swap at a time, and stops when no swap helps."]
    return VrpSolution(routes, cost, info)


def lower_bound(p: VrpProblem) -> float:
    """A cost that no plan can beat. It is quick to compute, so it is a cautious number."""
    if p.n <= 1:
        return 0.0
    c = np.asarray(floyd_warshall(p.cost), dtype=np.float64)
    trucks = max(1, math.ceil(float(p.demand.sum()) / p.capacity - 1e-6))
    # Bound 1: each truckload must travel out and back at least as far as its goods.
    radial = float(((c[0] + c[:, 0]) * p.demand).sum()) / p.capacity
    # Bound 2: dropping each truck's drive home leaves a tree that joins every stop.
    sym = np.minimum(c, c.T)
    tree = float(minimum_spanning_tree(np.triu(sym + 1e-9, 1)).sum())
    tree += trucks * float(c[1:, 0].min()) - 1e-9 * p.n
    return trucks * p.truck_cost + max(radial, tree)


def solve_ortools(
    p: VrpProblem,
    time_limit: float = 5.0,
    solution_limit: int | None = None,
    begin: Routes | None = None,
) -> VrpSolution:
    """Guided local search from Google OR-Tools, started from the 2-opt answer.

    With ``solution_limit`` the search stops after a fixed number of improvements instead of
    a fixed time, so the same input always gives the same routes on any computer.
    """
    start = time.perf_counter()
    seed = begin if begin is not None else solve_two_opt(p).routes
    best, best_cost = [list(r) for r in seed], total_cost(p, seed)
    if p.n > 2:
        vehicles = min(p.n - 1, len(seed) + 3)
        manager = pywrapcp.RoutingIndexManager(p.n, vehicles, 0)
        model = pywrapcp.RoutingModel(manager)
        # Whole numbers for the solver: cents, minutes and ten-thousandths of a truck.
        cost = np.rint(p.cost * 100).astype(np.int64).tolist()
        minutes = np.ceil(p.hours * 60 + p.service[:, None] * 60).astype(np.int64).tolist()
        load = np.ceil(p.demand * 10_000 - 1e-6).astype(np.int64).tolist()

        def arc(i: int, j: int) -> int:
            return int(cost[manager.IndexToNode(i)][manager.IndexToNode(j)])

        def clock(i: int, j: int) -> int:
            return int(minutes[manager.IndexToNode(i)][manager.IndexToNode(j)])

        def goods(i: int) -> int:
            return int(load[manager.IndexToNode(i)])

        model.SetArcCostEvaluatorOfAllVehicles(model.RegisterTransitCallback(arc))
        model.SetFixedCostOfAllVehicles(round(p.truck_cost * 100))
        model.AddDimensionWithVehicleCapacity(
            model.RegisterUnaryTransitCallback(goods), 0,
            [math.floor(p.capacity * 10_000)] * vehicles, True, "load",
        )  # fmt: skip
        horizon = int(max(float(p.windows[:, 1].max()), p.start) * 60) + 60 * 200
        model.AddDimension(model.RegisterTransitCallback(clock), horizon, horizon, False, "time")
        when = model.GetDimensionOrDie("time")
        for k in range(1, p.n):
            low = math.ceil(p.windows[k, 0] * 60)
            high = max(low, math.floor(p.windows[k, 1] * 60))
            when.CumulVar(manager.NodeToIndex(k)).SetRange(low, high)
        for v in range(vehicles):
            when.CumulVar(model.Start(v)).SetValue(math.ceil(p.start * 60))
        params = pywrapcp.DefaultRoutingSearchParameters()
        params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        params.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        )
        params.time_limit.FromMilliseconds(int(time_limit * 1000))
        if solution_limit is not None:
            params.solution_limit = solution_limit
        model.CloseModelWithParameters(params)
        hint = model.ReadAssignmentFromRoutes(best, True)
        answer = (
            model.SolveFromAssignmentWithParameters(hint, params)
            if hint is not None
            else model.SolveWithParameters(params)
        )
        if answer is not None:
            routes: Routes = []
            for v in range(vehicles):
                index, route = answer.Value(model.NextVar(model.Start(v))), []
                while not model.IsEnd(index):
                    route.append(int(manager.IndexToNode(index)))
                    index = answer.Value(model.NextVar(index))
                if route:
                    routes.append(route)
            if not problems_with(p, routes) and total_cost(p, routes) < best_cost - _EPS:
                best, best_cost = routes, total_cost(p, routes)
    info = SolveInfo("Truck routes", "OR-Tools guided local search", best_cost, "$ a run")
    info.bound, info.seconds = lower_bound(p), time.perf_counter() - start
    fullness = float(p.demand.sum()) / max(1, len(best)) / p.capacity
    info.why = [
        f"It uses {len(best)} trucks, on average {100 * fullness:.0f}% full.",
        "It tries thousands of swaps between trucks, and it accepts a small step back when that "
        "can lead to a better plan later. Simple rules cannot do that.",
        "Stores with short delivery hours are visited first so that nobody arrives to a shut door.",
    ]
    return VrpSolution(best, best_cost, info)
