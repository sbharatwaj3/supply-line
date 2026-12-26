"""Shortest paths over the region's links, for trucks, rail freight and air freight."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from supplyline.types import FloatArray
from supplyline.world.model import AIR, FERRY, KM_COST, RAIL, ROAD, TRANSFER_COST, Link, World

TRUCK_NET = (ROAD, FERRY, AIR)
RAIL_NET = (ROAD, FERRY, RAIL, AIR)
EXPRESS_NET = (ROAD, FERRY, AIR)


@dataclass(frozen=True, slots=True)
class Segment:
    """Part of a journey that uses one kind of transport without stopping."""

    mode: str
    nodes: tuple[int, ...]  # every city passed, in order
    km: float
    hours: float
    link: Link | None  # set when the segment has a timetable


class Network:
    """All-pairs shortest paths, with the real path kept for maps and simulation."""

    def __init__(
        self,
        world: World,
        modes: tuple[str, ...],
        by_cost: bool = False,
        fly_anywhere: bool = False,
    ) -> None:
        self.world = world
        self.modes = modes
        n = world.n
        # Normally planes are only for islands without a harbour. Express freight may always fly.
        islands = {c.id for c in world.cities if c.landmass}
        best: dict[tuple[int, int], tuple[float, Link]] = {}
        for link in world.links:
            if link.mode not in modes:
                continue
            if link.mode == AIR and not fly_anywhere and not {link.a, link.b} & islands:
                continue
            weight = link.hours + link.headway / 2
            if by_cost:  # a day of waiting is worth about 90 dollars per truckload
                weight = link.km * KM_COST[link.mode] + TRANSFER_COST[link.mode] + 3.75 * weight
            for key in ((link.a, link.b), (link.b, link.a)):
                if key not in best or weight < best[key][0]:
                    best[key] = (weight, link)
        self._links = {k: v[1] for k, v in best.items()}
        rows = [k[0] for k in best]
        cols = [k[1] for k in best]
        graph = csr_matrix(([v[0] for v in best.values()], (rows, cols)), shape=(n, n))
        _, self._pred = dijkstra(graph, directed=True, return_predecessors=True)
        self._cache: dict[tuple[int, int], tuple[Segment, ...]] = {}
        self.km: FloatArray = np.zeros((n, n))
        self.hours: FloatArray = np.zeros((n, n))  # includes the average wait for departures
        self.cost: FloatArray = np.zeros((n, n))  # dollars per truckload, one way
        for i in range(n):
            self._fill_row(i)

    def _fill_row(self, i: int) -> None:
        """Walk outward from ``i`` so each city extends its parent's totals."""
        n = self.world.n
        done = {i}
        for j in range(n):
            stack = []
            node = j
            while node not in done:
                stack.append(node)
                node = int(self._pred[i, node])
                if node < 0:
                    raise ValueError("The network is not connected.")
            while stack:
                child = stack.pop()
                parent = int(self._pred[i, child])
                link = self._links[(parent, child)]
                self.km[i, child] = self.km[i, parent] + link.km
                self.hours[i, child] = self.hours[i, parent] + link.hours + link.headway / 2
                self.cost[i, child] = (
                    self.cost[i, parent] + link.km * KM_COST[link.mode] + TRANSFER_COST[link.mode]
                )
                done.add(child)

    def path(self, i: int, j: int) -> list[int]:
        """Cities on the best path from ``i`` to ``j``, both ends included."""
        out = [j]
        while out[-1] != i:
            out.append(int(self._pred[i, out[-1]]))
        return out[::-1]

    def segments(self, i: int, j: int) -> tuple[Segment, ...]:
        """Split a journey into road stretches and scheduled crossings."""
        if (i, j) in self._cache:
            return self._cache[(i, j)]
        nodes = self.path(i, j)
        out: list[Segment] = []
        for a, b in itertools.pairwise(nodes):
            link = self._links[(a, b)]
            if link.mode == ROAD and out and out[-1].mode == ROAD:
                last = out[-1]
                out[-1] = Segment(
                    ROAD, (*last.nodes, b), last.km + link.km, last.hours + link.hours, None
                )
            else:
                timed = link if link.headway else None
                out.append(Segment(link.mode, (a, b), link.km, link.hours, timed))
        result = tuple(out)
        self._cache[(i, j)] = result
        return result


class Networks:
    """The three ways freight can travel."""

    def __init__(self, world: World) -> None:
        self.truck = Network(world, TRUCK_NET)
        self.rail = Network(world, RAIL_NET, by_cost=True)
        self.air = Network(world, EXPRESS_NET, fly_anywhere=True)

    def by_mode(self, mode: str) -> Network:
        """Network used by an inbound shipping mode: road, rail or air."""
        return {"road": self.truck, "rail": self.rail, "air": self.air}[mode]
