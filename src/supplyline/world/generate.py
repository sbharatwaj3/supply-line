"""Build a region from a seed. The same seed always gives the same region."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
from scipy.spatial import Delaunay, QhullError

from supplyline.types import STREAM_NAMES, STREAM_WORLD, FloatArray, make_rng
from supplyline.world.model import AIR, FERRY, RAIL, ROAD, City, Land, Link, Supplier, World
from supplyline.world.names import city_names
from supplyline.world.products import catalogue

MIN_CITIES, MAX_CITIES = 30, 80
WIDTH, HEIGHT = 1000.0, 560.0
Edge = tuple[int, int]

_SUPPLIERS = (
    ("Bramblegate Mills", (1, 2, 3), False),
    ("Tidewater Imports", (6, 7, 9, 11), True),
    ("Oakum & Daughters", (0, 4, 5), False),
    ("Farshore Cargo", (8, 9, 10, 11, 7), True),
    ("Pennywhistle Foods", (0, 1, 2, 10), False),
    ("Hollowell Household", (4, 5, 6, 8), False),
    ("Greenlace Growers", (3, 2, 10), False),
)


def _blob(
    rng: np.random.Generator, cx: float, cy: float, rx: float, ry: float, rough: float
) -> tuple[tuple[float, float], ...]:
    """Return a wobbly closed outline around a centre."""
    phases = rng.uniform(0, 2 * math.pi, 5)
    sizes = rng.uniform(0.2, 1.0, 5) * rough / np.arange(1, 6)
    points = []
    for k in range(72):
        t = 2 * math.pi * k / 72
        r = 1.0 + float(sum(sizes[j] * math.sin((j + 2) * t + phases[j]) for j in range(5)))
        points.append((round(cx + rx * r * math.cos(t), 2), round(cy + ry * r * math.sin(t), 2)))
    return tuple(points)


def _inside(x: float, y: float, outline: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting test: is the point inside the outline?"""
    hit = False
    j = len(outline) - 1
    for i, (xi, yi) in enumerate(outline):
        xj, yj = outline[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            hit = not hit
        j = i
    return hit


def _scatter(
    rng: np.random.Generator, outline: Sequence[tuple[float, float]], count: int, gap: float
) -> list[tuple[float, float]]:
    """Drop points inside an outline, keeping them apart when there is room."""
    xs, ys = [p[0] for p in outline], [p[1] for p in outline]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    points: list[tuple[float, float]] = []
    tries = 0
    while len(points) < count:
        tries += 1
        if tries % 60 == 0:
            gap *= 0.9
        x, y = float(rng.uniform(min(xs), max(xs))), float(rng.uniform(min(ys), max(ys)))
        # Test a slightly outward point so towns stay off the exact coastline.
        if not _inside(cx + (x - cx) * 1.05, cy + (y - cy) * 1.05, outline):
            continue
        if all(math.hypot(x - a, y - b) >= gap for a, b in points):
            points.append((round(x, 2), round(y, 2)))
    return points


def spanning_tree(points: Sequence[tuple[float, float]], ids: Sequence[int]) -> list[Edge]:
    """Shortest set of straight lines that joins all the given points (Prim's method)."""
    if len(ids) < 2:
        return []
    joined, rest, edges = [ids[0]], list(ids[1:]), []
    while rest:
        _, a, b = min((math.dist(points[i], points[j]), i, j) for i in joined for j in rest)
        edges.append((min(a, b), max(a, b)))
        joined.append(b)
        rest.remove(b)
    return edges


def _triangle_edges(points: Sequence[tuple[float, float]], ids: Sequence[int]) -> set[Edge]:
    if len(ids) < 4:
        return {(a, b) for a in ids for b in ids if a < b}
    try:
        tri = Delaunay(np.array([points[i] for i in ids]))
    except QhullError:
        return set(spanning_tree(points, ids))
    out: set[Edge] = set()
    for simplex in tri.simplices:
        s = sorted(ids[int(v)] for v in simplex)
        out |= {(s[0], s[1]), (s[0], s[2]), (s[1], s[2])}
    return out


def road_edges(
    rng: np.random.Generator, points: Sequence[tuple[float, float]], ids: Sequence[int]
) -> list[Edge]:
    """Choose roads for one landmass: connected, and no two roads cross.

    The roads are a Gabriel graph (a pair is joined when no other town lies inside the
    circle between them). That graph never crosses itself and always contains the
    shortest spanning tree, so removing some non-tree edges keeps both properties.
    """
    tree = set(spanning_tree(points, ids))
    keep = []
    for a, b in sorted(_triangle_edges(points, ids)):
        (ax, ay), (bx, by) = points[a], points[b]
        mx, my, r = (ax + bx) / 2, (ay + by) / 2, math.dist(points[a], points[b]) / 2
        gabriel = all(
            math.hypot(points[c][0] - mx, points[c][1] - my) >= r - 1e-9
            for c in ids
            if c not in (a, b)
        )
        if (a, b) in tree or (gabriel and rng.random() < 0.88):
            keep.append((a, b))
    return keep


def _spread_pick(
    candidates: Iterable[int], points: Sequence[tuple[float, float]], weight: FloatArray, count: int
) -> list[int]:
    """Greedily pick heavy points that are far from each other."""
    pool = list(candidates)
    chosen: list[int] = []
    while pool and len(chosen) < count:
        best = max(
            pool,
            key=lambda c: (
                float(weight[c]) ** 0.5
                * min((math.dist(points[c], points[o]) for o in chosen), default=1.0),
                -c,
            ),
        )
        chosen.append(best)
        pool.remove(best)
    return sorted(chosen)


def generate_world(seed: int, n_cities: int = 48) -> World:
    """Create the region for ``seed`` with ``n_cities`` towns (30 to 80)."""
    if not MIN_CITIES <= n_cities <= MAX_CITIES:
        raise ValueError(f"A region needs {MIN_CITIES} to {MAX_CITIES} cities, not {n_cities}.")
    rng = make_rng(seed, STREAM_WORLD, n_cities)

    # Land: one mainland, and a few islands along the edges.
    mainland = _blob(rng, 470.0, 275.0, 340.0, 200.0, 0.28)
    outlines = [mainland]
    n_islands = int(rng.integers(2, 5))
    corners = [(925.0, 80.0), (930.0, 470.0), (65.0, 500.0), (60.0, 60.0)]
    for k in rng.permutation(4)[:n_islands]:
        cx, cy = corners[int(k)]
        outlines.append(_blob(rng, cx, cy, 48.0, 42.0, 0.18))
    island_sizes = [int(rng.integers(1, 4)) for _ in range(n_islands)]
    main_count = n_cities - sum(island_sizes)

    points = _scatter(rng, mainland, main_count, 760.0 / math.sqrt(main_count) * 0.72)
    landmass = [0] * main_count
    for k, size in enumerate(island_sizes, start=1):
        points += _scatter(rng, outlines[k], size, 28.0)
        landmass += [k] * size

    # People: a few big cities and many small towns.
    ranks = rng.permutation(n_cities) + 1
    pop = np.round(1_900_000 / ranks**0.82 * rng.uniform(0.75, 1.3, n_cities) + 15_000, -2)
    for i, land in enumerate(landmass):
        if land:
            pop[i] = min(pop[i], 160_000 + 1000 * i)
    income = np.round(np.clip(rng.normal(1.0, 0.16, n_cities), 0.6, 1.5), 3)
    names = city_names(make_rng(seed, STREAM_NAMES, n_cities), n_cities)

    main_ids = list(range(main_count))
    coast_gap = np.array([min(math.dist(p, q) for q in outlines[0]) for p in points[:main_count]])
    coastal = [int(i) for i in np.argsort(coast_gap)[: max(8, main_count // 4)]]
    ports = set(_spread_pick(coastal, points, pop, 4))
    rail_hubs = set(_spread_pick(main_ids, points, pop, 4 + main_count // 14))
    airports = set(_spread_pick(main_ids, points, pop, 3))

    links: list[Link] = []
    members = [[i for i, g in enumerate(landmass) if g == k] for k in range(n_islands + 1)]
    for group in members:
        for a, b in road_edges(rng, points, group):
            km = math.dist(points[a], points[b]) * float(rng.uniform(1.08, 1.32))
            big = min(pop[a], pop[b]) > 180_000
            speed = float(rng.uniform(80, 95) if big else rng.uniform(55, 78))
            links.append(Link(a, b, ROAD, round(km, 1), round(km / speed, 3)))

    # Rail joins the hubs; ferries and planes reach the islands.
    hubs = sorted(rail_hubs)
    rails = set(spanning_tree(points, hubs))
    nearest = sorted((math.dist(points[a], points[b]), a, b) for a in hubs for b in hubs if a < b)
    rails |= {(a, b) for _, a, b in nearest[: len(hubs)]}
    for a, b in sorted(rails):
        km = math.dist(points[a], points[b]) * 1.12
        links.append(Link(a, b, RAIL, round(km, 1), round(km / 55 + 2, 3), 24, 20))
    air_only = {n_islands} if n_islands >= 3 else set()  # at most one island has no harbour
    for k in range(1, n_islands + 1):
        gate = max(members[k], key=lambda i: (pop[i], i))
        if k in air_only:
            airports.add(gate)
            targets = sorted(airports - {gate}, key=lambda i: math.dist(points[i], points[gate]))
            for t in [t for t in targets if landmass[t] == 0][:2]:
                km = math.dist(points[t], points[gate])
                links.append(Link(t, gate, AIR, round(km, 1), round(km / 480 + 1.5, 3), 12, 9))
        else:
            main_ports = [i for i in ports if landmass[i] == 0]
            ports.add(gate)
            main_ports.sort(key=lambda i: math.dist(points[i], points[gate]))
            for t in main_ports[:2]:
                km = math.dist(points[t], points[gate])
                offset = int(rng.integers(6, 11))
                links.append(Link(t, gate, FERRY, round(km, 1), round(km / 32 + 1, 3), 12, offset))
    main_air = sorted(a for a in airports if landmass[a] == 0)
    for i, a in enumerate(main_air):
        for b in main_air[i + 1 :]:
            km = math.dist(points[a], points[b])
            links.append(Link(a, b, AIR, round(km, 1), round(km / 480 + 1.5, 3), 12, 9))

    cities = []
    for i, (x, y) in enumerate(points):
        early = pop[i] > 400_000 and rng.random() < 0.6
        cities.append(
            City(
                id=i, name=names[i], x=x, y=y, population=int(pop[i]), income=float(income[i]),
                landmass=landmass[i], is_port=i in ports, is_rail=i in rail_hubs,
                is_airport=i in airports, window_open=6 if early else 7,
                window_close=13 if early else int(rng.integers(17, 21)),
                rent_index=round(float(0.75 + 0.35 * (pop[i] / 600_000) ** 0.4 * income[i]), 3),
            )
        )  # fmt: skip

    main_ports = sorted(i for i in ports if landmass[i] == 0)
    suppliers = []
    for s, (name, products, overseas) in enumerate(_SUPPLIERS):
        if overseas:
            home = main_ports[int(rng.integers(len(main_ports)))]
        else:
            home = int(rng.integers(main_count))
        low, high = (7.0, 12.0) if overseas else (1.5, 3.5)
        suppliers.append(
            Supplier(
                id=s, name=name, city=home, products=products,
                cost_index=round(float(rng.uniform(0.9, 0.97) if overseas
                                       else rng.uniform(0.96, 1.06)), 3),
                lead_mean=round(float(rng.uniform(low, high)), 2),
                lead_sd=round(float(rng.uniform(1.5, 3) if overseas else rng.uniform(0.4, 1.0)), 2),
                reliability=round(float(rng.uniform(0.992, 0.999)), 4), overseas=overseas,
            )
        )  # fmt: skip

    return World(
        seed=seed, width=WIDTH, height=HEIGHT, cities=tuple(cities), links=tuple(links),
        lands=tuple(Land(o) for o in outlines), products=catalogue(), suppliers=tuple(suppliers),
        population=pop.astype(np.float64), income=income.astype(np.float64),
    )  # fmt: skip
