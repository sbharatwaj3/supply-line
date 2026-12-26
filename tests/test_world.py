"""The made-up region: same seed, same world, and every city can be reached."""

from __future__ import annotations

import itertools
from collections import deque

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from supplyline.world.demand import DemandModel, Shock, storm_cities
from supplyline.world.generate import generate_world
from supplyline.world.model import AIR, FERRY, RAIL, ROAD, World
from supplyline.world.network import Networks
from supplyline.world.products import catalogue

seeds = st.integers(0, 1_000_000)
sizes = st.integers(30, 80)


def reached(world: World, modes: tuple[str, ...]) -> set[int]:
    near: dict[int, list[int]] = {}
    for link in world.links:
        if link.mode in modes:
            near.setdefault(link.a, []).append(link.b)
            near.setdefault(link.b, []).append(link.a)
    seen, queue = {0}, deque([0])
    while queue:
        for k in near.get(queue.popleft(), []):
            if k not in seen:
                seen.add(k)
                queue.append(k)
    return seen


def cross(world: World, one: tuple[int, int], two: tuple[int, int]) -> bool:
    def side(a: int, b: int, c: int) -> float:
        p, q, r = (world.cities[k] for k in (a, b, c))
        return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)

    (a, b), (c, d) = one, two
    if len({a, b, c, d}) < 4:
        return False
    return side(a, b, c) * side(a, b, d) < -1e-9 and side(c, d, a) * side(c, d, b) < -1e-9


@given(seeds, sizes)
def test_same_seed_same_world(seed: int, n: int) -> None:
    assert generate_world(seed, n).fingerprint() == generate_world(seed, n).fingerprint()


@given(seeds)
def test_other_seed_other_world(seed: int) -> None:
    assert generate_world(seed, 40).fingerprint() != generate_world(seed + 1, 40).fingerprint()


@given(seeds, sizes)
def test_every_city_is_reachable(seed: int, n: int) -> None:
    world = generate_world(seed, n)
    assert reached(world, (ROAD, RAIL, FERRY, AIR)) == set(range(n))


@given(seeds, sizes)
def test_each_landmass_is_joined_by_road(seed: int, n: int) -> None:
    world = generate_world(seed, n)
    main = {c.id for c in world.cities if c.landmass == world.cities[0].landmass}
    assert reached(world, (ROAD,)) == main


@given(seeds, sizes)
def test_roads_never_cross(seed: int, n: int) -> None:
    world = generate_world(seed, n)
    roads = [(k.a, k.b) for k in world.links if k.mode == ROAD]
    assert not any(cross(world, r, s) for i, r in enumerate(roads) for s in roads[:i])


@given(seeds, sizes)
def test_islands_need_a_boat_or_plane(seed: int, n: int) -> None:
    world = generate_world(seed, n)
    for link in world.links:
        if world.cities[link.a].landmass != world.cities[link.b].landmass:
            assert link.mode in (FERRY, AIR)


@pytest.mark.parametrize("n", [30, 48, 80])
def test_city_facts_make_sense(n: int) -> None:
    world = generate_world(11, n)
    assert world.n == n == len({c.name for c in world.cities})
    for c in world.cities:
        assert c.population > 0
        assert c.income > 0
        assert 0 <= c.window_open < c.window_close <= 24
        assert 0 <= c.x <= world.width
        assert 0 <= c.y <= world.height


@pytest.mark.parametrize("n", [29, 81, 0])
def test_wrong_city_count_is_refused(n: int) -> None:
    with pytest.raises(ValueError):
        generate_world(1, n)


@pytest.mark.parametrize("seed", range(6))
def test_region_has_ports_rail_and_islands(seed: int) -> None:
    world = generate_world(seed, 60)
    assert any(c.is_port for c in world.cities)
    assert sum(c.is_rail for c in world.cities) >= 2
    assert any(c.landmass != world.cities[0].landmass for c in world.cities)


@given(seeds)
def test_drive_times_obey_the_triangle_rule(seed: int) -> None:
    net = Networks(generate_world(seed, 30)).truck
    for i, j, k in [(0, 9, 20), (3, 14, 29), (5, 6, 7)]:
        assert net.hours[i, j] <= net.hours[i, k] + net.hours[k, j] + 1e-6
        assert net.hours[i, i] == 0


@pytest.mark.parametrize("mode", ["road", "rail", "air"])
def test_segments_join_up(mode: str) -> None:
    world = generate_world(4, 45)
    net = Networks(world).by_mode(mode)
    for goal in range(1, world.n, 5):
        path = net.path(0, goal)
        assert (path[0], path[-1]) == (0, goal)
        parts = net.segments(0, goal)
        assert parts[0].nodes[0] == 0
        assert parts[-1].nodes[-1] == goal
        for a, b in itertools.pairwise(parts):
            assert a.nodes[-1] == b.nodes[0]


def test_ferry_timetable() -> None:
    link = next(k for w in range(9) for k in generate_world(w, 60).links if k.headway)
    for hour in np.linspace(0, 60, 25):
        wait = link.wait_from(float(hour))
        assert 0 <= wait < link.headway
        assert (hour + wait - link.offset) % link.headway == pytest.approx(0, abs=1e-6) or (
            hour + wait - link.offset
        ) % link.headway == pytest.approx(link.headway, abs=1e-6)


def test_catalogue_is_varied() -> None:
    items = catalogue()
    assert len({p.name for p in items}) == len(items) == 12
    assert any(p.perishable for p in items)
    assert any(not p.perishable for p in items)
    assert len({p.elasticity for p in items}) > 3
    for p in items:
        assert p.price > p.unit_cost > 0
        assert p.weight_kg > 0
        assert p.volume_m3 > 0


def test_every_product_has_a_supplier() -> None:
    world = generate_world(8, 40)
    for p in range(world.p):
        assert world.suppliers_of(p)


@given(seeds, st.integers(0, 800))
def test_demand_repeats_and_is_never_negative(seed: int, day: int) -> None:
    world = generate_world(seed, 30)
    one, two = DemandModel(world).actual(day), DemandModel(world).actual(day)
    assert (one == two).all()
    assert (one >= 0).all()
    assert one.shape == (world.n, world.p)


def test_history_matches_single_days() -> None:
    model = DemandModel(generate_world(2, 30))
    whole = model.history(5, 9)
    assert whole.shape[0] == 4
    for k in range(4):
        assert (whole[k] == model.actual(5 + k).sum(axis=0)).all()


def test_weekends_sell_more_than_tuesdays() -> None:
    model = DemandModel(generate_world(2, 40), shock_rate=0)
    tuesdays = np.mean([model.expected(d, False).sum() for d in range(1, 364, 7)])
    saturdays = np.mean([model.expected(d, False).sum() for d in range(5, 364, 7)])
    assert saturdays > tuesdays * 1.2


def test_seasons_move_demand() -> None:
    model = DemandModel(generate_world(2, 40), shock_rate=0)
    year = np.array([model.season(d) for d in range(364)])
    assert (year.max(axis=0) / year.min(axis=0)).max() > 1.3


def test_viral_shock_lifts_one_product() -> None:
    world = generate_world(2, 30)
    shock = Shock("viral product", 10, 20, 3, 2.0, "wow")
    calm, wild = DemandModel(world, shock_rate=0), DemandModel(world, (shock,), 0)
    ratio = wild.expected(12).sum(axis=0) / calm.expected(12).sum(axis=0)
    assert ratio[3] > 1.5
    assert np.delete(ratio, 3) == pytest.approx(1)
    assert wild.expected(25) == pytest.approx(calm.expected(25))


def test_shock_dates() -> None:
    shock = Shock("storm", 10, 12, 0, 1.0, "")
    assert [shock.active(d) for d in (9, 10, 11, 12)][:3] == [False, True, True]


def test_storm_hits_its_own_city() -> None:
    world = generate_world(2, 30)
    assert 7 in storm_cities(world, Shock("storm", 0, 5, 7, 1.0, ""))


def test_no_surprises_when_switched_off() -> None:
    model = DemandModel(generate_world(2, 30), shock_rate=0)
    assert not any(model.shocks(d) for d in range(0, 364, 5))


def test_surprises_happen_in_a_normal_year() -> None:
    model = DemandModel(generate_world(2, 30))
    assert len({s.kind for d in range(728) for s in model.shocks(d)}) >= 3
