"""Stock formulas against the textbook."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import norm

from supplyline.solvers import inventory as inv

pos = st.floats(1, 5000)


def item(**changes: float) -> inv.ItemData:
    base: dict[str, float] = {
        "mean": 100, "sigma": 30, "lead": 5, "lead_sd": 1, "order_cost": 200, "holding": 0.05,
        "margin": 8,
    }  # fmt: skip
    return inv.ItemData(**(base | changes))  # type: ignore[arg-type]


@given(pos, pos, st.floats(0.01, 50))
def test_eoq_matches_the_closed_form(demand: float, order: float, hold: float) -> None:
    assert inv.eoq(demand, order, hold) == pytest.approx(math.sqrt(2 * demand * order / hold))


@given(pos, pos, st.floats(0.01, 50), st.floats(0.05, 20))
def test_nothing_beats_eoq(demand: float, order: float, hold: float, factor: float) -> None:
    best = inv.eoq(demand, order, hold)
    low = inv.eoq_cost(best, demand, order, hold)
    assert low <= inv.eoq_cost(best * factor, demand, order, hold) + 1e-6 * low
    assert low == pytest.approx(math.sqrt(2 * demand * order * hold))


def test_eoq_textbook_example() -> None:
    assert inv.eoq(1000, 10, 0.5) == pytest.approx(200)


@pytest.mark.parametrize(
    ("service", "z"), [(0.5, 0), (0.9, 1.2816), (0.95, 1.6449), (0.99, 2.3263)]
)
def test_z_values(service: float, z: float) -> None:
    assert inv.z_for(service) == pytest.approx(z, abs=1e-3)


@given(st.floats(-5, 5))
def test_normal_curve(z: float) -> None:
    assert inv.normal_cdf(z) == pytest.approx(norm.cdf(z), abs=1e-9)
    assert inv.expected_short(z) == pytest.approx(norm.pdf(z) - z * norm.sf(z), abs=1e-9)


def test_safety_stock_example() -> None:
    assert inv.safety_stock(0.95, 100, 20, 4) == pytest.approx(1.6449 * 20 * 2, rel=1e-3)


def test_lead_time_sigma_combines_both_risks() -> None:
    assert inv.lead_time_sigma(10, 3, 4, 2) == pytest.approx(math.sqrt(4 * 9 + 100 * 4))


@given(st.floats(0.5, 0.98))
def test_more_service_needs_more_safety(service: float) -> None:
    assert inv.safety_stock(service + 0.01, 50, 9, 3) > inv.safety_stock(service, 50, 9, 3)


@given(st.floats(5, 900), st.floats(0.05, 0.6), st.floats(1, 12), st.floats(0.01, 1), st.data())
def test_best_rule_beats_other_rules(
    mean: float, spread: float, lead: float, hold: float, data: st.DataObject
) -> None:
    it = item(mean=mean, sigma=mean * spread, lead=lead, holding=hold)
    best = inv.best_rule(it)
    assert 0 <= best.s < best.S
    s = data.draw(st.floats(0, mean * lead * 3))
    q = data.draw(st.floats(1, mean * 60))
    assert best.info.objective <= inv.rule_cost(it, s, s + q) * 1.005 + 1


def test_forced_service_sets_the_reorder_level() -> None:
    it = item()
    rule = inv.best_rule(it, 0.95)
    assert rule.s == pytest.approx(500 + inv.safety_stock(0.95, 100, 30, 5, 1), abs=1)
    assert rule.service == pytest.approx(0.95, abs=0.01)


def test_without_luck_the_rule_is_eoq() -> None:
    rule = inv.best_rule(item(sigma=0.01, lead_sd=0.0))
    assert rule.q == pytest.approx(inv.eoq(100, 200, 0.05), rel=0.05)


def test_no_demand_needs_no_stock() -> None:
    rule = inv.best_rule(item(mean=0))
    assert (rule.s, rule.S) == (0, 0)


def test_short_life_means_small_orders() -> None:
    fresh = inv.ItemData(100, 30, 2, 0.5, 200, 0.05, 8, life=6, unit_cost=11)
    assert inv.best_rule(fresh).q < inv.best_rule(item(lead=2, lead_sd=0.5)).q


def test_base_stock_covers_the_wait_plus_one_day() -> None:
    assert inv.base_stock_level(item(sigma=0, lead_sd=0), 0.95) == 600


def test_newsvendor_textbook_example() -> None:
    q, ratio = inv.newsvendor(100, 20, 3, 10)
    assert ratio == pytest.approx(0.7)
    assert q == pytest.approx(100 + 20 * norm.ppf(0.7))


@given(st.floats(20, 500), st.floats(0.05, 0.4), st.floats(1, 9), st.floats(-0.5, 0.5))
def test_newsvendor_amount_is_the_best(mean: float, cv: float, cost: float, off: float) -> None:
    sigma = mean * cv
    q, _ = inv.newsvendor(mean, sigma, cost, 10)
    top = inv.newsvendor_profit(q, mean, sigma, cost, 10)
    assert top >= inv.newsvendor_profit(q * (1 + off), mean, sigma, cost, 10) - 1e-6 * abs(top)


@pytest.mark.parametrize(("cost", "price", "salvage"), [(10, 10, 0), (5, 4, 0), (3, 9, 3)])
def test_newsvendor_refuses_silly_prices(cost: float, price: float, salvage: float) -> None:
    with pytest.raises(ValueError):
        inv.newsvendor(100, 10, cost, price, salvage)


def test_newsvendor_profit_matches_simulation() -> None:
    demand = np.random.default_rng(1).normal(100, 20, 200_000)
    trial = (10 * np.minimum(demand, 110) - 4 * 110).mean()
    assert inv.newsvendor_profit(110, 100, 20, 4, 10) == pytest.approx(trial, rel=0.005)


def test_cost_curve_is_u_shaped() -> None:
    it = item()
    sizes, costs = inv.cost_curve(it, inv.best_rule(it).s)
    low = int(costs.argmin())
    assert 0 < low < len(sizes) - 1
    assert costs[0] > costs[low] < costs[-1]
