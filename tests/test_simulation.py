"""The living company: goods and money never appear or vanish."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from supplyline.economy import ledger as L
from supplyline.game.game import Game, take_oldest
from supplyline.sim import state
from supplyline.sim.engine import KPI_KEYS, SALES_SHARE, roster_day_cost, trucks_for
from tests.helpers import small_game


def check(game: Game) -> None:
    """Laws that must hold at every midnight."""
    c = game.company
    assert (c.store >= 0).all()
    assert (c.pipeline >= 0).all()
    for w in c.warehouses:
        assert (w.stock >= 0).all()
        assert (w.on_order >= 0).all()
    for t in c.trips:
        assert all((d.load >= 0).all() for d in t.drops)
    assert sum(c.ledger.balance.values()) == 0
    # The book value of goods is exactly the goods we can count.
    assert c.ledger.balance[L.INVENTORY] == int((c.cases_owned() * game.sim.std_cost).sum())


moves = st.lists(
    st.tuples(
        st.sampled_from(
            ["price", "carry", "drop", "fleet", "ads", "auto", "build", "close", "policy", "serve",
             "loan", "repay", "bid", "door", "play"]
        ),
        st.integers(0, 10_000),
    ),
    min_size=4, max_size=12,
)  # fmt: skip


def do(game: Game, what: str, k: int) -> None:
    c, products = game.company, game.world.p
    wid = c.warehouses[k % len(c.warehouses)].id if c.warehouses else 99
    city = k % game.world.n
    if what == "price":
        game.set_price(k % products, 0.6 + (k % 90) / 100)
    elif what == "carry":
        game.set_carry(k % products, True)
    elif what == "drop":
        game.set_carry(k % products, False)
    elif what == "fleet":
        game.set_fleet(wid, k % 12)
    elif what == "ads":
        game.set_marketing(k % 5)
    elif what == "auto":
        game.set_auto(("stock", "routes", "staff")[k % 3], ("hand", "simple")[k % 2])
    elif what == "build":
        game.open_warehouse(city, "SML"[k % 3])
    elif what == "close":
        game.close_warehouse(wid)
    elif what == "policy":
        game.set_policy(wid, k % products, k % 700, k % 700 + 1 + k % 90)
    elif what == "serve":
        game.toggle_city(city, wid if k % 2 else None)
    elif what == "loan":
        game.borrow(float(k * 100))
    elif what == "repay":
        game.repay(float(k * 50))
    elif what == "door":
        game.add_door(wid)
    elif what == "bid" and game.contracts:
        game.bid(game.contracts[k % len(game.contracts)].id, ("low", "fair", "high")[k % 3])
    else:
        game.advance(1 + k % 9)


@settings(max_examples=12)
@given(st.integers(0, 50), moves)
def test_any_choices_keep_the_books_straight(seed: int, plan: list[tuple[str, int]]) -> None:
    game = small_game(seed)
    for what, k in plan:
        do(game, what, k)
        check(game)
    game.advance(5)
    check(game)


@pytest.mark.parametrize("seed", range(3))
def test_every_quarter_balances(seed: int) -> None:
    game = small_game(seed, ("M", "S"))
    game.borrow(400_000)
    game.advance(182)
    check(game)
    assert len(game.company.ledger.statements) == 2
    for s in game.company.ledger.statements:
        assert s.balances()
        assert s.opening_cash + sum(s.cash_flow.values()) == s.balance[L.CASH]
        assert s.revenue > 0


def test_same_choices_same_result() -> None:
    one, two = small_game(5), small_game(5)
    one.advance(40)
    two.advance(40)
    assert one.to_json() == two.to_json()


def test_hours_and_days_give_the_same_result() -> None:
    one, two = small_game(5), small_game(5)
    one.advance(4)
    for _ in range(4 * 24):
        two.step_hour()
    assert two.day == 4
    assert one.to_json() == two.to_json()


def test_decisions_wait_for_midnight() -> None:
    game = small_game()
    game.step_hour()
    assert game.mid_day
    assert not game.open_warehouse(1).ok
    assert not game.set_carry(0, False).ok
    game.step_day()
    assert not game.mid_day


def test_daily_numbers_are_kept_for_every_day() -> None:
    game = small_game()
    game.advance(10)
    assert set(game.company.daily) == set(KPI_KEYS)
    assert {len(v) for v in game.company.daily.values()} == {10}
    k = game.kpis(10)
    assert 0 <= k["fill"] <= 1
    assert 0 <= k["otif"] <= 1
    assert k["revenue"] > 0


def test_no_warehouse_no_sales_and_no_stars() -> None:
    game = Game(small_game().config)
    empty = Game(type(game.config)(mode="daily", cities=30))
    empty.advance(7)
    assert empty.kpis(7)["units"] == 0
    assert empty.metric("fill") == empty.metric("otif") == 0
    assert empty.metric("spoilage") == 1


def test_no_trucks_means_empty_shelves() -> None:
    good, bad = small_game(4), small_game(4)
    bad.set_auto("routes", "hand")
    bad.set_fleet(bad.company.warehouses[0].id, 0)
    good.advance(35)
    bad.advance(35)
    assert bad.kpis(14)["fill"] < good.kpis(14)["fill"] - 0.2
    assert any(e.kind == "stockout" for e in bad.company.log)


def test_every_event_is_explained() -> None:
    game = small_game(2, shock_rate=2.0)
    game.advance(182)
    log = game.company.log
    assert len({e.kind for e in log}) >= 4
    for e in log:
        assert e.text[0].isupper() or e.text[0].isdigit()
        assert e.text.endswith((".", "!"))
    for e in log:
        if e.kind in ("late", "stockout"):
            assert "because" in e.text


def test_perishable_goods_spoil() -> None:
    game = small_game(3, products=[1, 3])
    game.set_auto("stock", "hand")
    w = game.company.warehouses[0]
    for p in (1, 3):
        game.set_policy(w.id, p, 40_000, 60_000)
    game.advance(45)
    assert game.company.ledger.balance[L.SPOILAGE] > 0
    assert game.metric("spoilage") > 0


def test_orders_arrive_after_the_wait() -> None:
    game = small_game()
    game.advance(3)
    assert game.company.inbound
    for i in game.company.inbound:
        assert i.expected > i.created


def test_goods_use_the_dock() -> None:
    game = small_game()
    game.advance(14)
    w = game.company.warehouses[0]
    stats = game.company.docks[w.id]
    assert len(stats.waits) > 10
    assert min(stats.waits) >= 0
    assert min(stats.services) > 0


def test_oldest_goods_leave_first() -> None:
    stock = np.array([[5, 3, 2]])
    taken = take_oldest(stock, np.array([4]))
    assert taken.tolist() == [[0, 2, 2]]
    assert stock.tolist() == [[5, 1, 0]]


@given(st.lists(st.integers(0, 50), min_size=4, max_size=4), st.integers(0, 300))
def test_taking_never_goes_below_zero(ages: list[int], want: int) -> None:
    stock = np.array([ages])
    taken = take_oldest(stock, np.array([want]))
    assert (stock >= 0).all()
    assert taken.sum() == min(want, sum(ages))
    assert (stock + taken).tolist() == [ages]


def test_shop_hours_add_up_to_a_day() -> None:
    assert SALES_SHARE[-1] == pytest.approx(1)
    assert (np.diff(SALES_SHARE) > 0).all()


def test_wages_by_weekday() -> None:
    roster = [[0, -1, -1, -1, -1, 0, -1]]
    assert roster_day_cost(roster, 0) == 8 * state.WAGE
    assert roster_day_cost(roster, 1) == 0
    assert roster_day_cost(roster, 5) == pytest.approx(8 * state.WAGE * state.WEEKEND_PREMIUM)


def test_trucks_for_more_volume() -> None:
    assert trucks_for(400, 8) >= trucks_for(100, 8) >= 1


def test_ferry_strike_is_felt() -> None:
    game = small_game(2, scripted=[["port strike", 5, 30, -1, 1.0, "The ports are shut."]])
    game.advance(8)
    assert any("ports are shut" in e.text for e in game.company.log)


def test_trucks_move_along_the_map() -> None:
    game = small_game()
    game.advance(3)
    seen = set()
    for _ in range(20):
        game.step_hour()
        for t in game.company.trips:
            x, y = game.sim.position(t)
            assert 0 <= x <= game.world.width
            assert 0 <= y <= game.world.height
            seen.add((round(x), round(y)))
    assert len(seen) > 10


def test_replay_keeps_one_picture_a_day() -> None:
    game = small_game()
    game.advance(20)
    assert len(game.sim.frames) == 20
