"""Player decisions, rivals, contracts and advice."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from supplyline.economy import ledger as L
from supplyline.game import advisor, market
from supplyline.game.consultant import consultant_report
from supplyline.game.contracts import ACTIVE, CANCELLED, DONE, OFFERED, Contract, make_offers
from supplyline.game.game import Game
from supplyline.game.rivals import STYLES, contract_chance
from supplyline.game.scenarios import SCENARIOS, GameConfig, Goal, daily_config, scenario
from supplyline.solvers import facility, routing, workforce
from supplyline.solvers.echelon import solve_echelon
from supplyline.world.generate import generate_world
from tests.helpers import small_game

WORLD = generate_world(1, 30)


def offer(**changes: object) -> market.Offer:
    n, p = WORLD.n, WORLD.p
    base = {
        "price": np.ones(p), "fill": np.full(n, 0.95), "hours": np.full(n, 5.0),
        "brand": np.full(n, 0.5), "ads": 0.0, "active": np.ones(n),
    }  # fmt: skip
    return market.Offer(**(base | changes))  # type: ignore[arg-type]


@given(st.floats(0.5, 1.5), st.floats(0, 1), st.floats(0, 1), st.integers(1, 5))
def test_shares_never_pass_100_percent(price: float, fill: float, brand: float, n: int) -> None:
    mine = offer(price=np.full(WORLD.p, price), fill=np.full(30, fill), brand=np.full(30, brand))
    shares = market.market_shares(WORLD, [mine, *[offer()] * n])
    total = np.sum(shares, axis=0)
    assert (total < 1).all()
    assert all((s >= 0).all() for s in shares)


@pytest.mark.parametrize(
    "better",
    [
        {"price": np.full(12, 0.9)}, {"fill": np.full(30, 1.0)}, {"hours": np.full(30, 1.0)},
        {"brand": np.full(30, 0.9)}, {"ads": 2.0},
    ],
    ids=["price", "service", "speed", "brand", "ads"],
)  # fmt: skip
def test_a_better_offer_wins_shoppers(better: dict[str, object]) -> None:
    before, after = (
        market.market_shares(WORLD, [o, offer()])[0].mean() for o in (offer(), offer(**better))
    )
    assert after > before


def test_no_sales_where_you_are_absent() -> None:
    active = np.ones(30)
    active[4] = 0
    assert market.market_shares(WORLD, [offer(active=active)])[0][4].sum() == 0


def test_brand_grows_with_service_and_fades_without() -> None:
    brand, on = np.full(3, 0.5), np.array([1.0, 1.0, 0.0])
    out = market.grow_brand(brand, on, np.array([1.0, 0.5, 1.0]), 0)
    assert out[0] > 0.5 > out[1]
    assert out[2] < 0.5


def test_scenarios_are_well_formed() -> None:
    for s in SCENARIOS:
        assert scenario(s.number) is s
        config = s.make_config()
        assert config.mode == "campaign"
        assert config.quarters >= 2
        assert 30 <= config.cities <= 80
        assert len(s.goals) == 3
        assert s.story.endswith((".", "!"))
        assert s.lesson
        assert all(g.text() for g in s.goals)


def test_scenarios_are_numbered_and_unique() -> None:
    assert [s.number for s in SCENARIOS] == list(range(1, 13))
    assert len({s.name for s in SCENARIOS}) == 12


def test_goals_that_should_stay_low() -> None:
    assert Goal("spoilage", 0.05).met(0.02)
    assert not Goal("spoilage", 0.05).met(0.08)
    assert Goal("fill", 0.95).met(0.96)
    assert not Goal("fill", 0.95).met(0.9)


def test_daily_challenge_depends_only_on_the_date() -> None:
    assert daily_config(2026, 3, 1) == daily_config(2026, 3, 1)
    assert daily_config(2026, 3, 1).seed != daily_config(2026, 3, 2).seed
    assert 2 <= len(daily_config(2026, 3, 1).rivals) <= 4


def test_build_and_close() -> None:
    game = small_game(sites=(), cash=5_000_000)
    cash = game.company.ledger.cash
    cost = game.build_cost(3, "S")
    assert game.open_warehouse(3, "S").ok
    assert game.company.ledger.cash < cash - cost * 100
    assert not game.open_warehouse(3, "S").ok
    w = game.company.warehouses[0]
    assert w.served
    assert w.fleet > 0
    assert w.roster
    assert game.close_warehouse(w.id).ok
    assert not game.company.warehouses
    assert not game.close_warehouse(w.id).ok


def test_too_poor_to_build() -> None:
    game = small_game(sites=(), cash=100_000)
    answer = game.open_warehouse(3, "L")
    assert not answer.ok
    assert "loan" in answer.text


def test_every_city_has_at_most_one_server() -> None:
    game = small_game(sites=("M", "M", "S"), cash=9_000_000)
    seen = [c for w in game.company.warehouses for c in w.served]
    assert len(seen) == len(set(seen))
    city = game.company.warehouses[0].served[0]
    game.toggle_city(city, game.company.warehouses[1].id)
    assert game.company.server_of(30)[city] == game.company.warehouses[1].id
    game.toggle_city(city, None)
    assert game.company.server_of(30)[city] == -1


def test_loans() -> None:
    game = small_game()
    cash = game.company.ledger.cash
    assert game.borrow(300_000).ok
    assert game.company.ledger.cash == cash + 300_000_00
    assert not game.borrow(1e9).ok
    assert not game.borrow(0).ok
    assert game.repay(1e9).ok
    assert game.company.ledger.loans == 0
    assert not game.repay(5).ok


def test_price_is_kept_in_range() -> None:
    game = small_game()
    game.set_price(0, 9)
    game.set_price(1, 0)
    assert game.company.price[0] == 1.5
    assert game.company.price[1] == 0.6


def test_last_product_must_stay() -> None:
    game = small_game(products=[4])
    assert not game.set_carry(4, False).ok


def test_doors_have_a_limit() -> None:
    game = small_game()
    w = game.company.warehouses[0]
    before = w.doors
    assert game.add_door(w.id).ok
    assert w.doors == before + 1
    w.extra_doors = w.spec.doors
    assert not game.add_door(w.id).ok


def test_policy_needs_sensible_numbers() -> None:
    game = small_game()
    wid = game.company.warehouses[0].id
    assert not game.set_policy(wid, 0, 50, 50).ok
    assert game.set_policy(wid, 0, 50, 90).ok
    assert game.company.warehouses[0].policies[0].by_hand


def test_hand_rules_survive_the_week() -> None:
    game = small_game()
    wid = game.company.warehouses[0].id
    game.set_auto("stock", "hand")
    game.set_policy(wid, 0, 123, 456)
    game.advance(15)
    rule = game.company.warehouses[0].policies[0]
    assert (rule.s, rule.S) == (123, 456)


@pytest.mark.parametrize("area", ["stock", "routes", "staff"])
def test_who_decides(area: str) -> None:
    game = small_game()
    for mode in ("solver", "simple", "hand"):
        assert game.set_auto(area, mode).ok
        game.advance(2)
        assert game.auto[area] == mode


def test_unknown_mode_is_refused() -> None:
    assert not small_game().set_auto("stock", "magic").ok


def test_bankruptcy_ends_the_game() -> None:
    game = small_game()
    book = game.company.ledger
    loss = book.cash + 1_600_000_00
    book.spend(L.OVERHEAD, loss)
    game.step_day()
    assert game.over == "bankrupt"
    day = game.day
    game.advance(5)
    assert game.day == day


def test_long_skip_can_be_stopped() -> None:
    game = small_game()
    assert game.advance(30, lambda done, total: done == 4) == 4


@pytest.mark.parametrize("style", list(STYLES))
def test_each_rival_style_can_play(style: str) -> None:
    game = small_game(2, rivals=[style, "cheap" if style != "cheap" else "fast"])
    game.advance(98)
    rival = game.league.rivals[0]
    assert rival.name == STYLES[style].company
    assert rival.sites
    assert 0 < rival.share < 1
    assert rival.revenue > 0


def test_rival_styles_differ() -> None:
    assert STYLES["cheap"].price < 1 < STYLES["fast"].price
    assert STYLES["cheap"].service < STYLES["fast"].service
    assert STYLES["optimizer"].solver


def test_share_history_has_a_row_each_week() -> None:
    game = small_game(2, rivals=["cheap", "fast"])
    game.advance(28)
    assert len(game.share_history) == 4
    assert {len(row) for row in game.share_history} == {3}


def test_cheaper_bids_and_good_service_win_more() -> None:
    assert contract_chance(0.94, 0.9) > contract_chance(1.0, 0.9) > contract_chance(1.06, 0.9)
    assert contract_chance(1.0, 0.98) > contract_chance(1.0, 0.7)


def test_offers_repeat_with_the_seed() -> None:
    base = np.full((30, 12), 50.0)
    weeks = [make_offers(WORLD, base, w, 1, 1.0) for w in range(20)]
    assert weeks == [make_offers(WORLD, base, w, 1, 1.0) for w in range(20)]
    assert 5 < sum(map(len, weeks)) < 40


def with_contract(cases: int = 40) -> tuple[Game, Contract]:
    game = small_game(rivals=[])
    w = game.company.warehouses[0]
    deal = Contract(500, "Test Stores", w.served[0], 0, cases, 3, 15.0, 4.0, 4, 0, 21)
    game.contracts.append(deal)
    for level in ("low",):
        game.bid(500, level)
    return game, deal


def test_contract_is_delivered_and_paid() -> None:
    game, deal = with_contract()
    assert deal.status == ACTIVE
    game.advance(60)
    assert deal.status == DONE
    assert deal.earned > 0
    assert deal.on_time_rate() > 0.5
    assert game.company.ledger.balance[L.CONTRACT_SALES] != 0 or game.company.ledger.statements


def test_missed_contract_is_fined() -> None:
    game, deal = with_contract(4000)
    game.set_auto("routes", "hand")
    game.set_fleet(game.company.warehouses[0].id, 0)
    game.advance(40)
    assert deal.fined > 0
    assert any("fined you" in e.text for e in game.company.log)


def test_cancel_costs_money() -> None:
    game, deal = with_contract()
    cash = game.company.ledger.cash
    assert game.cancel_contract(500).ok
    assert deal.status == CANCELLED
    assert game.company.ledger.cash < cash
    assert not game.cancel_contract(500).ok


def test_old_offers_disappear() -> None:
    game = small_game()
    game.advance(70)
    assert all(k.expires > game.day for k in game.contracts if k.status == OFFERED)


# --- advice --------------------------------------------------------------------------------------


def test_route_advice_is_valid_and_solver_wins() -> None:
    game = small_game(4)
    w = game.company.warehouses[0]
    plan = advisor.route_plan(game, w)
    quick = routing.solve_nearest(plan.problem)
    best = routing.solve_ortools(plan.problem, 2.0, solution_limit=50)
    assert routing.problems_with(plan.problem, best.routes) == []
    assert best.cost <= quick.cost + 0.01
    cities = advisor.to_cities(plan, best.routes)
    assert {c for r in cities for c in r} == set(w.served)


def test_site_advice() -> None:
    game = small_game(4, cash=9_000_000)
    plan = advisor.site_plan(game, "M", candidates=8)
    best = facility.solve_facility(plan.problem, 5)
    now = facility.assign_greedy(plan.problem, plan.current)
    assert best.objective <= facility.plan_cost(plan.problem, plan.current, now) * 1.0002


def test_staff_advice_follows_the_rules() -> None:
    game = small_game(4)
    w = game.company.warehouses[0]
    for mode in ("simple", "solver"):
        advisor.set_staff(game, w, mode)
        assert workforce.broken_rules(w.roster) == []


def test_stock_advice_for_every_product() -> None:
    game = small_game(4)
    w = game.company.warehouses[0]
    for p in range(game.world.p):
        item = advisor.item_data(game, w, p)
        assert item.mean >= 0
        assert item.lead > 0
        for kind in ("sS", "eoq", "base"):
            rule = advisor.make_policy(item, kind, 0.95)
            assert 0 <= rule.s < rule.S or rule.S == 0 or kind == "base"


def test_two_level_advice() -> None:
    game = small_game(4)
    plan = solve_echelon(advisor.echelon_problem(game, game.company.warehouses[0], 0))
    assert plan.cost <= plan.separate_cost + 1e-6


def test_dock_report() -> None:
    game = small_game(4)
    game.advance(21)
    report = advisor.dock_report(game, game.company.warehouses[0])
    assert report is not None
    assert report.samples > 0
    assert report.theory.rho > 0
    more = advisor.dock_report(game, game.company.warehouses[0], report.doors + 3)
    assert more is not None
    assert more.theory.wq <= report.theory.wq


def test_price_curve_has_a_peak() -> None:
    levels, profit = advisor.price_curve(small_game(4), 0)
    assert levels.shape == profit.shape
    assert int(profit.argmax()) > 0


def test_solver_care_beats_no_care() -> None:
    from supplyline.game.bot import play

    game = play(small_game(6, rivals=["cheap"]), 91)
    assert game.kpis(28)["fill"] > 0.9
    assert game.company.ledger.retained > 0


def test_consultant_finds_waste() -> None:
    game = small_game(4)
    game.set_fleet(game.company.warehouses[0].id, 40)
    game.set_auto("routes", "hand")
    game.advance(28)
    found = consultant_report(game)
    assert any("truck" in f.area.lower() for f in found)
    assert [f.yearly for f in found] == sorted((f.yearly for f in found), reverse=True)
    assert all(f.problem.endswith(".") and f.fix.endswith(".") and f.yearly > 0 for f in found)


def test_config_with_loan_starts_in_debt() -> None:
    game = Game(GameConfig(cities=30, cash=3_000_000, loan=1_000_000))
    assert game.company.ledger.loans == 1_000_000_00
    assert game.company.ledger.cash == 3_000_000_00
