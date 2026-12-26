"""A computer player that lets the solvers decide. Used for demos, tests and hints."""

from __future__ import annotations

from supplyline.economy import ledger as L
from supplyline.game import advisor
from supplyline.game.contracts import OFFERED
from supplyline.game.game import AREAS, Game
from supplyline.solvers.facility import FacilitySolution, solve_facility
from supplyline.types import DAYS_PER_QUARTER


def recommend_sites(game: Game, size: str = "M", limit: float = 3.0) -> list[int]:
    """Cities where the solver wants warehouses, the most useful first."""
    plan = advisor.site_plan(game, size, candidates=14)
    answer: FacilitySolution = solve_facility(plan.problem, limit, good_enough=0.01)
    served = {i: float(plan.problem.skip_cost[answer.assign == i].sum()) for i in answer.open_sites}
    order = sorted(answer.open_sites, key=lambda i: -served[i])
    return [plan.problem.sites[i] for i in order]


def expand(game: Game) -> None:
    """Open the best missing warehouse if the money allows it."""
    have = {w.city for w in game.company.warehouses}
    size = "S" if sum(game.company.carry) <= 3 else "M"
    for city in recommend_sites(game, size):
        if city in have:
            continue
        for s in (size, "S"):
            price = game.build_cost(city, s)
            reserve = 1_100_000 if have else 500_000
            if game.company.ledger.cash / 100 > price + reserve:
                game.open_warehouse(city, s)
                have.add(city)
                break


def quarter_moves(game: Game) -> None:
    """Big decisions, once a quarter."""
    book = game.company.ledger
    left = (game.last_day - game.day) if game.last_day else 9999
    if left >= 2 * DAYS_PER_QUARTER or not game.company.warehouses:
        expand(game)
    if book.loans and book.cash > book.loans + 600_000_00:
        game.repay(book.loans / 100)


def play(game: Game, days: int | None = None) -> Game:
    """Play to the end (or for some days) with every area handed to a solver."""
    for area in AREAS:
        game.auto[area] = "solver"
    game.manage(everything=True)
    end = game.last_day if days is None else game.day + days
    while not game.over and game.day < end:
        if game.day % DAYS_PER_QUARTER == 0:
            quarter_moves(game)
        if game.day % 7 == 0:
            for k in [k for k in game.contracts if k.status == OFFERED]:
                item = game.world.products[k.product]
                near = min(
                    (float(game.nets.truck.hours[w.city, k.city]) for w in game.company.warehouses),
                    default=99.0,
                )
                if near < 14 and k.price > item.unit_cost * 1.15:
                    game.bid(k.id, "fair")
            cash = game.company.ledger.cash
            if cash < 150_000_00:
                room = L.loan_limit(game.company.ledger.equity) - game.company.ledger.loans
                game.borrow(max(0, min(room, 500_000_00)) / 100)
        game.step_day()
    return game
