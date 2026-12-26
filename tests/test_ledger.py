"""The money book: both sides always match."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from supplyline.economy import ledger as L

money = st.integers(1, 10**9)


def funded(amount: int = 100_000_00) -> L.Ledger:
    book = L.Ledger()
    book.post({L.CASH: amount, L.CAPITAL: -amount}, L.FINANCING)
    return book


@given(st.lists(st.tuples(st.sampled_from(L.EXPENSES), money), max_size=30), money)
def test_book_always_balances(costs: list[tuple[str, int]], sales: int) -> None:
    book = funded()
    book.earn(L.SALES, sales)
    for account, amount in costs:
        book.spend(account, amount)
    assert sum(book.balance.values()) == 0
    statement = book.close_quarter(0)
    assert statement.balances()
    assert statement.profit == sales - sum(a for _, a in costs)
    assert statement.opening_cash + sum(statement.cash_flow.values()) == statement.balance[L.CASH]


@given(st.lists(money, min_size=1, max_size=6))
def test_quarters_add_up(sales: list[int]) -> None:
    book = funded()
    for q, amount in enumerate(sales):
        book.earn(L.SALES, amount)
        s = book.close_quarter(q)
        assert s.income[L.SALES] == amount
        assert s.balances()
    assert book.retained == sum(sales)
    assert [s.opening_cash for s in book.statements[1:]] == [
        s.balance[L.CASH] for s in book.statements[:-1]
    ]


def test_unbalanced_entry_is_refused() -> None:
    with pytest.raises(ValueError, match="Unbalanced"):
        L.Ledger().post({L.CASH: 5, L.SALES: -4})


def test_cash_goes_to_the_right_flow() -> None:
    book = funded(500)
    book.post({L.TRUCKS: 200, L.CASH: -200}, L.INVESTING)
    book.spend(L.LABOR, 50)
    assert book.flows == {L.OPERATING: -50, L.INVESTING: -200, L.FINANCING: 500}
    assert book.cash == 250


def test_buying_a_truck_does_not_change_net_worth() -> None:
    book = funded(500)
    book.post({L.TRUCKS: 200, L.CASH: -200}, L.INVESTING)
    assert book.equity == 500
    assert book.quarter_profit() == 0


def test_loan_is_not_income() -> None:
    book = funded(500)
    book.post({L.CASH: 300, L.LOANS: -300}, L.FINANCING)
    assert (book.loans, book.equity, book.quarter_profit()) == (300, 500, 0)


def test_round_trip() -> None:
    book = funded()
    book.earn(L.SALES, 700)
    book.close_quarter(0)
    assert L.Ledger.from_json(book.to_json()).to_json() == book.to_json()


@pytest.mark.parametrize(("dollars", "cents"), [(1, 100), (0.1, 10), (2.555, 256), (-3, -300)])
def test_cents(dollars: float, cents: int) -> None:
    assert abs(L.cents(dollars) - cents) <= 1


def test_more_debt_costs_more() -> None:
    rates = [L.loan_rate(debt, 1_000_000_00) for debt in (0, 500_000_00, 2_000_000_00)]
    assert rates == sorted(rates)
    assert rates[-1] > rates[0] > 0


def test_loan_limit_never_negative() -> None:
    assert L.loan_limit(-5_000_00) >= 0
    assert L.loan_limit(10_000_000_00) > L.loan_limit(1_000_000_00)


def test_interest_only_with_debt() -> None:
    book = funded()
    assert L.daily_interest(book) == 0
    book.post({L.CASH: 1_000_000_00, L.LOANS: -1_000_000_00}, L.FINANCING)
    assert L.daily_interest(book) > 0


def test_every_account_has_a_plain_name() -> None:
    assert set(L.ACCOUNTS) <= set(L.LABELS)
