"""Shift plans follow every labour rule."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from supplyline.solvers import workforce as wf

OFF = -1
M, E, N = 0, 1, 2
needs = st.lists(
    st.tuples(st.integers(0, 4), st.integers(0, 3), st.integers(0, 2)).map(list),
    min_size=7, max_size=7,
)  # fmt: skip


@settings(max_examples=12)
@given(needs)
def test_solver_follows_every_rule(need: list[list[int]]) -> None:
    plan = wf.solve_roster(need, time_limit=1.0)
    assert wf.broken_rules(plan.roster) == []
    assert plan.short == wf.shortage(plan.roster, need)
    assert plan.cost == pytest.approx(wf.plan_score(plan.roster, need))


@settings(max_examples=12)
@given(needs)
def test_solver_never_worse_than_the_quick_rule(need: list[list[int]]) -> None:
    quick = wf.simple_roster(need)
    assert wf.broken_rules(quick.roster) == []
    best = wf.solve_roster(need, time_limit=1.0)
    assert wf.plan_score(best.roster, need) <= wf.plan_score(quick.roster, need) + 0.01


@pytest.mark.parametrize(
    ("week", "word"),
    [
        ([M, M, M, M, M, M, OFF], "limit"),
        ([M, M, OFF, OFF, OFF, OFF, OFF], "promised"),
        ([N, M, OFF, OFF, M, OFF, OFF], "rest"),
        ([N, E, OFF, OFF, M, OFF, OFF], "rest"),
        ([E, M, OFF, OFF, M, OFF, OFF], "rest"),
        ([M, OFF, M, OFF, OFF, OFF, N], "rest"),
        ([M, M, M, M, M, M, M], "in a row"),
    ],
)
def test_each_broken_rule_is_named(week: list[int], word: str) -> None:
    assert any(word in text for text in wf.broken_rules([week]))


@pytest.mark.parametrize(
    "week",
    [
        [M, M, M, M, M, OFF, OFF],
        [N, N, N, OFF, OFF, OFF, OFF],
        [M, E, N, OFF, M, OFF, OFF],
        [N, OFF, M, OFF, E, OFF, OFF],
    ],
)
def test_fair_weeks_are_allowed(week: list[int]) -> None:
    assert wf.broken_rules([week]) == []


def test_custom_rules() -> None:
    rules = wf.LaborRules(max_shifts=3, min_shifts=2)
    assert wf.broken_rules([[M, M, M, M, OFF, OFF, OFF]], rules)
    plan = wf.solve_roster([[1, 1, 0]] * 7, rules, 1.0)
    assert wf.broken_rules(plan.roster, rules) == []


def test_run_limit_wraps_around_the_week() -> None:
    rules = wf.LaborRules(max_run=3, max_shifts=5)
    assert any("row" in t for t in wf.broken_rules([[M, M, OFF, OFF, OFF, M, M]], rules))


def test_coverage_and_shortage_by_hand() -> None:
    roster = [[M, M, OFF, OFF, OFF, OFF, N], [M, OFF, OFF, OFF, OFF, OFF, N]]
    table = wf.coverage(roster)
    assert table[0] == [2, 0, 0]
    assert table[6] == [0, 0, 2]
    need = [[3, 0, 0]] + [[0, 0, 0]] * 5 + [[0, 0, 1]]
    assert wf.shortage(roster, need) == 1


def test_nights_and_weekends_cost_more() -> None:
    def pay(day: int, shift: int) -> float:
        week = [OFF] * 7
        week[day] = shift
        return wf.weekly_cost([week])

    assert pay(1, N) > pay(1, M)
    assert pay(6, M) > pay(1, M)
    assert pay(1, M) == pay(2, M) == 24 * 8


def test_nobody_needed_nobody_hired() -> None:
    assert wf.solve_roster([[0, 0, 0]] * 7).roster == []


def test_same_answer_when_deterministic() -> None:
    need = [[2, 1, 0]] * 7
    one, two = (wf.solve_roster(need, deterministic=True) for _ in range(2))
    assert one.roster == two.roster


def test_rules_are_described_in_words() -> None:
    assert len(wf.LaborRules().describe()) == 4
