"""Who works when: weekly shift plans with CP-SAT and labour rules."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ortools.sat.python import cp_model

from supplyline.sim.engine import shift_pay
from supplyline.sim.state import OFF
from supplyline.solvers.result import SolveInfo

DAYS, SHIFTS = 7, 3
SHORT_PENALTY = 420.0  # dollars a week for each needed worker-shift that nobody covers
IDLE_PENALTY = 0.0


@dataclass(frozen=True, slots=True)
class LaborRules:
    """Rules every weekly plan must follow. The same plan repeats each week."""

    max_shifts: int = 5  # shifts per worker per week
    min_shifts: int = 3  # everyone hired gets at least this many
    max_run: int = 5  # most days in a row
    rest_after_night: bool = True  # no morning or evening shift right after a night shift

    def describe(self) -> list[str]:
        """The rules in plain English."""
        return [
            "One shift a day for each person.",
            f"Between {self.min_shifts} and {self.max_shifts} shifts a week.",
            f"No more than {self.max_run} days in a row.",
            "At least 11 hours of rest: after a night, the next day is off or another night, and "
            "nobody goes from an evening straight to a morning.",
        ]


@dataclass(slots=True)
class StaffPlan:
    """A weekly roster: one row per worker, one entry per weekday."""

    roster: list[list[int]]
    cost: float
    short: int
    info: SolveInfo = field(default_factory=lambda: SolveInfo("Staffing", "", 0.0))


def bad_pair(today: int, tomorrow: int) -> bool:
    """True when two shifts on consecutive days leave less than 11 hours of rest."""
    if today == OFF or tomorrow == OFF:
        return False
    return (today, tomorrow) in ((1, 0), (2, 0), (2, 1))


def broken_rules(roster: list[list[int]], rules: LaborRules | None = None) -> list[str]:
    """Every rule the roster breaks, in plain words."""
    rules = rules or LaborRules()
    out = []
    for k, row in enumerate(roster, start=1):
        count = sum(1 for s in row if s != OFF)
        if count > rules.max_shifts:
            out.append(f"Worker {k} has {count} shifts, but the limit is {rules.max_shifts}.")
        if count < rules.min_shifts:
            out.append(f"Worker {k} has {count} shifts and was promised {rules.min_shifts}.")
        run = longest = 0
        for s in row + row:  # the week repeats
            run = 0 if s == OFF else run + 1
            longest = max(longest, run)
        if min(longest, DAYS) > rules.max_run:
            out.append(f"Worker {k} works more than {rules.max_run} days in a row.")
        if any(bad_pair(row[d], row[(d + 1) % DAYS]) for d in range(DAYS)):
            out.append(f"Worker {k} does not get 11 hours of rest between two shifts.")
    return out


def coverage(roster: list[list[int]]) -> list[list[int]]:
    """Workers per weekday and shift."""
    table = [[0] * SHIFTS for _ in range(DAYS)]
    for row in roster:
        for d, s in enumerate(row):
            if s != OFF:
                table[d][s] += 1
    return table


def shortage(roster: list[list[int]], need: list[list[int]]) -> int:
    """Needed worker-shifts that nobody covers."""
    have = coverage(roster)
    return sum(max(0, need[d][s] - have[d][s]) for d in range(DAYS) for s in range(SHIFTS))


def weekly_cost(roster: list[list[int]]) -> float:
    """Wages for one week."""
    return sum(shift_pay(d, s) for row in roster for d, s in enumerate(row) if s != OFF)


def plan_score(roster: list[list[int]], need: list[list[int]]) -> float:
    """Wages plus the cost of leaving work undone. This is what the solver minimises."""
    return weekly_cost(roster) + SHORT_PENALTY * shortage(roster, need)


def simple_roster(need: list[list[int]]) -> StaffPlan:
    """Rule of thumb: hire until every shift is covered, five days on and two days off."""
    start = time.perf_counter()
    left = [row[:] for row in need]
    roster: list[list[int]] = []
    while True:
        options = []
        for s in range(SHIFTS):
            for off in range(DAYS):
                days = [d for d in range(DAYS) if d not in (off, (off + 1) % DAYS)]
                options.append((sum(left[d][s] > 0 for d in days), -s, -off, s, off))
        gain, _, _, s, off = max(options)
        if gain < 2:
            break
        row = [OFF if d in (off, (off + 1) % DAYS) else s for d in range(DAYS)]
        for d, shift in enumerate(row):
            if shift != OFF:
                left[d][shift] -= 1
        roster.append(row)
    if not roster:
        roster = [[0, 0, 0, 0, 0, OFF, OFF]]
    cost = plan_score(roster, need)
    info = SolveInfo("Staffing", "Five-on, two-off rule", cost, "$ a week")
    info.seconds = time.perf_counter() - start
    return StaffPlan(roster, cost, shortage(roster, need), info)


def solve_roster(
    need: list[list[int]],
    rules: LaborRules | None = None,
    time_limit: float = 5.0,
    deterministic: bool = False,
) -> StaffPlan:
    """Cheapest weekly roster that covers the need and follows every labour rule."""
    rules = rules or LaborRules()
    start = time.perf_counter()
    simple = simple_roster(need)
    total = sum(map(sum, need))
    workers = max(len(simple.roster), -(-total // max(1, rules.min_shifts)) if total < 12 else 0, 1)
    workers = min(workers + 2, 60)
    model = cp_model.CpModel()
    x = {
        (k, d, s): model.new_bool_var(f"x{k}_{d}_{s}")
        for k in range(workers) for d in range(DAYS) for s in range(SHIFTS)
    }  # fmt: skip
    hired = [model.new_bool_var(f"h{k}") for k in range(workers)]
    for k in range(workers):
        works = [sum(x[k, d, s] for s in range(SHIFTS)) for d in range(DAYS)]
        for d in range(DAYS):
            model.add(works[d] <= 1)
            for a, b in ((1, 0), (2, 0), (2, 1)):
                model.add_at_most_one(x[k, d, a], x[k, (d + 1) % DAYS, b])
            model.add(sum(works[(d + j) % DAYS] for j in range(rules.max_run + 1)) <= rules.max_run)
        model.add(sum(works) <= rules.max_shifts * hired[k])
        model.add(sum(works) >= rules.min_shifts * hired[k])
        if k:
            model.add(hired[k] <= hired[k - 1])
    missing = []
    for d in range(DAYS):
        for s in range(SHIFTS):
            if need[d][s] <= 0:
                continue
            gap = model.new_int_var(0, need[d][s], f"gap{d}_{s}")
            model.add(sum(x[k, d, s] for k in range(workers)) + gap >= need[d][s])
            missing.append(gap)
    pay = {(d, s): round(shift_pay(d, s) * 100) for d in range(DAYS) for s in range(SHIFTS)}
    model.minimize(
        sum(pay[d, s] * var for (_, d, s), var in x.items())
        + round(SHORT_PENALTY * 100) * sum(missing)
    )
    for (k, d, s), var in x.items():
        model.add_hint(var, k < len(simple.roster) and simple.roster[k][d] == s)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.random_seed = 7
    solver.parameters.relative_gap_limit = 0.002
    if deterministic:
        solver.parameters.num_workers = 1
        solver.parameters.max_deterministic_time = time_limit / 2
    else:
        solver.parameters.num_workers = 4
    status = solver.solve(model)
    plan = simple
    info = SolveInfo("Staffing", "OR-Tools CP-SAT", simple.cost, "$ a week")
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        roster = []
        for k in range(workers):
            row = [
                next((s for s in range(SHIFTS) if solver.boolean_value(x[k, d, s])), OFF)
                for d in range(DAYS)
            ]
            if any(s != OFF for s in row):
                roster.append(row)
        cost = plan_score(roster, need)
        info.bound = solver.best_objective_bound / 100
        info.proven = status == cp_model.OPTIMAL and cost <= info.bound * 1.0001 + 0.01
        if cost <= simple.cost + 1e-6 or broken_rules(simple.roster, rules):
            plan = StaffPlan(roster, cost, shortage(roster, need), info)
            info.objective = cost
    plan.info = info
    info.seconds = time.perf_counter() - start
    peak = max(max(row) for row in need)
    info.why = [
        f"{len(plan.roster)} people cover {total} needed worker-shifts. "
        f"The busiest shift needs {peak}.",
        "Night and weekend hours cost more, so it uses them only when the work demands it.",
        "Each person's days off are staggered so that quiet days have fewer people.",
    ]
    if plan.short:
        info.why.append(
            f"{plan.short} worker-shifts stay uncovered because hiring for them costs more than "
            "the delay."
        )
    return plan
