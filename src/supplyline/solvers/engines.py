"""Which solver engines are installed on this computer."""

from __future__ import annotations


def available() -> dict[str, bool]:
    """Check each engine. The game needs OR-Tools; CBC through PuLP is a spare."""
    out = {}
    try:
        from ortools.linear_solver import pywraplp

        out["OR-Tools SCIP (warehouse sites)"] = pywraplp.Solver.CreateSolver("SCIP") is not None
        from ortools.sat.python import cp_model

        out["OR-Tools CP-SAT (staffing)"] = cp_model.CpModel() is not None
        from ortools.constraint_solver import pywrapcp

        out["OR-Tools routing (trucks)"] = pywrapcp.RoutingIndexManager(2, 1, 0) is not None
    except ImportError:
        out["OR-Tools"] = False
    try:
        import pulp

        out["PuLP with CBC (optional spare)"] = bool(pulp.COIN_CMD(msg=False).available())
    except ImportError:
        out["PuLP with CBC (optional spare)"] = False
    return out
