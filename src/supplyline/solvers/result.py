"""What every solver reports: score, proof of quality, time taken and a plain-English why."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class SolveInfo:
    """The report card shown next to every solver answer."""

    tool: str
    engine: str
    objective: float
    unit: str = "$ a year"
    bound: float | None = None  # nothing can beat this number
    seconds: float = 0.0
    proven: bool = False
    maximize: bool = False
    why: list[str] = field(default_factory=list)

    @property
    def gap(self) -> float | None:
        """Most that could still be improved, as a fraction. None when it is not known."""
        if self.proven:
            return 0.0
        if self.bound is None or abs(self.objective) < 1e-9:
            return None
        return max(0.0, abs(self.objective - self.bound) / abs(self.objective))

    def gap_text(self) -> str:
        """Say the optimality gap in plain words."""
        gap = self.gap
        if gap is None:
            return "unknown"
        if gap < 1e-4:
            return "0% (proven best)"
        return f"at most {100 * gap:.1f}% from perfect"


def distance_from_best(yours: float, best: float, maximize: bool = False) -> float:
    """How much worse your choice is than the best one, as a fraction (0 means equal)."""
    if maximize:
        return max(0.0, (best - yours) / max(abs(best), 1e-9))
    return max(0.0, (yours - best) / max(abs(best), 1e-9))
