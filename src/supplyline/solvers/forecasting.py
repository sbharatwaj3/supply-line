"""Guessing tomorrow's demand from the past: four methods and a fair way to compare them.

Every method takes a history table (one row per day, one column per product) and returns the
next ``horizon`` days in the same layout.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from supplyline.types import DAYS_PER_YEAR, FloatArray, IntArray

SEASON = 7
Method = Callable[[FloatArray, int, int], FloatArray]

METHOD_NAMES = {
    "average": "Moving average",
    "smooth": "Exponential smoothing",
    "holt": "Holt-Winters",
    "boost": "Gradient boosting",
}
METHOD_HELP = {
    "average": "The plain average of the last 28 days. Steady, but slow to notice change.",
    "smooth": "An average that trusts recent days more than old ones.",
    "holt": "Follows the level, the trend and the weekly pattern all at once.",
    "boost": "Many tiny decision trees that each fix the mistakes of the ones before.",
}


def _table(history: FloatArray) -> FloatArray:
    data = np.asarray(history, dtype=np.float64)
    return data[:, None] if data.ndim == 1 else data


def moving_average(
    history: FloatArray, horizon: int, start_day: int = 0, window: int = 28
) -> FloatArray:
    """Predict the average of the last ``window`` days."""
    data = _table(history)
    return np.repeat(data[-window:].mean(axis=0)[None, :], horizon, axis=0)


def smoothing_level(data: FloatArray, alpha: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Run exponential smoothing for many alphas at once: final levels and squared errors."""
    level = np.repeat(data[: min(7, len(data))].mean(axis=0)[None, :], len(alpha), axis=0)
    error = np.zeros_like(level)
    a = alpha[:, None]
    for row in data:
        miss = row[None, :] - level
        error += miss**2
        level = level + a * miss
    return level, error


def exponential_smoothing(
    history: FloatArray, horizon: int, start_day: int = 0, alpha: float | None = None
) -> FloatArray:
    """Weighted average that favours recent days. Picks its own alpha unless you give one."""
    data = _table(history)
    alphas = np.array([alpha]) if alpha is not None else np.array([0.03, 0.06, 0.1, 0.2, 0.35, 0.5])
    level, error = smoothing_level(data, alphas)
    best = error.argmin(axis=0)
    pick = level[best, np.arange(data.shape[1])]
    return np.repeat(pick[None, :], horizon, axis=0)


def holt_winters(history: FloatArray, horizon: int, start_day: int = 0) -> FloatArray:
    """Level, trend and a repeating weekly pattern. The best of 24 settings is used per product."""
    data = _table(history)
    if len(data) < 2 * SEASON:
        return exponential_smoothing(data, horizon)
    data = data[-210:]
    grid = np.array(
        [(a, b, g) for a in (0.05, 0.15, 0.3, 0.5) for b in (0.0, 0.01, 0.05) for g in (0.05, 0.2)]
    )
    a, b, g = (grid[:, k][:, None] for k in range(3))
    weeks = len(data) // SEASON
    first = data[: min(weeks, 4) * SEASON].reshape(-1, SEASON, data.shape[1])
    base = first.mean(axis=(0, 1))
    pattern = first.mean(axis=0) - base
    shape = (len(grid), data.shape[1])
    level = np.broadcast_to(base, shape).copy()
    trend = np.zeros(shape)
    season = [np.broadcast_to(pattern[k], shape).copy() for k in range(SEASON)]
    error = np.zeros(shape)
    for t, row in enumerate(data):
        k = t % SEASON
        guess = level + trend + season[k]
        if t >= SEASON:
            error += (row - guess) ** 2
        old = level
        level = a * (row - season[k]) + (1 - a) * (level + trend)
        trend = b * (level - old) + (1 - b) * trend
        season[k] = g * (row - level) + (1 - g) * season[k]
    best = error.argmin(axis=0)
    cols = np.arange(data.shape[1])
    out = [
        level[best, cols]
        + min(h, 42) * trend[best, cols]
        + season[(len(data) + h - 1) % SEASON][best, cols]
        for h in range(1, horizon + 1)
    ]
    return np.asarray(np.maximum(0.0, np.array(out)), dtype=np.float64)


# --- gradient boosting -------------------------------------------------------------------------


class BoostedTrees:
    """A small gradient-boosted model: shallow trees added one at a time."""

    def __init__(
        self, rounds: int = 60, rate: float = 0.12, bins: int = 16, min_leaf: int = 8
    ) -> None:
        self.rounds, self.rate, self.bins, self.min_leaf = rounds, rate, bins, min_leaf
        self.base = 0.0
        self.edges: list[FloatArray] = []
        self.trees: list[tuple[int, int, list[tuple[int, int, float, float]]]] = []

    def _bin(self, x: FloatArray) -> IntArray:
        cols = [np.searchsorted(e, x[:, k], side="right") for k, e in enumerate(self.edges)]
        return np.stack(cols, axis=1).astype(np.int64)

    def _split(self, codes: IntArray, residual: FloatArray) -> tuple[int, int, float, float]:
        """Best single cut: feature, bin, and the average on each side."""
        n, features = codes.shape
        if n < 2 * self.min_leaf:
            mean = float(residual.mean()) if n else 0.0
            return 0, self.bins, mean, mean
        flat = (codes + np.arange(features) * self.bins).ravel()
        size = features * self.bins
        shape = (features, self.bins)
        count = np.bincount(flat, minlength=size).reshape(shape).cumsum(axis=1)
        total = np.bincount(flat, np.repeat(residual, features), size).reshape(shape).cumsum(axis=1)
        right_n, right = n - count, total[:, -1:] - total
        valid = (count >= self.min_leaf) & (right_n >= self.min_leaf)
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = np.where(valid, total**2 / count + right**2 / right_n, -np.inf)
        k = int(gain.argmax())
        f, b = divmod(k, self.bins)
        if not np.isfinite(gain[f, b]):
            mean = float(residual.mean())
            return 0, self.bins, mean, mean
        return f, b, float(total[f, b] / count[f, b]), float(right[f, b] / right_n[f, b])

    def fit(self, x: FloatArray, y: FloatArray) -> BoostedTrees:
        """Learn from examples."""
        cuts = np.linspace(0, 1, self.bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(x[:, k], cuts)) for k in range(x.shape[1])]
        codes = self._bin(x)
        self.base = float(y.mean())
        guess = np.full(len(y), self.base)
        self.trees = []
        for _ in range(self.rounds):
            residual = y - guess
            f, b, _, _ = self._split(codes, residual)
            left = codes[:, f] <= b
            leaves = [self._split(codes[side], residual[side]) for side in (left, ~left)]
            self.trees.append((f, b, leaves))
            guess += self.rate * self._tree(codes, self.trees[-1])
        return self

    @staticmethod
    def _tree(
        codes: IntArray, tree: tuple[int, int, list[tuple[int, int, float, float]]]
    ) -> FloatArray:
        f, b, leaves = tree
        sides = [np.where(codes[:, q] <= c, low, high) for q, c, low, high in leaves]
        return np.asarray(np.where(codes[:, f] <= b, sides[0], sides[1]), dtype=np.float64)

    def predict(self, x: FloatArray) -> FloatArray:
        """Predict new rows."""
        codes = self._bin(x)
        out = np.full(len(x), self.base)
        for tree in self.trees:
            out += self.rate * self._tree(codes, tree)
        return out


def _features(series: FloatArray, t: int, day: int) -> list[float]:
    """Clues for one day, scaled by the recent average so that growth does not confuse the model."""
    month = float(series[t - 28 : t].mean()) + 1e-9
    angle = 2 * np.pi * day / DAYS_PER_YEAR
    return [
        float(day % 7), float(np.sin(angle)), float(np.cos(angle)),
        float(series[t - 7]) / month, float(series[t - 14]) / month,
        float(series[t - 7 : t].mean()) / month, float(series[t - 3 : t].mean()) / month,
    ]  # fmt: skip


def gradient_boosting(history: FloatArray, horizon: int, start_day: int = 0) -> FloatArray:
    """Boosted trees on calendar and recent-sales clues. ``start_day`` is the day of row 0."""
    data = _table(history)
    n = len(data)
    if n < 60:
        return exponential_smoothing(data, horizon)
    out = np.zeros((horizon, data.shape[1]))
    for p in range(data.shape[1]):
        series = data[:, p]
        rows = range(28, n)
        x = np.array([_features(series, t, start_day + t) for t in rows])
        scale = np.array([series[t - 28 : t].mean() + 1e-9 for t in rows])
        model = BoostedTrees().fit(x, np.clip(series[28:] / scale, 0, 5))
        grown = np.concatenate([series, np.zeros(horizon)])
        for h in range(horizon):
            t = n + h
            ratio = float(model.predict(np.array([_features(grown, t, start_day + t)]))[0])
            grown[t] = max(0.0, ratio * float(grown[t - 28 : t].mean()))
        out[:, p] = grown[n:]
    return out


METHODS: dict[str, Method] = {
    "average": moving_average,
    "smooth": exponential_smoothing,
    "holt": holt_winters,
    "boost": gradient_boosting,
}


def forecast(method: str, history: FloatArray, horizon: int, start_day: int = 0) -> FloatArray:
    """Run a method by its short name."""
    return METHODS[method](history, horizon, start_day)


# --- scoring -----------------------------------------------------------------------------------


@dataclass(slots=True)
class Score:
    """How a method did on days it had not seen."""

    method: str
    mape: float  # average miss, as a fraction of real demand
    bias: float  # above 0 means it guesses too high
    mae: float
    rmse: float
    seconds: float


def mape(actual: FloatArray, guess: FloatArray) -> float:
    """Mean absolute percentage error. Days with no demand are left out."""
    ok = actual > 0
    if not ok.any():
        return 0.0
    return float(np.mean(np.abs(actual[ok] - guess[ok]) / actual[ok]))


def bias(actual: FloatArray, guess: FloatArray) -> float:
    """Average over- or under-guess, as a fraction of average demand."""
    return float((guess - actual).mean() / max(float(actual.mean()), 1e-9))


def backtest(
    history: FloatArray, method: str, horizon: int = 14, folds: int = 4, start_day: int = 0
) -> Score:
    """Pretend to stand in the past, forecast, and compare with what really happened."""
    data = _table(history)
    start = time.perf_counter()
    folds = min(folds, max(1, (len(data) - 35) // horizon))
    real, guess = [], []
    for k in range(folds, 0, -1):
        cut = len(data) - k * horizon
        if cut < 14:
            raise ValueError("The history is too short to test a forecast on.")
        real.append(data[cut : cut + horizon])
        guess.append(forecast(method, data[:cut], horizon, start_day))
    a, g = np.concatenate(real), np.concatenate(guess)
    return Score(
        method, mape(a, g), bias(a, g), float(np.abs(a - g).mean()),
        float(np.sqrt(((a - g) ** 2).mean())), time.perf_counter() - start,
    )  # fmt: skip


def compare(history: FloatArray, start_day: int = 0, horizon: int = 14) -> list[Score]:
    """Backtest every method on the same days, best first."""
    scores = [backtest(history, m, horizon, start_day=start_day) for m in METHODS]
    return sorted(scores, key=lambda s: s.mape)
