"""Everything kept on disk: saved games, settings and the leaderboard, in one SQLite file."""

from __future__ import annotations

import json
import sqlite3
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from supplyline import paths
from supplyline.game.game import Game
from supplyline.saves.migrations import CURRENT, migrate
from supplyline.types import Json

AUTOSAVE = "auto"
SLOTS = ("1", "2", "3", "4", "5", "6")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS saves (
    slot TEXT PRIMARY KEY, title TEXT NOT NULL, label TEXT NOT NULL, cash INTEGER NOT NULL,
    saved_at TEXT NOT NULL, version INTEGER NOT NULL, payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS scores (
    id INTEGER PRIMARY KEY, board TEXT NOT NULL, name TEXT NOT NULL, score INTEGER NOT NULL,
    stars INTEGER NOT NULL, played_at TEXT NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class SaveInfo:
    """One line in the list of saved games."""

    slot: str
    title: str
    label: str
    cash: int
    saved_at: str


@dataclass(frozen=True, slots=True)
class ScoreRow:
    """One line on the leaderboard."""

    board: str
    name: str
    score: int
    stars: int
    played_at: str


class Store:
    """Reads and writes the player's data file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or paths.database()
        with self._open() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path)
        try:
            with db:  # commits on success, rolls back on error
                yield db
        finally:
            db.close()

    # --- games ---------------------------------------------------------------------------

    def save(self, game: Game, slot: str = AUTOSAVE) -> SaveInfo:
        """Write a game to a slot, replacing what was there."""
        payload = zlib.compress(json.dumps(game.to_json(), separators=(",", ":")).encode(), 4)
        facts = game.summary()
        when = datetime.now().isoformat(sep=" ", timespec="minutes")
        row = (slot, facts["title"], facts["label"], facts["cash"], when, CURRENT, payload)
        with self._open() as db:
            db.execute("INSERT OR REPLACE INTO saves VALUES (?, ?, ?, ?, ?, ?, ?)", row)
        return SaveInfo(slot, facts["title"], facts["label"], facts["cash"], when)

    def write_raw(self, slot: str, data: Json, version: int) -> None:
        """Store plain data in an older format. Used to test migrations."""
        payload = zlib.compress(json.dumps(data).encode())
        with self._open() as db:
            db.execute(
                "INSERT OR REPLACE INTO saves VALUES (?, 'Old save', '', 0, '', ?, ?)",
                (slot, version, payload),
            )

    def load(self, slot: str = AUTOSAVE) -> Game:
        """Read a game, converting older formats on the way."""
        with self._open() as db:
            row = db.execute(
                "SELECT version, payload FROM saves WHERE slot = ?", (slot,)
            ).fetchone()
        if row is None:
            raise KeyError(f"There is no saved game in slot {slot}.")
        data = json.loads(zlib.decompress(row[1]))
        return Game.from_json(migrate(data, int(row[0])))

    def saved_games(self) -> list[SaveInfo]:
        """All saved games, newest first."""
        with self._open() as db:
            rows = db.execute(
                "SELECT slot, title, label, cash, saved_at FROM saves ORDER BY saved_at DESC, slot"
            ).fetchall()
        return [SaveInfo(*r) for r in rows]

    def delete(self, slot: str) -> None:
        """Empty a slot."""
        with self._open() as db:
            db.execute("DELETE FROM saves WHERE slot = ?", (slot,))

    # --- settings --------------------------------------------------------------------------

    def get(self, key: str, default: str = "") -> str:
        """Read a setting."""
        with self._open() as db:
            row = db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else default

    def set(self, key: str, value: str) -> None:
        """Change a setting."""
        with self._open() as db:
            db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, value))

    # --- leaderboard -------------------------------------------------------------------------

    def add_score(self, board: str, name: str, score: int, stars: int) -> None:
        """Put a finished game on the leaderboard."""
        when = datetime.now().isoformat(sep=" ", timespec="minutes")
        with self._open() as db:
            db.execute(
                "INSERT INTO scores (board, name, score, stars, played_at) VALUES (?, ?, ?, ?, ?)",
                (board, name, score, stars, when),
            )

    def scores(self, board: str | None = None, limit: int = 10) -> list[ScoreRow]:
        """Best scores, highest first."""
        query = "SELECT board, name, score, stars, played_at FROM scores"
        args: tuple[object, ...] = ()
        if board is not None:
            query, args = query + " WHERE board = ?", (board,)
        with self._open() as db:
            rows = db.execute(
                query + " ORDER BY score DESC, played_at LIMIT ?", (*args, limit)
            ).fetchall()
        return [ScoreRow(*r) for r in rows]

    def best_stars(self) -> dict[int, int]:
        """Best star rating for each campaign scenario."""
        with self._open() as db:
            rows = db.execute(
                "SELECT board, MAX(stars) FROM scores WHERE board LIKE 'campaign-%' GROUP BY board"
            ).fetchall()
        return {int(str(b).split("-")[1]): int(s) for b, s in rows}


def board_for(game: Game) -> str:
    """Leaderboard name for a game."""
    c = game.config
    if c.mode == "campaign":
        return f"campaign-{c.scenario}"
    if c.mode == "daily":
        return f"daily-{c.seed}"
    return f"sandbox-{c.seed}"
