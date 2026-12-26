"""Where saves, settings and exports live: always ``~/.supplyline``."""

from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    """Return the data folder, creating it if needed.

    ``SUPPLYLINE_HOME`` can point somewhere else; the tests use this so that they
    never touch a real player's saves.
    """
    override = os.environ.get("SUPPLYLINE_HOME")
    path = Path(override) if override else Path.home() / ".supplyline"
    path.mkdir(parents=True, exist_ok=True)
    return path


def database() -> Path:
    """Path of the SQLite file that holds saves, settings and scores."""
    return home() / "supplyline.db"


def exports() -> Path:
    """Folder for CSV and HTML reports."""
    path = home() / "exports"
    path.mkdir(parents=True, exist_ok=True)
    return path
