"""CSV and web reports, the player's own data, and the command line."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

from supplyline import __version__
from supplyline.cli import main
from supplyline.game import realdata
from supplyline.game.export import export_csv, export_html, quarter_statement
from tests.helpers import small_game


def test_csv_report_matches_the_books(tmp_path: Path) -> None:
    game = small_game()
    game.advance(95)
    path = export_csv(game, 0, tmp_path / "new" / "folder")
    rows = list(csv.reader(path.open(encoding="utf-8")))
    profit = next(float(r[2]) for r in rows if r[:2] == ["income statement", "Profit"])
    assert profit == pytest.approx(quarter_statement(game, 0).profit / 100)
    start = next(k for k, r in enumerate(rows) if r and r[0] == "day")
    assert len(rows) - start - 1 == 91


def test_running_quarter_can_be_exported(tmp_path: Path) -> None:
    game = small_game()
    game.advance(10)
    assert export_csv(game, 0, tmp_path).exists()
    assert export_html(game, 0, tmp_path).exists()


def test_web_report_works_offline(tmp_path: Path) -> None:
    game = small_game(rivals=["cheap", "fast"], company="<b>Tom & Co</b>")
    game.advance(91)
    page = export_html(game, 0, tmp_path).read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert not re.search(r"(src|href)=[\"']?https?:", page)
    assert "<b>Tom" not in page
    for word in ("Income statement", "Balance sheet", "Fill rate", "Market share"):
        assert word in page


def test_exports_go_to_the_home_folder(own_home: Path) -> None:
    game = small_game()
    game.advance(7)
    assert export_html(game, 0).parent == own_home / "exports"


# --- real data -------------------------------------------------------------------------------------


def test_sample_file_runs_through_every_tool(tmp_path: Path) -> None:
    table = realdata.load_csv(realdata.write_sample(tmp_path / "sample.csv"))
    assert len(table.stores) == 12
    assert table.demand.shape == (120, 12)
    report = realdata.analyse(table)
    assert len(report.scores) == 4
    assert report.next_week > 0
    assert len(report.rules) == 2
    assert report.sites
    assert report.route_info is not None
    assert report.route_info.objective <= report.simple_route_cost + 0.01
    assert (
        sorted(s for r in report.routes for s in r)
        == sorted(set(table.stores) - set(report.sites[:0]))
        or len({s for r in report.routes for s in r}) >= 11
    )


def rows(header: str, *lines: str, days: int = 40) -> str:
    body = [f"{d},A,5" for d in range(days)]
    return "\n".join([header, *body, *lines]) + "\n"


def test_smallest_useful_file(tmp_path: Path) -> None:
    path = tmp_path / "d.csv"
    path.write_text(rows("day,store,demand"))
    table = realdata.load_csv(path)
    assert table.products == ["everything"]
    assert table.places is None
    report = realdata.analyse(table)
    assert report.next_week == pytest.approx(35, rel=0.05)
    assert not report.routes


@pytest.mark.parametrize(
    ("text", "word"),
    [
        ("", "column"),
        ("day,demand\n1,2\n", "store"),
        ("day,store,demand\n", "no rows"),
        (rows("day,store,demand", "x,A,5"), "Line 42"),
        (rows("day,store,demand", "3,A,-5"), "below zero"),
        (rows("day,store,demand", "3,A,nan"), "not a number"),
        (rows("day,store,demand", "3,A"), "Line 42"),
        (rows("day,store,demand", days=10), "35 days"),
        (rows("day,store,demand", "9999999,A,5"), "typo"),
        ("date,store,demand\n31/12/2025,A,3\n", "2026-03-31"),
    ],
)
def test_bad_files_get_a_clear_message(tmp_path: Path, text: str, word: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(realdata.DataError, match=word):
        realdata.load_csv(path)


def test_missing_and_binary_files(tmp_path: Path) -> None:
    with pytest.raises(realdata.DataError, match="no file"):
        realdata.load_csv(tmp_path / "nope.csv")
    path = tmp_path / "x.csv"
    path.write_bytes(b"\xff\xfe\x00\x81")
    with pytest.raises(realdata.DataError):
        realdata.load_csv(path)


# --- command line -------------------------------------------------------------------------------------


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_self_check(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--check"]) == 0
    assert "Everything works" in capsys.readouterr().out


def test_needs_a_real_terminal(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "terminal" in capsys.readouterr().out


def test_no_network_code_in_the_game() -> None:
    root = Path(main.__code__.co_filename).parent
    bad = re.compile(r"^\s*(import|from) (requests|urllib|socket|http|httpx|aiohttp)\b", re.M)
    assert not [p for p in root.rglob("*.py") if bad.search(p.read_text(encoding="utf-8"))]
