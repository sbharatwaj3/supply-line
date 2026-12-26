"""Drawing with text: braille maps and line charts, sparklines and bars."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

from rich.text import Text

# Bit for each dot in a braille cell, by (row, column).
_DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))
_BLOCKS = "▁▂▃▄▅▆▇█"
_EIGHTHS = " ▏▎▍▌▋▊▉"


class Ink:
    """Colours that stay readable on the present theme's background."""

    def __init__(self, dark: bool = True) -> None:
        self.good = "#4fc98a" if dark else "#0b7a3e"
        self.warn = "#f0b429" if dark else "#9a6200"
        self.bad = "#ff6b6b" if dark else "#c02424"
        self.info = "#6fb6ff" if dark else "#1b64be"
        self.soft = "#8b97a5" if dark else "#5f6b78"
        self.faint = "#46525f" if dark else "#b4bdc6"
        self.coast = "#3f7f96" if dark else "#7fb0c2"
        self.truck = "#ffffff" if dark else "#111111"
        self.base = "#ffcf5c" if dark else "#a85d00"
        self.rival = "#d58cff" if dark else "#7a2fb0"
        self.series = (
            ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]
            if dark
            else ["#257de0", "#d9571a", "#008f73", "#a87400", "#c94a7f"]
        )

    def level(self, name: str) -> str:
        """Colour for an event level."""
        return {"good": self.good, "warn": self.warn, "bad": self.bad}.get(name, self.info)


def say(text: str, style: str = "") -> Text:
    """Text whose style ends where ``text`` ends, so that more can be added after it."""
    return Text().append(text, style)


def many(count: int, word: str) -> str:
    """A number with its noun: 1 truck, 2 trucks, 3 cities."""
    if count == 1:
        return f"1 {word}"
    return f"{count:,} {word[:-1] + 'ies' if word.endswith('ty') else word + 's'}"


class Canvas:
    """A grid of braille dots, two wide and four high per character, with one colour per cell."""

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = max(1, width), max(1, height)
        self.bits = [[0] * self.width for _ in range(self.height)]
        self.color = [[""] * self.width for _ in range(self.height)]
        self.glyph: list[list[str]] = [[""] * self.width for _ in range(self.height)]
        self.style = [[""] * self.width for _ in range(self.height)]

    def copy(self) -> Canvas:
        """Independent copy, used to draw moving things over a fixed background."""
        out = Canvas(self.width, self.height)
        out.bits = [r[:] for r in self.bits]
        out.color = [r[:] for r in self.color]
        out.glyph = [r[:] for r in self.glyph]
        out.style = [r[:] for r in self.style]
        return out

    def dot(self, x: float, y: float, color: str) -> None:
        """Set one dot. Coordinates are in dots, not characters."""
        px, py = int(x), int(y)
        cx, cy = px // 2, py // 4
        if 0 <= cx < self.width and 0 <= cy < self.height and px >= 0 and py >= 0:
            self.bits[cy][cx] |= _DOTS[py % 4][px % 2]
            self.color[cy][cx] = color

    def line(self, x0: float, y0: float, x1: float, y1: float, color: str, gap: int = 1) -> None:
        """Draw a straight line. ``gap`` above 1 leaves holes, for dashed lines."""
        steps = max(1, math.ceil(max(abs(x1 - x0), abs(y1 - y0))))
        for k in range(steps + 1):
            if gap == 1 or k % (gap * 2) < gap:
                self.dot(x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps, color)

    def put(self, cx: int, cy: int, text: str, style: str, force: bool = True) -> None:
        """Write characters over the dots."""
        for k, ch in enumerate(text):
            x = cx + k
            if 0 <= x < self.width and 0 <= cy < self.height and (force or not self.glyph[cy][x]):
                self.glyph[cy][x], self.style[cy][x] = ch, style

    def free(self, cx: int, cy: int, length: int) -> bool:
        """True when no characters were written there yet."""
        if cy < 0 or cy >= self.height or cx < 0 or cx + length > self.width:
            return False
        return not any(self.glyph[cy][cx : cx + length])

    def render(self) -> Text:
        """Turn the canvas into styled text."""
        out = Text(no_wrap=True, overflow="crop")
        for y in range(self.height):
            if y:
                out.append("\n")
            run, style = "", None
            for x in range(self.width):
                if self.glyph[y][x]:
                    ch, st = self.glyph[y][x], self.style[y][x]
                elif self.bits[y][x]:
                    ch, st = chr(0x2800 + self.bits[y][x]), self.color[y][x]
                else:
                    ch, st = " ", ""
                if st != style:
                    if run:
                        out.append(run, style or "")
                    run, style = "", st
                run += ch
            if run:
                out.append(run, style or "")
        return out


def sparkline(values: Sequence[float], width: int) -> str:
    """A tiny chart in one line of blocks."""
    data = shrink(values, width)
    if not data:
        return ""
    low, high = min(data), max(data)
    if high - low < 1e-12:
        return _BLOCKS[3] * len(data)
    return "".join(_BLOCKS[min(7, int(8 * (v - low) / (high - low)))] for v in data)


def shrink(values: Sequence[float], width: int) -> list[float]:
    """Average neighbours until there are at most ``width`` values."""
    n = len(values)
    if n <= width or width <= 0:
        return [float(v) for v in values]
    out = []
    for k in range(width):
        part = values[k * n // width : max(k * n // width + 1, (k + 1) * n // width)]
        out.append(float(sum(part)) / len(part))
    return out


def bar(value: float, top: float, width: int) -> str:
    """A smooth horizontal bar."""
    size = 0.0 if top <= 0 else max(0.0, min(1.0, value / top)) * width
    full = int(size)
    rest = _EIGHTHS[int((size - full) * 8)] if full < width else ""
    return ("█" * full + rest.strip()).ljust(width)


def short(value: float) -> str:
    """Compact number for chart axes."""
    size = abs(value)
    for limit, mark in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if size >= limit:
            return f"{value / limit:.1f}{mark}"
    return f"{value:.0f}" if size >= 10 or value == int(value) else f"{value:.2f}"


def money(value: float) -> str:
    """Compact dollars."""
    return ("-$" if value < 0 else "$") + short(abs(value))


def line_chart(
    series: Sequence[tuple[Sequence[float], str]],
    width: int,
    height: int,
    ink: Ink,
    marks: Sequence[tuple[float, str, str]] = (),
    zero: bool = False,
    xs: tuple[str, str] = ("", ""),
) -> Text:
    """Lines on one shared axis. ``marks`` are (position 0..1, label, colour) vertical lines."""
    values = [v for s, _ in series for v in s if math.isfinite(v)]
    if not values:
        return Text("Nothing to draw yet.", ink.soft)
    low, high = min(values), max(values)
    if zero:
        low = min(0.0, low)
    if high - low < 1e-9:
        high, low = high + 1, low - 1
    left = max(len(short(high)), len(short(low))) + 1
    w, h = max(8, width - left), max(3, height - 1)
    canvas = Canvas(w, h)
    for at, _, color in marks:
        x = round(at * (w * 2 - 1))
        canvas.line(x, 0, x, h * 4 - 1, color, gap=2)

    def y_of(v: float) -> float:
        return (h * 4 - 1) * (1 - (v - low) / (high - low))

    for data, color in series:
        n = len(data)
        spots = [
            (k * (w * 2 - 1) / max(1, n - 1), y_of(v))
            for k, v in enumerate(data)
            if math.isfinite(v)
        ]
        for (x0, y0), (x1, y1) in pairwise(spots):
            canvas.line(x0, y0, x1, y1, color)
        if n == 1:
            canvas.dot(*spots[0], color)
    for at, label, color in marks:
        spot = min(max(0, round(at * (w - 1)) - len(label) // 2), max(0, w - len(label)))
        level = next((r for r in range(h - 1) if canvas.free(spot, r, len(label))), 0)
        canvas.put(spot, level, label, f"bold {color}")
    rows = canvas.render().split("\n")
    out = Text(no_wrap=True, overflow="crop")
    for k, row in enumerate(rows):
        label = short(high) if k == 0 else short(low) if k == h - 1 else ""
        out.append(label.rjust(left - 1) + " ", ink.soft)
        out.append_text(row)
        out.append("\n")
    out.append(" " * left + xs[0] + xs[1].rjust(max(0, w - len(xs[0]))), ink.soft)
    return out


def bar_chart(rows: Sequence[tuple[str, float]], width: int, ink: Ink, unit: str = "$") -> Text:
    """Labelled horizontal bars in one colour, longest first or in the order given."""
    out = Text(no_wrap=True, overflow="crop")
    if not rows:
        return Text("Nothing to show yet.", ink.soft)
    label = min(28, max(len(r[0]) for r in rows), max(8, width - 16))
    room = max(4, width - label - 10)
    top = max(1e-9, *(abs(r[1]) for r in rows))
    for k, (name, value) in enumerate(rows):
        if k:
            out.append("\n")
        out.append(name[:label].ljust(label) + " ")
        out.append(bar(abs(value), top, room), ink.series[0])
        text = money(value) if unit == "$" else f"{value:,.1f}{unit}"
        out.append(" " + text)
    return out
