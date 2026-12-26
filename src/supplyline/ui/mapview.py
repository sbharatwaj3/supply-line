"""The region map: coast, roads, cities, warehouses and moving trucks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

from rich.text import Text
from textual.events import Click
from textual.message import Message
from textual.widget import Widget

from supplyline.game.game import Game
from supplyline.sim.state import QUEUED
from supplyline.types import FloatArray
from supplyline.ui.draw import Canvas, Ink
from supplyline.world.model import AIR, FERRY, RAIL, ROAD


@dataclass(slots=True)
class MapLayers:
    """What to draw on top of the land."""

    selected: int = -1
    ideas: list[int] = field(default_factory=list)  # sites a solver suggests
    routes: list[list[int]] = field(default_factory=list)  # city lists, warehouse at both ends
    highlight: int = -1  # which route to show brightest
    trucks: Sequence[tuple[float, float]] | None = None  # None means the live trucks
    health: Sequence[float] | None = None
    bases: Sequence[int] | None = None


class RegionMap(Widget):
    """A map you can click."""

    DEFAULT_CSS = "RegionMap { width: 1fr; height: 1fr; min-height: 8; }"

    class CityPicked(Message):
        """Sent when a city is clicked."""

        def __init__(self, city: int) -> None:
            super().__init__()
            self.city = city

    def __init__(self, game: Game, layers: MapLayers | None = None, id: str | None = None) -> None:
        super().__init__(id=id)
        self.game = game
        self.over = layers or MapLayers()
        self.frozen = False
        self._last: Text | None = None
        self._still: tuple[tuple[int, int, bool, int], Canvas] | None = None

    def spot(self, x: float, y: float) -> tuple[float, float]:
        """Kilometres to dots, keeping the region's shape and centring it."""
        world, w, h = self.game.world, self.size.width * 2, self.size.height * 4
        scale = min((w - 2) / world.width, (h - 2) / world.height)
        left = (w - world.width * scale) / 2
        top = (h - world.height * scale) / 2
        return left + x * scale, top + y * scale

    def _background(self, ink: Ink) -> Canvas:
        """Coast and links. Redrawn only when the size, theme or day changes."""
        dark = self.app.current_theme.dark
        key = (self.size.width, self.size.height, dark, self.game.day)
        if self._still is not None and self._still[0] == key:
            return self._still[1]
        canvas = Canvas(self.size.width, self.size.height)
        world = self.game.world
        for land in world.lands:
            ring = [self.spot(x, y) for x, y in land.outline]
            for here, there in zip(ring, ring[1:] + ring[:1], strict=True):
                canvas.line(*here, *there, ink.coast)
        for mode in (AIR, FERRY, RAIL, ROAD):
            for link in world.links:
                if link.mode != mode or (mode == AIR and not self._island_link(link.a, link.b)):
                    continue
                a, b = world.cities[link.a], world.cities[link.b]
                color, gap = ink.faint, 1
                if mode == ROAD:
                    jam = self.game.sim.congestion_between(link.a, link.b)
                    color = ink.bad if jam > 0.28 else ink.warn if jam > 0.17 else ink.faint
                elif mode == RAIL:
                    continue  # rail follows the roads closely and would clutter the map
                else:
                    color, gap = ink.info if mode == FERRY else ink.rival, 2
                canvas.line(*self.spot(a.x, a.y), *self.spot(b.x, b.y), color, gap)
        self._still = (key, canvas)
        return canvas

    def _island_link(self, a: int, b: int) -> bool:
        cities = self.game.world.cities
        return bool(cities[a].landmass or cities[b].landmass)

    def render(self) -> Text:
        """Draw the whole map. While a worker is changing the game, show the last picture."""
        if self.frozen and self._last is not None:
            return self._last
        self._last = self._draw()
        return self._last

    def _draw(self) -> Text:
        if self.size.width < 4 or self.size.height < 3:
            return Text("")
        ink = Ink(self.app.current_theme.dark)
        canvas = self._background(ink).copy()
        game, layers = self.game, self.over
        cities = game.world.cities
        for k, route in enumerate(layers.routes):
            color = ink.series[k % len(ink.series)] if layers.highlight in (-1, k) else ink.soft
            for a, b in pairwise(route):
                nodes = game.nets.truck.path(a, b)
                for u, v in pairwise(nodes):
                    canvas.line(
                        *self.spot(cities[u].x, cities[u].y),
                        *self.spot(cities[v].x, cities[v].y), color,
                    )  # fmt: skip
        health: Sequence[float] | FloatArray = (
            layers.health if layers.health is not None else game.sim.stock_health()
        )
        places = {}
        for c in cities:
            px, py = self.spot(c.x, c.y)
            places[c.id] = (int(px) // 2, int(py) // 4)
            level = float(health[c.id])
            glyph, color = (
                ("·", ink.soft) if level < 0
                else ("●", ink.good) if level > 0.66
                else ("◐", ink.warn) if level > 0.33
                else ("○", ink.bad)
            )  # fmt: skip
            canvas.put(*places[c.id], glyph, f"bold {color}")
        trucks = layers.trucks
        if trucks is None:
            trucks = [game.sim.position(t) for t in game.company.trips if t.stage != QUEUED]
        for x, y in trucks:
            px, py = self.spot(x, y)
            canvas.put(int(px) // 2, int(py) // 4, "▪", f"bold {ink.truck}", force=False)
        rivals = {s for r in game.league.rivals if not r.bust for s in r.sites}
        for s in rivals:
            canvas.put(*places[s], "▲", ink.rival)
        for s in layers.ideas:
            canvas.put(*places[s], "◆", f"bold {ink.info}")
        bases = layers.bases
        if bases is None:
            bases = [w.city for w in game.company.warehouses]
        for s in bases:
            canvas.put(*places[s], "■", f"bold {ink.base}")
        named = [layers.selected, *bases, *layers.ideas]
        named += [c.id for c in sorted(cities, key=lambda c: -c.population)[:7]]
        seen = set()
        for city in named:
            if city < 0 or city in seen:
                continue
            seen.add(city)
            cx, cy = places[city]
            name = cities[city].name
            chosen = city == layers.selected
            style = f"bold reverse {ink.base}" if chosen else ink.soft
            for x in (cx + 2, cx - len(name) - 1):
                if chosen or canvas.free(x, cy, len(name)):
                    if x < 0 or x + len(name) > canvas.width:
                        continue
                    canvas.put(x, cy, name, style)
                    break
        return canvas.render()

    def city_at(self, cx: int, cy: int) -> int:
        """City closest to a character position."""

        def far(city: int) -> float:
            c = self.game.world.cities[city]
            px, py = self.spot(c.x, c.y)
            return math.hypot(px / 2 - cx, (py / 4 - cy) * 2)

        return min(range(self.game.world.n), key=far)

    def on_click(self, event: Click) -> None:
        """Pick the nearest city."""
        self.post_message(self.CityPicked(self.city_at(event.x, event.y)))


def neighbour(game: Game, city: int, dx: int, dy: int) -> int:
    """Closest city in an arrow direction."""
    here = game.world.cities[city]
    best, score = city, math.inf
    for c in game.world.cities:
        ox, oy = c.x - here.x, c.y - here.y
        ahead = ox * dx + oy * dy
        side = abs(ox * dy) + abs(oy * dx)
        if c.id != city and ahead > 0 and ahead >= side * 0.6 and ahead + 1.5 * side < score:
            best, score = c.id, ahead + 1.5 * side
    return best


LEGEND = "■ yours  ▲ rival  ● full  ◐ low  ○ empty  · not served  ▪ truck"
