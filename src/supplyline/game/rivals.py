"""Computer-run competitors. They follow a simpler model than you do, but the same market rules."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from supplyline import codec
from supplyline.game.market import Offer, grow_brand, market_shares
from supplyline.solvers.facility import FacilityProblem, solve_facility, solve_greedy
from supplyline.solvers.inventory import normal_cdf, z_for
from supplyline.types import STREAM_RIVALS, FloatArray, Json, make_rng
from supplyline.world.demand import DemandModel
from supplyline.world.model import World, truck_share
from supplyline.world.network import Networks


@dataclass(frozen=True, slots=True)
class Style:
    """A rival's personality."""

    key: str
    company: str
    motto: str
    price: float
    service: float
    max_sites: int
    reach_hours: float
    ads: float
    solver: bool = False


STYLES = {
    "cheap": Style("cheap", "Slowpoke Freight", "Cheap and slow", 0.93, 0.88, 3, 30.0, 0.0),
    "fast": Style("fast", "Zipline Express", "Fast and expensive", 1.09, 0.97, 7, 12.0, 2.0),
    "optimizer": Style("optimizer", "Simplex & Sons", "Lets the solvers decide everything",
                       1.0, 0.95, 8, 24.0, 1.0, solver=True),
    "copycat": Style("copycat", "Metoo Logistics", "Copies you, two percent cheaper",
                     0.98, 0.93, 6, 20.0, 1.0),
}  # fmt: skip

SITE_COST = 900_000.0  # yearly cost of one rival warehouse, all in
BUILD_COST = 850_000.0


@dataclass(slots=True)
class Rival:
    """One competitor's current state."""

    style: str
    cash: float
    sites: list[int]
    price: float
    service: float
    brand: FloatArray
    revenue: float = 0.0  # last week
    profit: float = 0.0  # last week
    total_profit: float = 0.0
    share: float = 0.0
    bust: bool = False
    news: list[str] = field(default_factory=list)

    @property
    def spec(self) -> Style:
        """Personality."""
        return STYLES[self.style]

    @property
    def name(self) -> str:
        """Company name."""
        return self.spec.company

    def to_json(self) -> Json:
        """Turn into plain data for saving."""
        out = {f: getattr(self, f) for f in self.__slots__ if f != "brand"}
        out["brand"] = codec.pack(self.brand)
        return out

    @classmethod
    def from_json(cls, data: Json) -> Rival:
        """Rebuild from saved data."""
        return cls(**{**data, "brand": codec.floats(data["brand"])})


class RivalLeague:
    """Runs every rival: a small update each week and big decisions each quarter."""

    def __init__(
        self, world: World, nets: Networks, demand: DemandModel, styles: list[str], cash: float
    ) -> None:
        self.world, self.nets, self.demand = world, nets, demand
        self.unit = truck_share(world.products)
        self.margin = np.array([p.price - p.unit_cost for p in world.products])
        self.list_price = np.array([p.price for p in world.products])
        self.rivals: list[Rival] = []
        for k, key in enumerate(styles):
            style = STYLES[key]
            rng = make_rng(world.seed, STREAM_RIVALS, k)
            big = np.argsort(-world.population)
            home = int(big[int(rng.integers(0, 6))])
            self.rivals.append(
                Rival(key, cash * 1.2, [home], style.price, style.service, np.full(world.n, 0.35))
            )

    def hours(self, rival: Rival) -> FloatArray:
        """Travel time to each city from the rival's nearest site."""
        if not rival.sites:
            return np.full(self.world.n, 999.0)
        return np.asarray(self.nets.truck.hours[rival.sites].min(axis=0), dtype=np.float64)

    def offer(self, rival: Rival) -> Offer:
        """What this rival offers shoppers now."""
        hours = self.hours(rival)
        active = (hours <= rival.spec.reach_hours).astype(np.float64) * (not rival.bust)
        return Offer(
            np.full(self.world.p, rival.price), np.full(self.world.n, rival.service), hours,
            rival.brand, rival.spec.ads, active,
        )  # fmt: skip

    def week(self, day: int, shares: list[FloatArray]) -> None:
        """Book one week of sales for each rival."""
        market = self.demand.expected(day) * 7
        region = float((market * self.list_price).sum())
        for rival, share in zip(self.rivals, shares, strict=True):
            if rival.bust:
                rival.share = rival.revenue = rival.profit = 0.0
                continue
            cases = market * share * rival.service
            rival.revenue = float((cases * self.list_price).sum()) * rival.price
            cost = float((cases * (self.list_price - self.margin)).sum())
            loads = cases @ self.unit
            nearest = self.nets.truck.cost[rival.sites].min(axis=0)
            driving = float((loads * nearest * 2 * 0.75).sum())
            stock = 0.0035 * cost * (0.6 + z_for(rival.service) / 1.6)
            fixed = (len(rival.sites) * SITE_COST + 900_000 + 300_000 * rival.spec.ads) / 52
            handling = float(cases.sum()) * 0.55
            rival.profit = rival.revenue - cost - driving - stock - fixed - handling
            rival.cash += rival.profit
            rival.total_profit += rival.profit
            rival.share = rival.revenue / region if region else 0.0
            offer = self.offer(rival)
            rival.brand = grow_brand(rival.brand, offer.active, offer.fill, offer.ads)
            if rival.cash < -1_500_000:
                rival.bust = True
                rival.news.append(f"{rival.name} ran out of money and closed its doors.")

    def quarter(self, day: int, player: Offer, player_sites: list[int]) -> list[str]:
        """Every rival makes its big decisions. Returns news lines."""
        for k, rival in enumerate(self.rivals):
            if rival.bust:
                continue
            others = [self.offer(r) for r in self.rivals if r is not rival] + [player]
            if rival.spec.solver:
                self._optimize(rival, day, others)
            else:
                self._follow_style(rival, k, day, player_sites)
        news = [line for r in self.rivals for line in r.news]
        for r in self.rivals:
            r.news.clear()
        return news

    def _open(self, rival: Rival, city: int) -> None:
        rival.sites.append(city)
        rival.cash -= BUILD_COST
        name = self.world.cities[city].name
        rival.news.append(f"{rival.name} opened a warehouse in {name}.")

    def _follow_style(self, rival: Rival, k: int, day: int, player_sites: list[int]) -> None:
        style = rival.spec
        if rival.style == "copycat":
            rival.price = 0.98
            wanted = [c for c in player_sites if c not in rival.sites]
        else:
            # Rule of thumb: go where the most people live that nobody of ours is close to.
            far = self.hours(rival) > style.reach_hours * 0.5
            order = np.argsort(-self.world.population * far)
            wanted = [int(c) for c in order[:3] if far[c] and self.world.cities[c].landmass == 0]
        if len(rival.sites) < style.max_sites and rival.cash > BUILD_COST * 2 and wanted:
            self._open(rival, wanted[0])
        elif rival.profit < 0 and len(rival.sites) > 1 and rival.cash < BUILD_COST:
            gone = rival.sites.pop()
            rival.news.append(f"{rival.name} closed its {self.world.cities[gone].name} warehouse.")
        rng = make_rng(self.world.seed, STREAM_RIVALS, k + 50, day)
        if rival.style != "copycat":
            rival.price = round(style.price * float(rng.uniform(0.985, 1.015)), 3)

    def _optimize(self, rival: Rival, day: int, others: list[Offer]) -> None:
        """Run the same solvers you have: service level, price, then warehouse sites."""
        # Service level from the newsvendor rule: profit missed against the cost of keeping stock.
        margin = float(self.margin.mean()) * rival.price
        rival.service = round(min(0.985, max(0.9, margin / (margin + 0.9))), 4)
        market = self.demand.expected(day + 45, include_surprises=False)
        best = (-np.inf, rival.price)
        for price in np.arange(0.90, 1.121, 0.02):
            rival.price = float(price)
            share = market_shares(self.world, [self.offer(rival), *others])[0]
            unit_profit = self.list_price * (price - 1) + self.margin
            best = max(best, (float((market * share * unit_profit).sum()), float(price)))
        rival.price = round(best[1], 3)
        share = market_shares(self.world, [self.offer(rival), *others])[0]
        typical = share[share.sum(axis=1) > 0].mean(axis=0) if share.any() else share[0] + 0.1
        cases = market * typical[None, :] * 364
        loads = cases @ self.unit
        lost = (cases * (self.margin + self.list_price * (rival.price - 1))[None, :]).sum(axis=1)
        order = np.argsort(-self.world.population)
        candidates = sorted({int(c) for c in order[:14]} | set(rival.sites))
        fixed = np.array([SITE_COST + (0 if c in rival.sites else BUILD_COST / 4)
                          for c in candidates])  # fmt: skip
        problem = FacilityProblem(
            candidates, fixed, np.full(len(candidates), 1e12), loads,
            self.nets.truck.cost[candidates] * loads[None, :] * 1.5, lost,
        )  # fmt: skip
        answer = solve_facility(problem, time_limit=5.0, good_enough=0.01)
        if answer.objective > solve_greedy(problem).objective + 1:
            raise AssertionError("The solver was beaten by its own starting point.")
        target = [candidates[i] for i in answer.open_sites][: rival.spec.max_sites]
        for city in target:
            if city not in rival.sites and rival.cash > BUILD_COST * 1.5:
                self._open(rival, city)
        for city in [c for c in rival.sites if c not in target]:
            if len(rival.sites) > 1:
                rival.sites.remove(city)
                name = self.world.cities[city].name
                rival.news.append(f"{rival.name}'s solver closed its {name} warehouse.")


def contract_chance(price_ratio: float, reputation: float) -> float:
    """Chance to win a contract when asking for ``price_ratio`` of the usual price."""
    return normal_cdf((1.02 - price_ratio + 0.35 * (reputation - 0.9)) / 0.055)
