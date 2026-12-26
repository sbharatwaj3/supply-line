"""The 12 campaign scenarios, their goals and their star ratings."""

from __future__ import annotations

from dataclasses import dataclass, field

from supplyline.types import DAYS_PER_QUARTER, Json
from supplyline.world import demand as shocks
from supplyline.world.demand import Shock

ALL_PRODUCTS = tuple(range(12))


@dataclass(frozen=True, slots=True)
class Goal:
    """One target. Each goal you meet at the end earns one star."""

    metric: str  # see Game.metric
    target: float

    def text(self) -> str:
        """Describe the goal in plain English."""
        t = self.target
        return {
            "profit": f"Earn at least ${t:,.0f} in total profit",
            "fill": f"Serve at least {100 * t:.0f}% of what shoppers ask for (fill rate)",
            "otif": f"Deliver at least {100 * t:.0f}% of truck stops on time and in full (OTIF)",
            "share": f"Win at least {100 * t:.0f}% of the region's market",
            "net_worth": f"Reach a net worth of ${t:,.0f}",
            "cities": f"Serve at least {t:.0f} cities",
            "turns": f"Turn your stock over at least {t:.0f} times a year (inventory turns)",
            "contracts": f"Finish or run at least {t:.0f} contracts",
            "loans": f"Owe the bank no more than ${t:,.0f}",
            "spoilage": f"Throw away less than {100 * t:.1f}% of what you sell",
            "beat_rivals": "Have a bigger market share than every rival",
        }[self.metric]

    def met(self, value: float) -> bool:
        """Has this value reached the target?"""
        if self.metric in ("loans", "spoilage"):
            return value <= self.target
        return value >= self.target


@dataclass(slots=True)
class GameConfig:
    """Everything needed to start a game."""

    mode: str = "sandbox"  # sandbox, campaign or daily
    seed: int = 1
    cities: int = 40
    quarters: int = 0  # 0 means play as long as you like
    rivals: list[str] = field(default_factory=lambda: ["cheap", "fast"])
    cash: float = 4_000_000
    scenario: int = 0
    shock_rate: float = 1.0
    difficulty: float = 1.0
    products: list[int] = field(default_factory=lambda: list(ALL_PRODUCTS))
    start_sites: list[str] = field(default_factory=list)  # sizes of warehouses you begin with
    start_where: str = "good"  # good, or poor for a badly placed inheritance
    scripted: list[list[object]] = field(default_factory=list)
    company: str = "Your company"
    loan: float = 0.0

    def shock_list(self) -> tuple[Shock, ...]:
        """Scripted surprises as Shock objects."""
        return tuple(Shock(*s) for s in self.scripted)  # type: ignore[arg-type]

    def to_json(self) -> Json:
        """Turn into plain data for saving."""
        return {f: getattr(self, f) for f in self.__slots__}


@dataclass(frozen=True, slots=True)
class Scenario:
    """One campaign mission."""

    number: int
    name: str
    story: str
    lesson: str
    config: Json
    goals: tuple[Goal, Goal, Goal]

    def make_config(self) -> GameConfig:
        """Build the starting configuration."""
        return GameConfig(mode="campaign", scenario=self.number, **self.config)


def _shock(kind: str, week: int, weeks: int, target: int, size: float, text: str) -> list[object]:
    return [kind, week * 7, (week + weeks) * 7, target, size, text]


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        1, "One Warehouse Town",
        "You just bought one small warehouse. Keep the shelves full for two quarters.",
        "Learn the basics: stock, trucks and money.",
        {"seed": 101, "cities": 30, "quarters": 2, "rivals": [], "cash": 1_500_000,
         "products": [0, 5, 10], "start_sites": ["S"], "shock_rate": 0.3},
        (Goal("fill", 0.95), Goal("otif", 0.90), Goal("profit", 100_000)),
    ),
    Scenario(
        2, "Pick Your Spot",
        "You have cash and an empty map. Choose where your first warehouses go.",
        "Facility location: rent against distance.",
        {"seed": 202, "cities": 34, "quarters": 3, "rivals": [], "cash": 3_500_000,
         "products": [0, 4, 5, 6, 10], "shock_rate": 0.4},
        (Goal("fill", 0.95), Goal("cities", 20), Goal("profit", 2_200_000)),
    ),
    Scenario(
        3, "The Lean Shelf",
        "Your warehouse is stuffed and money is tied up on the shelves. Free it.",
        "Inventory: order sizes, reorder points and turns.",
        {"seed": 303, "cities": 34, "quarters": 3, "rivals": ["cheap"], "cash": 1_200_000,
         "products": [0, 4, 5, 6, 8, 10], "start_sites": ["M"]},
        (Goal("fill", 0.95), Goal("profit", 1_600_000), Goal("turns", 20)),
    ),
    Scenario(
        4, "Holiday Peak",
        "Toy and phone season is coming. Demand will double just when trucks are busiest.",
        "Forecasting a season before it arrives.",
        {"seed": 404, "cities": 36, "quarters": 4, "rivals": ["cheap", "fast"],
         "cash": 3_000_000, "products": [6, 7, 8, 10, 11], "start_sites": ["M"]},
        (Goal("fill", 0.95), Goal("share", 0.10), Goal("profit", 4_600_000)),
    ),
    Scenario(
        5, "Fresh or Foul",
        "Bread, milk and greens. They sell fast and spoil faster.",
        "Perishables: the newsvendor's gamble.",
        {"seed": 505, "cities": 34, "quarters": 3, "rivals": ["cheap"], "cash": 3_000_000,
         "products": [1, 2, 3], "start_sites": ["S"]},
        (Goal("fill", 0.95), Goal("spoilage", 0.07), Goal("profit", 0)),
    ),
    Scenario(
        6, "Port Strike",
        "The docks are about to shut for three weeks. Imports will stop.",
        "Safety stock and backup suppliers.",
        {"seed": 606, "cities": 40, "quarters": 3, "rivals": ["fast"], "cash": 3_000_000,
         "products": [6, 7, 8, 9, 10, 11], "start_sites": ["M"],
         "scripted": [_shock(shocks.PORT_STRIKE, 6, 3, -1, 1.0, "All docks are on strike!")]},
        (Goal("fill", 0.95), Goal("otif", 0.85), Goal("profit", 3_000_000)),
    ),
    Scenario(
        7, "Rush Hour",
        "Your loading docks are jammed and drivers are waiting. Untangle the line.",
        "Queueing and shift planning.",
        {"seed": 707, "cities": 38, "quarters": 3, "rivals": ["cheap", "copycat"],
         "cash": 2_500_000, "products": [0, 1, 2, 4, 5], "start_sites": ["S", "S"]},
        (Goal("fill", 0.95), Goal("profit", 400_000), Goal("otif", 0.84)),
    ),
    Scenario(
        8, "Supplier Goes Bust",
        "Your cheapest importer is about to go bankrupt.",
        "Do not depend on one supplier.",
        {"seed": 808, "cities": 42, "quarters": 4, "rivals": ["fast", "cheap"],
         "cash": 3_500_000, "products": list(range(4, 12)), "start_sites": ["M"],
         "scripted": [_shock(shocks.SUPPLIER_BUST, 8, 2000, 1, 1.0,
                             "Tidewater Imports went bankrupt and will never ship again.")]},
        (Goal("fill", 0.95), Goal("share", 0.12), Goal("profit", 5_500_000)),
    ),
    Scenario(
        9, "The Inheritance",
        "An uncle left you warehouses in odd places and a big loan. Fix the mess.",
        "When to close and move a site.",
        {"seed": 909, "cities": 44, "quarters": 4, "rivals": ["cheap", "fast"],
         "cash": 3_500_000, "start_sites": ["M", "S"], "start_where": "poor", "loan": 2_000_000},
        (Goal("fill", 0.95), Goal("loans", 500_000), Goal("profit", 7_000_000)),
    ),
    Scenario(
        10, "Island Hopping",
        "Stores on the islands beg for goods. Ferries are slow and storms are common.",
        "Long lead times and scheduled transport.",
        {"seed": 1010, "cities": 40, "quarters": 4, "rivals": ["fast"], "cash": 4_000_000,
         "products": [0, 4, 5, 6, 10], "shock_rate": 2.0},
        (Goal("cities", 30), Goal("fill", 0.95), Goal("profit", 2_400_000)),
    ),
    Scenario(
        11, "Going National",
        "Investors gave you a pile of cash and one year to cover the whole region.",
        "Many sites, many trucks, one network.",
        {"seed": 1111, "cities": 60, "quarters": 6, "rivals": ["cheap", "fast", "optimizer"],
         "cash": 9_000_000},
        (Goal("cities", 45), Goal("share", 0.15), Goal("profit", 13_000_000)),
    ),
    Scenario(
        12, "Battle of the Solvers",
        "Simplex & Sons lets its solvers decide everything. Beat them at their own game.",
        "Everything at once.",
        {"seed": 1212, "cities": 70, "quarters": 8,
         "rivals": ["optimizer", "fast", "cheap", "copycat"], "cash": 9_000_000},
        (Goal("profit", 12_000_000), Goal("net_worth", 24_000_000), Goal("beat_rivals", 1)),
    ),
)  # fmt: skip


def scenario(number: int) -> Scenario:
    """Look up a scenario by its number, 1 to 12."""
    return SCENARIOS[number - 1]


def length_days(config: GameConfig) -> int:
    """Total days, or 0 for an endless game."""
    return config.quarters * DAYS_PER_QUARTER


def daily_config(year: int, month: int, day: int) -> GameConfig:
    """The daily challenge: everyone gets the same region on the same date."""
    import random

    seed = year * 10_000 + month * 100 + day
    rng = random.Random(seed)
    return GameConfig(
        mode="daily", seed=seed, cities=rng.randint(32, 60), quarters=2,
        rivals=rng.sample(["cheap", "fast", "optimizer", "copycat"], rng.randint(2, 3)),
        cash=float(rng.choice([2_500_000, 3_500_000, 5_000_000])),
        shock_rate=rng.choice([0.5, 1.0, 2.0]),
        products=sorted(rng.sample(range(12), rng.randint(5, 10))),
    )  # fmt: skip
