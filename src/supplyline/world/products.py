"""The product catalogue. Every product is fictional."""

from __future__ import annotations

from dataclasses import dataclass

AGE_BUCKETS = 21  # days of age tracked for perishables


@dataclass(frozen=True, slots=True)
class Product:
    """One thing you can buy, store, move and sell. The unit is always one case."""

    id: int
    name: str
    icon: str
    weight_kg: float
    volume_m3: float
    unit_cost: float  # what a supplier charges, in dollars
    price: float  # normal shelf price, in dollars
    shelf_life: int | None  # days until it spoils; None means it keeps
    weekly_per_1000: float  # cases bought per 1000 people per week, whole market
    season_amp: float  # 0.3 means demand swings 30% up and down over a year
    season_peak: int  # day of the year when demand is highest
    trend: float  # growth per year
    elasticity: float  # how strongly buyers react to price
    income_effect: float  # above 0 means richer towns buy more

    @property
    def perishable(self) -> bool:
        """True when this product spoils."""
        return self.shelf_life is not None


_ROWS: tuple[tuple[str, str, float, float, float, float, int | None, float, float, int, float,
                   float, float], ...] = (
    ("Zingo Cola", "zc", 13.0, 0.06, 9.0, 14.5, None, 4.16, 0.3, 195, 0.02, 1.8, 0.0),
    ("Moonloaf Bread", "mb", 6.0, 0.09, 11.0, 18.0, 6, 3.12, 0.05, 20, 0.01, 1.2, 0.0),
    ("Cloudberry Milk", "cm", 12.0, 0.056, 12.0, 19.0, 12, 3.38, 0.08, 60, 0.0, 1.1, 0.0),
    ("Snapdragon Greens", "sg", 5.0, 0.08, 14.0, 23.0, 8, 2.08, 0.25, 170, 0.06, 1.4, 0.3),
    ("Puffle Paper Towels", "pt", 7.0, 0.22, 15.0, 25.0, None, 1.69, 0.05, 330, 0.01, 1.5, 0.0),
    ("Brightwick Soap", "bs", 9.0, 0.044, 22.0, 32.0, None, 1.17, 0.04, 100, 0.03, 1.4, 0.1),
    ("Tinker Batteries", "tb", 8.0, 0.024, 48.0, 69.0, None, 0.585, 0.35, 350, 0.04, 1.6, 0.2),
    ("Wobbly Bots", "wb", 6.0, 0.12, 70.0, 104.0, None, 0.455, 0.8, 345, 0.05, 2.0, 0.4),
    ("Hush Blankets", "hb", 9.0, 0.19, 58.0, 86.0, None, 0.39, 0.6, 15, 0.02, 1.6, 0.3),
    ("Sundrop Fans", "sf", 11.0, 0.17, 52.0, 77.0, None, 0.416, 0.75, 180, 0.03, 1.7, 0.1),
    ("Ember Coffee", "ec", 10.0, 0.064, 60.0, 86.0, None, 0.715, 0.15, 10, 0.08, 1.3, 0.4),
    ("Glimmer Phones", "gp", 5.0, 0.028, 410.0, 520.0, None, 0.117, 0.4, 340, 0.12, 2.2, 0.8),
)  # fmt: skip


def catalogue() -> tuple[Product, ...]:
    """Return every product in a fixed order."""
    return tuple(Product(i, *row) for i, row in enumerate(_ROWS))
