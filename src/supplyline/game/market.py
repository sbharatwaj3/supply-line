"""Who wins which shoppers: every company's share of each city's demand.

Shoppers compare price, how often shelves are full, how quickly goods arrive and how well they
know the brand. The formula is a multinomial logit, the standard model of choice.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from supplyline.types import FloatArray
from supplyline.world.model import World

BASE_APPEAL = -0.75
BRAND_WEIGHT = 1.6
SERVICE_WEIGHT = 4.0
SPEED_WEIGHT = 0.8
PRICE_WEIGHT = 1.5
ADS_WEIGHT = 0.12


@dataclass(slots=True)
class Offer:
    """What one company offers shoppers this week."""

    price: FloatArray  # per product, 1.0 is normal
    fill: FloatArray  # per city, 0 to 1
    hours: FloatArray  # per city, travel time from the nearest base
    brand: FloatArray  # per city, 0 to 1
    ads: float
    active: FloatArray  # per city: 1 when the company sells there


def appeal(world: World, offer: Offer) -> FloatArray:
    """How attractive a company is, per city and product."""
    elasticity = np.array([p.elasticity for p in world.products])
    town = (
        BASE_APPEAL
        + BRAND_WEIGHT * (offer.brand - 1)
        + SERVICE_WEIGHT * (offer.fill - 0.95)
        + SPEED_WEIGHT * (np.exp(-offer.hours / 16) - 0.6)
        + ADS_WEIGHT * offer.ads
    )
    price = -PRICE_WEIGHT * elasticity * np.log(np.maximum(offer.price, 0.05))
    return np.asarray(town[:, None] + price[None, :], dtype=np.float64)


def market_shares(world: World, offers: Sequence[Offer]) -> list[FloatArray]:
    """Share per company, city and product. What is left over goes to small local shops."""
    pull = [np.exp(appeal(world, o)) * o.active[:, None] for o in offers]
    total = 1.0 + np.sum(pull, axis=0) if pull else np.ones((world.n, world.p))
    return [np.asarray(p / total, dtype=np.float64) for p in pull]


def grow_brand(brand: FloatArray, active: FloatArray, fill: FloatArray, ads: float) -> FloatArray:
    """One week of word of mouth: good service builds a name, bad service or absence loses it."""
    goal = np.clip((fill - 0.55) / 0.4, 0, 1)
    rate = 0.07 * (1 + 0.35 * ads)
    served = brand + rate * (goal - brand)
    return np.asarray(np.where(active > 0, served, brand * 0.97), dtype=np.float64)
