"""Made-up place and company names."""

from __future__ import annotations

import numpy as np

_START = (
    "Vel", "Quor", "Thim", "Osk", "Brev", "Zan", "Pelly", "Dro", "Wix", "Narl", "Ilva", "Karro",
    "Mubb", "Fenno", "Tarq", "Jun", "Oril", "Sprin", "Glim", "Hesk", "Yarrow", "Cobb", "Lunt",
    "Marr", "Pidd", "Ruska", "Skerr", "Tove", "Umber", "Vask", "Wend", "Zeph", "Brindle", "Cald",
)  # fmt: skip
_END = (
    "moor", "wick", "stad", "haven", "dale", "holm", "ry", "gate", "mere", "fold", "crag", "vale",
    "march", "reach", "spire", "hollow", "ferry", "cross", "bank", "field",
)  # fmt: skip
_FIRM_A = (
    "Copperleaf", "Bluetin", "Marrowby", "Lanternfish", "Oddsock", "Pinwheel", "Thistledown",
    "Humbledrum", "Goldfinch & Wren", "Quillfeather", "Saltbox", "Tumbleweft", "Wobblestone",
    "Fernwhistle", "Dapplegray", "Moonkettle",
)  # fmt: skip
_FIRM_B = ("Markets", "Stores", "Grocers", "Outfitters", "Trading", "Co-op", "Emporium", "Bazaar")


def city_names(rng: np.random.Generator, count: int) -> list[str]:
    """Return ``count`` different town names."""
    combos = [a + b for a in _START for b in _END if a[-1] != b[0]]
    picks = rng.permutation(len(combos))[:count]
    return [combos[int(i)] for i in picks]


def firm_name(rng: np.random.Generator) -> str:
    """Return a made-up retailer name."""
    return f"{_FIRM_A[int(rng.integers(len(_FIRM_A)))]} {_FIRM_B[int(rng.integers(len(_FIRM_B)))]}"
