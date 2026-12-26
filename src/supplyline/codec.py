"""Pack NumPy arrays into JSON-friendly text and back."""

from __future__ import annotations

import base64
import zlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

from supplyline.types import FloatArray, IntArray, Json


def pack(array: NDArray[Any]) -> Json:
    """Compress an array to a small dictionary."""
    data = base64.b64encode(zlib.compress(np.ascontiguousarray(array).tobytes(), 6)).decode()
    return {"nd": data, "dtype": array.dtype.str, "shape": list(array.shape)}


def unpack(data: Json) -> NDArray[Any]:
    """Rebuild an array packed by :func:`pack`."""
    raw = zlib.decompress(base64.b64decode(data["nd"]))
    return np.frombuffer(raw, dtype=np.dtype(data["dtype"])).reshape(data["shape"]).copy()


def ints(data: Json) -> IntArray:
    """Unpack as whole numbers."""
    return unpack(data).astype(np.int64)


def floats(data: Json) -> FloatArray:
    """Unpack as decimals."""
    return unpack(data).astype(np.float64)
