"""Resource hints: what an op needs to run, such as its peak memory.

Hints, not rules. A runner can use them to size tiles, and a host to pick a
machine, a VM or an HPC node with enough memory.

Standard library only, so any project can use it without extra dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from .types import ITEMSIZE


def _dtype_name(dtype: Any) -> str:
    """``"float32"``, from a name, a numpy dtype or a numpy scalar type."""
    name = getattr(dtype, "name", None) if not isinstance(dtype, str) else dtype
    if not isinstance(name, str):
        name = getattr(dtype, "__name__", str(dtype))
    if name not in ITEMSIZE:
        raise ValueError(f"Unknown dtype for memory accounting: {dtype!r}")
    return name


@dataclass(frozen=True)
class PeakMemory:
    """An op's peak memory, as a multiple of its input's size::

        PeakMemory(scale=2, dtype="float32")   # two float32 copies at once
        PeakMemory(16, "float32", device="gpu")
        PeakMemory(13, "float64", only_if="accelerate", otherwise=10)

    - ``dtype``: what the op's buffers hold; None means the input's dtype.
    - ``fixed``: bytes that don't grow with the input, such as a model's
      weights.
    - ``device``: ``"cpu"`` (RAM) or ``"gpu"`` (GPU memory). The budget is
      taken from that device.
    - ``only_if``, ``otherwise``: with ``only_if``, ``scale`` applies when
      that parameter is true and ``otherwise`` when it is false, as for
      ``Overlap``. ``resolve`` picks one for a call; ``bytes_for`` on its own
      counts ``scale``.
    """

    scale: float
    dtype: str | None = None
    fixed: int = 0
    device: str = "cpu"
    only_if: str | None = None
    otherwise: float | None = None

    def __post_init__(self) -> None:
        if (self.only_if is None) != (self.otherwise is None):
            raise ValueError("PeakMemory only_if and otherwise go together")
        if self.dtype is not None:
            object.__setattr__(self, "dtype", _dtype_name(self.dtype))
        if self.device not in ("cpu", "gpu"):
            raise ValueError(f"PeakMemory device={self.device!r}: 'cpu' or 'gpu'")

    def resolve(self, values: dict) -> PeakMemory:
        """The peak for a call with these argument *values*, without a condition."""
        if self.only_if is None:
            return self
        scale = self.scale if values.get(self.only_if) else self.otherwise
        return replace(self, scale=scale, only_if=None, otherwise=None)

    def bytes_for(self, n_elements: int, input_dtype: Any = "uint8") -> int:
        """Peak bytes for an input of *n_elements* elements."""
        itemsize = ITEMSIZE[self.dtype or _dtype_name(input_dtype)]
        return math.ceil(self.scale * n_elements * itemsize) + self.fixed
