from __future__ import annotations

from importlib import import_module
from typing import List

from .base import DistributionSpec

_MODULES = [
    "normal",
    "exponential",
    "gamma",
    "binomial",
    "geometric",
    "negative_binomial",
    "poisson",
    "uniform",
    "chi_square",
    "f_dist",
    "student_t",
    "weibull",
    "lognormal",
]


def load_distributions() -> List[DistributionSpec]:
    specs: list[DistributionSpec] = []
    for name in _MODULES:
        mod = import_module(f"{__name__}.{name}")
        specs.extend(mod.get_distributions())
    return specs


__all__ = ["load_distributions"]
