from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import scipy.stats


@dataclass
class ParameterSpec:
    name: str
    label: str
    default: float


@dataclass
class DistributionSpec:
    key: str
    display: str
    is_continuous: bool
    parameters: List[ParameterSpec]
    builder: Callable[[Dict[str, float]], Tuple[scipy.stats.rv_generic, List[float], Dict]]
    note: str | None = None
