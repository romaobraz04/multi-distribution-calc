from __future__ import annotations

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build(values: dict[str, float]):
        a = values["a"]
        b = values["b"]
        if b <= a:
            raise ValueError("b must be greater than a.")
        dist = stats.uniform
        return dist, [], {"loc": a, "scale": b - a}

    return [
        DistributionSpec(
            key="uniform",
            display="Uniform (a, b)",
            is_continuous=True,
            parameters=[
                ParameterSpec("a", "a (min)", 0.0),
                ParameterSpec("b", "b (max)", 1.0),
            ],
            builder=build,
        )
    ]
