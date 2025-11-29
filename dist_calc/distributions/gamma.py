from __future__ import annotations

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build(values: dict[str, float]):
        k = values["k"]
        theta = values["theta"]
        dist = stats.gamma
        return dist, [k], {"scale": theta}

    return [
        DistributionSpec(
            key="gamma",
            display="Gamma (k, θ)",
            is_continuous=True,
            parameters=[
                ParameterSpec("k", "k (shape)", 2.0),
                ParameterSpec("theta", "θ (scale)", 1.0),
            ],
            builder=build,
        )
    ]
