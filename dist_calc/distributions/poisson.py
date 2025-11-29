from __future__ import annotations

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build(values: dict[str, float]):
        lam = values["lam"]
        dist = stats.poisson
        return dist, [lam], {}

    return [
        DistributionSpec(
            key="poisson",
            display="Poisson (λ)",
            is_continuous=False,
            parameters=[ParameterSpec("lam", "λ (mean)", 3.0)],
            builder=build,
        )
    ]
