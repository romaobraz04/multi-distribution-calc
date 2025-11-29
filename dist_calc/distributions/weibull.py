from __future__ import annotations

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build(values: dict[str, float]):
        k = values["k"]
        lam = values["lam"]
        dist = stats.weibull_min
        return dist, [k], {"scale": lam}

    return [
        DistributionSpec(
            key="weibull",
            display="Weibull (k, λ)",
            is_continuous=True,
            parameters=[
                ParameterSpec("k", "k (shape)", 1.5),
                ParameterSpec("lam", "λ (scale)", 1.0),
            ],
            builder=build,
        )
    ]
