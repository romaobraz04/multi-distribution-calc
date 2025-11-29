from __future__ import annotations

import math
import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build(values: dict[str, float]):
        mu = values["mu"]
        sigma = values["sigma"]
        dist = stats.lognorm
        return dist, [sigma], {"scale": math.exp(mu)}

    return [
        DistributionSpec(
            key="lognormal",
            display="Lognormal (μ, σ of log X)",
            is_continuous=True,
            parameters=[
                ParameterSpec("mu", "μ (log-mean)", 0.0),
                ParameterSpec("sigma", "σ (log-std)", 0.25),
            ],
            builder=build,
            note="Uses scipy.stats.lognorm with scale=exp(μ).",
        )
    ]
