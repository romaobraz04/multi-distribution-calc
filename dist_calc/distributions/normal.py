from __future__ import annotations

import math

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build_general(values: dict[str, float]):
        mu = values["mu"]
        var = values["variance"]
        if var <= 0:
            raise ValueError("Variance must be positive.")
        sigma = math.sqrt(var)
        dist = stats.norm
        return dist, [], {"loc": mu, "scale": sigma}

    def build_standard(values: dict[str, float]):
        dist = stats.norm
        return dist, [], {"loc": 0.0, "scale": 1.0}

    return [
        DistributionSpec(
            key="normal",
            display="Normal (μ, σ²)",
            is_continuous=True,
            parameters=[
                ParameterSpec("mu", "μ (mean)", 0.0),
                ParameterSpec("variance", "σ² (variance)", 1.0),
            ],
            builder=build_general,
        ),
        DistributionSpec(
            key="standard_normal",
            display="Standard Normal (μ=0, σ²=1)",
            is_continuous=True,
            parameters=[],
            builder=build_standard,
            note="Z distribution",
        ),
    ]
