from __future__ import annotations

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build_scale(values: dict[str, float]):
        beta = values["beta"]
        dist = stats.expon
        return dist, [], {"scale": beta}

    def build_rate(values: dict[str, float]):
        lam = values["lam"]
        beta = 1.0 / lam if lam != 0 else float("inf")
        dist = stats.expon
        return dist, [], {"scale": beta}

    return [
        DistributionSpec(
            key="expon_scale",
            display="Exponential (scale β)",
            is_continuous=True,
            parameters=[ParameterSpec("beta", "β (scale)", 1.0)],
            builder=build_scale,
        ),
        DistributionSpec(
            key="expon_rate",
            display="Exponential (rate λ)",
            is_continuous=True,
            parameters=[ParameterSpec("lam", "λ (rate)", 1.0)],
            builder=build_rate,
            note="Uses scale = 1/λ",
        ),
    ]
