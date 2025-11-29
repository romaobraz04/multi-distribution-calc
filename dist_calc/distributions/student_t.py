from __future__ import annotations

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build(values: dict[str, float]):
        df = values["df"]
        mu = values["mu"]
        sigma = values["sigma"]
        dist = stats.t
        return dist, [df], {"loc": mu, "scale": sigma}

    return [
        DistributionSpec(
            key="student_t",
            display="Student t (df, μ, σ)",
            is_continuous=True,
            parameters=[
                ParameterSpec("df", "df (degrees of freedom)", 5.0),
                ParameterSpec("mu", "μ (location)", 0.0),
                ParameterSpec("sigma", "σ (scale)", 1.0),
            ],
            builder=build,
        )
    ]
