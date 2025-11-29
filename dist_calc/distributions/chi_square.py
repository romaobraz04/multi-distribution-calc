from __future__ import annotations

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build(values: dict[str, float]):
        df = values["df"]
        dist = stats.chi2
        return dist, [df], {}

    return [
        DistributionSpec(
            key="chi_square",
            display="Chi-square (df)",
            is_continuous=True,
            parameters=[ParameterSpec("df", "df (degrees of freedom)", 4.0)],
            builder=build,
        )
    ]
