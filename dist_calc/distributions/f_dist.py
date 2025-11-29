from __future__ import annotations

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build(values: dict[str, float]):
        dfn = values["dfn"]
        dfd = values["dfd"]
        dist = stats.f
        return dist, [dfn, dfd], {}

    return [
        DistributionSpec(
            key="f_dist",
            display="F (df1, df2)",
            is_continuous=True,
            parameters=[
                ParameterSpec("dfn", "df1 (numerator)", 5.0),
                ParameterSpec("dfd", "df2 (denominator)", 10.0),
            ],
            builder=build,
        )
    ]
