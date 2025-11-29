from __future__ import annotations

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build_geom(values: dict[str, float]):
        p = values["p"]
        dist = stats.geom
        return dist, [p], {}

    def build_failures(values: dict[str, float]):
        p = values["p"]
        dist = stats.nbinom
        return dist, [1, p], {}

    return [
        DistributionSpec(
            key="geom_count_from1",
            display="Geometric (p, support starts at 1)",
            is_continuous=False,
            parameters=[ParameterSpec("p", "p (success prob)", 0.5)],
            builder=build_geom,
            note="Counts trials until first success (k ≥ 1).",
        ),
        DistributionSpec(
            key="geom_failures",
            display="Geometric (failures before first success, p)",
            is_continuous=False,
            parameters=[ParameterSpec("p", "p (success prob)", 0.5)],
            builder=build_failures,
            note="Counts failures before first success (k ≥ 0).",
        ),
    ]
