from __future__ import annotations

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build(values: dict[str, float]):
        r = values["r"]
        p = values["p"]
        dist = stats.nbinom
        return dist, [r, p], {}

    return [
        DistributionSpec(
            key="neg_binom",
            display="Negative Binomial (r successes, p)",
            is_continuous=False,
            parameters=[
                ParameterSpec("r", "r (target successes)", 5),
                ParameterSpec("p", "p (success prob)", 0.5),
            ],
            builder=build,
        )
    ]
