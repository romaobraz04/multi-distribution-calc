from __future__ import annotations

import scipy.stats as stats

from .base import DistributionSpec, ParameterSpec


def get_distributions() -> list[DistributionSpec]:
    def build_binom(values: dict[str, float]):
        n = int(values["n"])
        p = values["p"]
        dist = stats.binom
        return dist, [n, p], {}

    def build_bern(values: dict[str, float]):
        p = values["p"]
        dist = stats.bernoulli
        return dist, [p], {}

    return [
        DistributionSpec(
            key="binom",
            display="Binomial (n, p)",
            is_continuous=False,
            parameters=[
                ParameterSpec("n", "n (trials)", 10),
                ParameterSpec("p", "p (success prob)", 0.5),
            ],
            builder=build_binom,
        ),
        DistributionSpec(
            key="bernoulli",
            display="Bernoulli (p)",
            is_continuous=False,
            parameters=[ParameterSpec("p", "p (success prob)", 0.5)],
            builder=build_bern,
        ),
    ]
