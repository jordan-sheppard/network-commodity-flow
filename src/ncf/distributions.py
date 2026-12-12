"""Demand distributions: the source of Monte Carlo samples for SAA.

A `DemandDistribution` is the (possibly continuous) true distribution. Sampling it yields a
finite `ScenarioSet`, which is what solvers consume. Variance-reduction samplers (Latin
hypercube, antithetic) are just other implementations of the same protocol.
"""

from typing import Protocol

import numpy as np

from ncf.instance import Instance
from ncf.scenarios import ScenarioSet


class InvalidDistributionError(Exception):
    """Distribution parameters (or a sampling request) are invalid."""


class DemandDistribution(Protocol):
    """Anything that can draw equiprobable demand scenarios."""

    def sample(self, n: int, rng: np.random.Generator) -> ScenarioSet:
        """Draw `n` iid scenarios.

        Args:
            n: Number of scenarios.
            rng: Source of randomness (pass a seeded Generator for reproducibility).

        Returns:
            `n` equiprobable scenarios.
        """
        ...


class IndependentLognormalDemand:
    """Independent lognormal demand per commodity (example implementation to start from)."""

    def __init__(self, instance: Instance, mean: dict[str, float], sigma: float) -> None:
        """Store parameters.

        Args:
            instance: Supplies the commodity ids.
            mean: Mean demand per commodity id.
            sigma: Log-space standard deviation (shared across commodities).

        Raises:
            InvalidDistributionError: If `mean` isn't keyed by exactly the instance's commodity
                ids, any mean is not strictly positive, or sigma is negative.
        """
        if set(mean) != set(instance.commodities):
            raise InvalidDistributionError(
                f"Mean demands are keyed by {sorted(mean)}, but the instance's commodities are "
                f"{sorted(instance.commodities)}."
            )
        nonpositive = {k: m for k, m in mean.items() if m <= 0}
        if nonpositive:
            raise InvalidDistributionError(f"Lognormal means must be > 0; got {nonpositive}.")
        if sigma < 0:
            raise InvalidDistributionError(f"Lognormal sigma must be >= 0; got {sigma}.")

        # Fix a column order once so every sample maps columns to the same commodity ids.
        self.commodity_ids: list[str] = list(instance.commodities)
        self.sigma = sigma
        # Log-space location chosen so that E[demand_k] = mean[k] exactly:
        #   E[exp(N(mu, sigma^2))] = exp(mu + sigma^2 / 2)  =>  mu = log(mean) - sigma^2 / 2.
        self.mu = np.log([mean[k] for k in self.commodity_ids]) - sigma**2 / 2

    def sample(self, n: int, rng: np.random.Generator) -> ScenarioSet:
        """Draw `n` iid lognormal demand scenarios.

        Args:
            n: Number of scenarios.
            rng: Source of randomness.

        Returns:
            `n` equiprobable scenarios.

        Raises:
            InvalidDistributionError: If `n` < 1.
        """
        if n < 1:
            raise InvalidDistributionError(f"Must draw at least 1 scenario; got n={n}.")

        # Row i is scenario i; column j is commodity self.commodity_ids[j].
        draws = rng.lognormal(self.mu, self.sigma, size=(n, len(self.commodity_ids)))
        demands = [
            {k: float(d) for k, d in zip(self.commodity_ids, row, strict=True)} for row in draws
        ]
        return ScenarioSet.equiprobable(demands)
