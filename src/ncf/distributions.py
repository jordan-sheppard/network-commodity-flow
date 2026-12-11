"""Demand distributions: the source of Monte Carlo samples for SAA.

A `DemandDistribution` is the (possibly continuous) true distribution. Sampling it yields a
finite `ScenarioSet`, which is what solvers consume. Variance-reduction samplers (Latin
hypercube, antithetic) are just other implementations of the same protocol.
"""

from typing import Protocol

import numpy as np

from ncf.instance import Instance
from ncf.scenarios import ScenarioSet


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
        """
        # TODO(you): store commodity ids, and convert (mean, sigma) to the log-space mu with
        #   mu = log(mean) - sigma**2 / 2 so that E[demand] == mean.
        raise NotImplementedError

    def sample(self, n: int, rng: np.random.Generator) -> ScenarioSet:
        """Draw `n` iid lognormal demand scenarios.

        Args:
            n: Number of scenarios.
            rng: Source of randomness.

        Returns:
            `n` equiprobable scenarios.
        """
        # TODO(you): rng.lognormal(mu, sigma, size=(n, K)); build one demand dict per row and
        #   return ScenarioSet.equiprobable(...).
        raise NotImplementedError
