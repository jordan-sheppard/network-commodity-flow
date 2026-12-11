"""Scenarios: realizations of the random demand.

Only demand is random, so a scenario is just a demand vector plus a probability. In SAA every
scenario has probability 1/N; we can also construct hand-built discrete distributions.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


class InvalidScenarioSetError(Exception):
    """Raised when an invalid scenario set is provided."""


@dataclass(frozen=True)
class Scenario:
    """One realization of demand.

    Attributes:
        demand: Units demanded, keyed by `Commodity.id`.
        probability: Probability weight of this scenario.
    """

    demand: Mapping[str, float]
    probability: float


@dataclass(frozen=True)
class ScenarioSet:
    """A finite set of scenarios (a discrete distribution or an SAA sample).

    Every solver consumes this type, so solvers don't care whether it came from a
    hand-built distribution or from Monte Carlo sampling.

    Attributes:
        scenarios: The scenarios, in a fixed order (index = scenario id `s`).
    """

    scenarios: Sequence[Scenario]

    def __post_init__(self) -> None:
        """Validate the set on construction."""
        # TODO(you): require non-empty, probabilities >= 0 and summing to 1 (isclose), and
        #   all scenarios keyed by the same commodity ids.

        # Check nonempty
        if len(self.scenarios) == 0:
            raise InvalidScenarioSetError("Cannot provide an empty scenario set.")

        # Check all scenarios valid (nonnegative probabilities, matching commodity id's)
        commodity_ids = self.scenarios[0].demand.keys()
        for i, scenario in enumerate(self.scenarios):
            if scenario.probability < 0.0:
                raise InvalidScenarioSetError(
                    f"Scenario {i} has negative probability of {scenario.probability}."
                )
            if scenario.demand.keys() != commodity_ids:
                raise InvalidScenarioSetError(
                    f"Scenario {i} has non-matching commodity id's to scenario 0."
                )

        # Check total probability is close to 1
        total_prob = sum([s.probability for s in self.scenarios])
        if not np.isclose(total_prob, 1.0):
            raise InvalidScenarioSetError("Probabilities of all scenarios must sum to 1.")

    def __len__(self) -> int:
        """Number of scenarios."""
        return len(self.scenarios)

    @classmethod
    def equiprobable(cls, demands: Sequence[Mapping[str, float]]) -> ScenarioSet:
        """Build a set with weight 1/N each (the SAA case).

        Args:
            demands: One demand mapping per scenario.

        Returns:
            The equally weighted scenario set.
        """
        # TODO(you): wrap each mapping in Scenario(demand, 1/len(demands)).
        N = len(demands)
        if N == 0:
            raise InvalidScenarioSetError(
                "Must provide at least 1 set of demands to create an equiprobable scenario set"
            )

        prob = 1 / N
        scenarios = [Scenario(demand=demand, probability=prob) for demand in demands]
        return cls(scenarios)
