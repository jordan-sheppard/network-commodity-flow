"""The common interface every solution method implements."""

from typing import Protocol

from ncf.instance import Instance
from ncf.scenarios import ScenarioSet
from ncf.solution import Solution


class Solver(Protocol):
    """A method that solves the finite-scenario 2-stage problem.

    Extensive form, Benders / L-shaped, progressive hedging, ... all implement this, so
    the harness and SAA driver can swap them freely. A solver owns its gurobipy model and
    variables; nothing is attached to `Instance`.
    """

    name: str

    def solve(self, instance: Instance, scenarios: ScenarioSet) -> Solution:
        """Solve min  buildout cost + sum_s p_s * Q(x, scenario_s)  s.t. budget.

        Args:
            instance: Deterministic problem data.
            scenarios: Finite scenario set (e.g. an SAA sample).

        Returns:
            The first-stage decision and solve statistics.
        """
        ...
