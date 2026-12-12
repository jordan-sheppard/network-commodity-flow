"""The common interface every solution method implements."""

from typing import Protocol

from ncf.instance import Instance
from ncf.scenarios import ScenarioSet
from ncf.solution import Solution


class NoSolutionError(Exception):
    """A solver finished without a solution to report (infeasible, time limit hit early, ...).

    Not necessarily a bug: e.g. a chance-constrained SAA problem can be genuinely infeasible for
    some samples. The SAA driver records such replications instead of aborting.

    Attributes:
        status: Short machine-readable reason, e.g. "infeasible" or "time_limit".
    """

    def __init__(self, message: str, status: str = "no_solution") -> None:
        """Store the message and the machine-readable status."""
        super().__init__(message)
        self.status = status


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

        Raises:
            NoSolutionError: If the solver finishes without a solution.
        """
        ...
