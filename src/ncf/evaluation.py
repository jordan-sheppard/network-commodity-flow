"""Fixed-first-stage evaluation: the recourse LP and out-of-sample cost estimation."""

from dataclasses import dataclass

from ncf.instance import Instance
from ncf.scenarios import Scenario, ScenarioSet


@dataclass(frozen=True)
class Evaluation:
    """Monte Carlo estimate of the true expected cost of a fixed build.

    Attributes:
        mean: Estimated total cost (buildout + expected recourse).
        std_error: Standard error of the recourse part's sample mean.
        n: Number of scenarios used.
    """

    mean: float
    std_error: float
    n: int


def solve_recourse(
    instance: Instance, build: dict[tuple[str, str], float], scenario: Scenario
) -> float:
    """Solve the second-stage LP Q(x, xi) for one scenario with x fixed.

    Also the subproblem used by Benders (which additionally needs the duals).

    Args:
        instance: Deterministic problem data.
        build: Fixed first-stage capacity added per edge.
        scenario: The demand realization.

    Returns:
        Optimal recourse cost (unmet-demand penalties).
    """
    # TODO(you): gurobipy LP with y[e,k] >= 0, u[k] in [0, demand[k]]; capacity row per edge
    #   (rhs = capacity + build), flow balance per (k, node), min sum_k penalty[k] * u[k].
    #   Consider returning the Model (or duals) so Benders can read Pi from the capacity rows.
    #   Performance: build the model once and update RHS per scenario instead of rebuilding.
    raise NotImplementedError


def evaluate_out_of_sample(
    instance: Instance, build: dict[tuple[str, str], float], scenarios: ScenarioSet
) -> Evaluation:
    """Estimate the true cost of `build` on a large independent scenario set.

    Args:
        instance: Deterministic problem data.
        build: Fixed first-stage capacity added per edge.
        scenarios: A large sample (N' >> N) independent of the one used to compute `build`.

    Returns:
        The cost estimate and its standard error (an upper-bound estimate on the optimum).
    """
    # TODO(you): sum buildout cost, then call solve_recourse per scenario; compute the sample
    #   mean and std_error = sample_std / sqrt(n).
    raise NotImplementedError
