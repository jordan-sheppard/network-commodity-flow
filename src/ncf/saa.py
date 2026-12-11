"""Sample Average Approximation (SAA) driver.

SAA is a *procedure around any solver*, not a formulation: draw N samples, solve the resulting
finite problem with some `Solver`, repeat for M independent replications, then use the
replications to estimate bounds and solution stability.
"""

from dataclasses import dataclass

from ncf.distributions import DemandDistribution
from ncf.evaluation import Evaluation
from ncf.formulations.base import Solver
from ncf.instance import Instance
from ncf.solution import Solution


@dataclass(frozen=True)
class SAAResult:
    """Aggregate of M SAA replications.

    Attributes:
        solutions: The solution of each replication.
        lower_bound_mean: Mean of the SAA optimal values (a biased-low estimate of the optimum).
        lower_bound_std_error: Standard error of that mean.
        evaluations: Out-of-sample evaluation of each replication's build.
    """

    solutions: list[Solution]
    lower_bound_mean: float
    lower_bound_std_error: float
    evaluations: list[Evaluation]


def run_saa(
    instance: Instance,
    dist: DemandDistribution,
    solver: Solver,
    n: int,
    replications: int,
    n_eval: int,
    seed: int,
) -> SAAResult:
    """Run SAA with `replications` independent samples of size `n`.

    Args:
        instance: Deterministic problem data.
        dist: The true demand distribution to sample from.
        solver: Any method implementing `Solver`.
        n: Sample size per replication.
        replications: Number of independent replications M.
        n_eval: Size of the large independent evaluation sample.
        seed: Base seed (spawn one independent stream per replication).

    Returns:
        Per-replication solutions plus aggregate bound estimates.
    """
    # TODO(you): use np.random.SeedSequence(seed).spawn(...) for independent generators.
    #   For each replication: ScenarioSet = dist.sample(n, rng); solution = solver.solve(...);
    #   evaluate solution.build via evaluate_out_of_sample on one shared n_eval sample.
    #   Aggregate: mean/std-error of solution.objective gives the lower-bound estimate.
    #   Later: Mak-Morton-Wood optimality-gap CI = (eval of best x_hat) - lower_bound_mean,
    #   and x_hat stability across replications.
    raise NotImplementedError
