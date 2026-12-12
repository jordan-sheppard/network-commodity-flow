"""Sample Average Approximation (SAA) driver.

SAA is a *procedure around any solver*, not a formulation: draw N samples, solve the resulting
finite problem with some `Solver`, repeat for M independent replications, then use the
replications to estimate bounds and solution stability.
"""

from dataclasses import dataclass

import numpy as np

from ncf.distributions import DemandDistribution
from ncf.evaluation import Evaluation, evaluate_out_of_sample
from ncf.formulations.base import NoSolutionError, Solver
from ncf.instance import Instance
from ncf.solution import Solution


class InvalidSAAConfigError(Exception):
    """SAA sizes (n, replications, n_eval) are invalid."""


@dataclass(frozen=True)
class SAAResult:
    """Aggregate of M SAA replications.

    Every list has one entry per replication, in replication order. A replication whose solve
    raised `NoSolutionError` (e.g. a chance-constrained sample that is genuinely infeasible) is
    recorded rather than aborting the run: its solution and evaluation are None and its status
    is the error's status.

    Attributes:
        solutions: Each replication's solution, or None if the solver found none.
        statuses: Each replication's status, e.g. "optimal" or "infeasible".
        objective_mean: Mean of the *feasible* replications' in-sample (SAA) objectives (NaN if
            none were feasible). For the risk-neutral `ExpectedCost` problem this is a
            biased-low estimate of (i.e. a statistical lower bound on) the true optimal cost;
            for chance/CVaR variants it is only the average in-sample objective, not a bound.
        objective_std_error: Standard error of that mean (NaN with fewer than 2 feasible
            replications).
        evaluations: Out-of-sample evaluation of each replication's build, all on the same
            evaluation sample; None when `n_eval == 0` or the replication has no solution.
    """

    solutions: list[Solution | None]
    statuses: list[str]
    objective_mean: float
    objective_std_error: float
    evaluations: list[Evaluation | None]

    @property
    def feasible_replications(self) -> int:
        """Number of replications that produced a solution."""
        return sum(solution is not None for solution in self.solutions)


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

    Seeding: `SeedSequence(seed)` spawns `replications + 1` statistically independent streams,
    one per replication and one for the evaluation sample. Same seed => identical results, and
    changing `replications` does not change the evaluation sample or earlier replications.

    Args:
        instance: Deterministic problem data.
        dist: The true demand distribution to sample from.
        solver: Any method implementing `Solver`.
        n: Sample size per replication (>= 1).
        replications: Number of independent replications M (>= 1).
        n_eval: Size of the independent evaluation sample; 0 skips evaluation.
        seed: Base seed.

    Returns:
        Per-replication solutions, statuses, and evaluations, plus objective statistics.

    Raises:
        InvalidSAAConfigError: If n < 1, replications < 1, or n_eval < 0.
        Any error other than `NoSolutionError` from the solver or evaluation propagates.
    """
    if n < 1:
        raise InvalidSAAConfigError(f"Sample size n must be >= 1; got {n}.")
    if replications < 1:
        raise InvalidSAAConfigError(f"replications must be >= 1; got {replications}.")
    if n_eval < 0:
        raise InvalidSAAConfigError(f"n_eval must be >= 0; got {n_eval}.")

    # Stream 0 is reserved for evaluation; streams 1..M are the replications. Reserving index 0
    # keeps the evaluation sample fixed when the number of replications changes.
    eval_seq, *replication_seqs = np.random.SeedSequence(seed).spawn(replications + 1)

    # One evaluation sample shared by every replication (common random numbers), so the
    # replications' out-of-sample costs are directly comparable.
    eval_scenarios = dist.sample(n_eval, np.random.default_rng(eval_seq)) if n_eval > 0 else None

    solutions: list[Solution | None] = []
    statuses: list[str] = []
    evaluations: list[Evaluation | None] = []
    for replication_seq in replication_seqs:
        scenarios = dist.sample(n, np.random.default_rng(replication_seq))
        try:
            solution = solver.solve(instance, scenarios)
        except NoSolutionError as error:
            solutions.append(None)
            statuses.append(error.status)
            evaluations.append(None)
            continue
        solutions.append(solution)
        statuses.append(solution.status)
        evaluations.append(
            evaluate_out_of_sample(instance, solution.build, eval_scenarios)
            if eval_scenarios is not None
            else None
        )

    objectives = np.array([s.objective for s in solutions if s is not None])
    objective_mean = float(objectives.mean()) if len(objectives) > 0 else float("nan")
    std_error = (
        float(objectives.std(ddof=1) / np.sqrt(len(objectives)))
        if len(objectives) > 1
        else float("nan")
    )
    # TODO(later): Mak-Morton-Wood optimality-gap CI (best evaluation - objective_mean, for
    #   ExpectedCost only) and build stability across replications.
    return SAAResult(
        solutions=solutions,
        statuses=statuses,
        objective_mean=objective_mean,
        objective_std_error=std_error,
        evaluations=evaluations,
    )
