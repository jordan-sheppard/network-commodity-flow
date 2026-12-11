"""Experiment harness: run a grid of experiments and collect a results table."""

from collections.abc import Sequence
from dataclasses import dataclass

from ncf.distributions import DemandDistribution
from ncf.formulations.base import Solver
from ncf.instance import Instance


@dataclass(frozen=True)
class ExperimentConfig:
    """The grid of settings to sweep.

    Attributes:
        instances: Named instances to run on.
        distributions: Named demand distributions.
        solvers: Solution methods to compare.
        sample_sizes: SAA sample sizes N to sweep.
        replications: SAA replications per setting.
        n_eval: Out-of-sample evaluation sample size.
        seed: Base seed for reproducibility.
    """

    instances: dict[str, Instance]
    distributions: dict[str, DemandDistribution]
    solvers: Sequence[Solver]
    sample_sizes: Sequence[int]
    replications: int
    n_eval: int
    seed: int


def run_experiments(config: ExperimentConfig) -> list[dict[str, object]]:
    """Run every (instance, distribution, solver, N) combination.

    Args:
        config: The experiment grid.

    Returns:
        One flat row (dict) per replication: the setting keys, objective, bound, runtime,
        out-of-sample cost, status. Easy to feed into `pandas.DataFrame` or write to CSV.
    """
    # TODO(you): nested loops over the config axes calling ncf.saa.run_saa; flatten each
    #   replication into a row dict. Optionally write rows to results/*.csv as you go so a
    #   crashed long run keeps partial output (add `results/` to .gitignore).
    raise NotImplementedError
