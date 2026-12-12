"""Experiment harness: run a grid of experiments and collect a flat results table.

Each row is one SAA replication of one setting (instance x distribution x solver x N). Rows are
plain dicts of scalars, so they feed straight into `pandas.DataFrame(rows)` or `write_csv`.

Common random numbers: the seed of a setting depends only on (config seed, instance name,
distribution name), never on the solver or N. So every solver sees the *same* training samples
and the *same* evaluation sample, and differences between rows reflect the methods rather than
sampling luck. A side effect is that for a given replication the size-N sample is a prefix of
the size-N' sample when N < N' (nested samples), which is a standard way to study convergence
in N but means results for different N are correlated.
"""

import csv
import math
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ncf.distributions import DemandDistribution
from ncf.evaluation import Evaluation
from ncf.formulations.base import Solver
from ncf.instance import Instance
from ncf.saa import run_saa
from ncf.solution import Solution

Row = dict[str, str | int | float]

# Per-edge build columns are named "build:<src>-><dest>" (assumes node ids don't contain "->").
_BUILD_PREFIX = "build:"
_EDGE_SEPARATOR = "->"


@dataclass(frozen=True)
class ExperimentConfig:
    """The grid of settings to sweep.

    Attributes:
        instances: Named instances to run on.
        distributions: Named demand distributions.
        solvers: Named, fully configured solvers. The name is the row label, so two
            `ExtensiveForm`s with different variants are told apart, e.g.
            {"ef_expected": ExtensiveForm(), "ef_cc": ExtensiveForm(variant=...)}.
        sample_sizes: SAA sample sizes N to sweep.
        replications: SAA replications per setting.
        n_eval: Out-of-sample evaluation sample size (0 skips evaluation).
        seed: Base seed for reproducibility.
        eval_tau: If set, every row reports the out-of-sample P(unmet > eval_tau * demand),
            whatever the solver's variant, so all rows are comparable.
        eval_epsilon: If set, every row reports the out-of-sample CVaR_eval_epsilon of the
            recourse cost.
    """

    instances: dict[str, Instance]
    distributions: dict[str, DemandDistribution]
    solvers: dict[str, Solver]
    sample_sizes: Sequence[int]
    replications: int
    n_eval: int
    seed: int
    eval_tau: float | None = None
    eval_epsilon: float | None = None


def run_experiments(
    config: ExperimentConfig, on_row: Callable[[Row], None] | None = None
) -> list[Row]:
    """Run every (instance, distribution, solver, N) combination.

    Args:
        config: The experiment grid.
        on_row: Optional callback invoked with each row as soon as its setting finishes
            (e.g. to print progress or append to a file during a long sweep).

    Returns:
        One flat row per replication. Columns:
            setting:   instance, distribution, solver, method, variant, param_<name> for each
                       variant parameter, n, replication, seed
            in-sample: status, objective, bound, runtime_s, units_built, build:<src>-><dest>
                       (capacity added on each edge; see `build_from_row`), info_<key> for
                       each entry of Solution.info, saa_feasible_replications, saa_objective_mean,
                       saa_objective_std_error (the last three repeat across a setting's
                       replications and only count feasible ones)
            evaluation (NaN when n_eval == 0 or the metric isn't configured): eval_n,
                       eval_mean, eval_std_error, eval_violation_probability,
                       eval_recourse_cvar
        A replication without a solution (e.g. status "infeasible") still gets a row, with NaN
        in-sample and evaluation values, so infeasibility rates can be read off the table.
    """
    rows: list[Row] = []
    for instance_name, instance in config.instances.items():
        for dist_name, dist in config.distributions.items():
            seed = _setting_seed(config.seed, instance_name, dist_name)
            for solver_name, solver in config.solvers.items():
                for n in config.sample_sizes:
                    result = run_saa(
                        instance, dist, solver, n, config.replications, config.n_eval, seed
                    )
                    setting: Row = {
                        "instance": instance_name,
                        "distribution": dist_name,
                        "solver": solver_name,
                        "method": solver.name,
                        **_variant_columns(solver),
                        "n": n,
                    }
                    for r, solution in enumerate(result.solutions):
                        row: Row = {
                            **setting,
                            "replication": r,
                            "seed": seed,
                            "status": result.statuses[r],
                            **_solution_columns(solution),
                            "saa_feasible_replications": result.feasible_replications,
                            "saa_objective_mean": result.objective_mean,
                            "saa_objective_std_error": result.objective_std_error,
                            **_evaluation_columns(result.evaluations[r], config),
                        }
                        rows.append(row)
                        if on_row is not None:
                            on_row(row)
    return rows


def write_csv(rows: Sequence[Row], path: str | Path) -> None:
    """Write rows to a CSV file, creating parent directories as needed.

    Columns are the union of all rows' keys, in order of first appearance; a row missing a
    column (e.g. a variant parameter another variant has) gets an empty cell.

    Args:
        rows: Rows as returned by `run_experiments`.
        path: Destination file.
    """
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: str | Path) -> list[Row]:
    """Read rows written by `write_csv`, restoring numbers.

    Integers come back as int, other numbers (including "nan") as float, and everything else
    as str; empty cells (columns a row didn't have) are omitted from that row.

    Args:
        path: A CSV file written by `write_csv`.

    Returns:
        The rows, in file order.
    """
    with Path(path).open(newline="") as f:
        return [
            {key: _parse_cell(value) for key, value in raw.items() if value != ""}
            for raw in csv.DictReader(f)
        ]


def build_column(edge: tuple[str, str]) -> str:
    """Name of the row column holding the capacity added on `edge`."""
    src, dest = edge
    return f"{_BUILD_PREFIX}{src}{_EDGE_SEPARATOR}{dest}"


def build_from_row(row: Row) -> dict[tuple[str, str], float]:
    """Recover a replication's build (capacity added per edge) from its row.

    Args:
        row: A row from `run_experiments` or `read_csv`.

    Returns:
        Units added per (src, dest) edge; empty for a replication without a solution.
    """
    build: dict[tuple[str, str], float] = {}
    for key, value in row.items():
        if key.startswith(_BUILD_PREFIX):
            src, dest = key.removeprefix(_BUILD_PREFIX).split(_EDGE_SEPARATOR, 1)
            build[(src, dest)] = float(value)
    return build


def _parse_cell(value: str) -> str | int | float:
    """Parse one CSV cell back to int, float, or str."""
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _setting_seed(base_seed: int, instance_name: str, dist_name: str) -> int:
    """Stable seed per (instance, distribution), independent of dict order and solver.

    Uses crc32 of the names rather than `hash()`, which is randomized per Python process.
    """
    entropy = [base_seed, zlib.crc32(instance_name.encode()), zlib.crc32(dist_name.encode())]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def _variant_columns(solver: Solver) -> Row:
    """Variant name and parameters, for solvers that have a `variant` (empty name otherwise)."""
    variant = getattr(solver, "variant", None)
    if variant is None:
        return {"variant": ""}
    params = {f"param_{k}": v for k, v in variant.parameters().items()}
    return {"variant": variant.name, **params}


def _solution_columns(solution: Solution | None) -> Row:
    """In-sample values of one replication (NaN when the solver found no solution)."""
    if solution is None:
        nan = math.nan
        return {"objective": nan, "bound": nan, "runtime_s": nan, "units_built": nan}
    return {
        "objective": solution.objective,
        "bound": solution.bound,
        "runtime_s": solution.runtime_s,
        "units_built": sum(solution.build.values()),
        **{build_column(edge): units for edge, units in solution.build.items()},
        **{f"info_{k}": v for k, v in solution.info.items()},
    }


def _evaluation_columns(evaluation: Evaluation | None, config: ExperimentConfig) -> Row:
    """Out-of-sample metrics for one replication (NaN when not evaluated or not configured)."""
    nan = math.nan
    if evaluation is None:
        return {
            "eval_n": 0,
            "eval_mean": nan,
            "eval_std_error": nan,
            "eval_violation_probability": nan,
            "eval_recourse_cvar": nan,
        }
    tau, epsilon = config.eval_tau, config.eval_epsilon
    return {
        "eval_n": evaluation.n,
        "eval_mean": evaluation.mean,
        "eval_std_error": evaluation.std_error,
        "eval_violation_probability": (
            evaluation.violation_probability(tau) if tau is not None else nan
        ),
        "eval_recourse_cvar": evaluation.recourse_cvar(epsilon) if epsilon is not None else nan,
    }
