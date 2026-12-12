import math

import numpy as np
import pytest

from ncf.distributions import IndependentLognormalDemand
from ncf.formulations.base import NoSolutionError
from ncf.formulations.extensive import ExtensiveForm
from ncf.instance import Commodity, Edge, Instance, Node
from ncf.saa import InvalidSAAConfigError, run_saa
from ncf.scenarios import ScenarioSet
from ncf.solution import Solution
from ncf.variants import ChanceConstrained

EDGE = ("a", "b")


@pytest.fixture
def instance() -> Instance:
    nodes = {"a": Node("a"), "b": Node("b")}
    edges = {EDGE: Edge("a", "b", 3.0, 1.0)}
    commodities = {"apples": Commodity("apples", "a", "b", 5.0)}
    return Instance(nodes, edges, commodities, budget=10.0)


@pytest.fixture
def dist(instance: Instance) -> IndependentLognormalDemand:
    return IndependentLognormalDemand(instance, {"apples": 4.0}, sigma=0.5)


class RecordingSolver:
    """Fake solver: objective = sample-average demand; remembers every scenario set it saw."""

    name = "recording"

    def __init__(self) -> None:
        self.seen: list[ScenarioSet] = []

    def solve(self, instance: Instance, scenarios: ScenarioSet) -> Solution:
        self.seen.append(scenarios)
        average = sum(s.probability * s.demand["apples"] for s in scenarios.scenarios)
        return Solution(
            build={EDGE: 0.0}, objective=average, bound=average, runtime_s=0.0, status="optimal"
        )


def _demands(scenarios: ScenarioSet) -> list[float]:
    return [s.demand["apples"] for s in scenarios.scenarios]


# --- Mechanics (fake solver, no Gurobi) ---


def test_runs_one_solve_per_replication_with_n_scenarios(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    solver = RecordingSolver()
    result = run_saa(instance, dist, solver, n=7, replications=4, n_eval=0, seed=0)

    assert len(result.solutions) == 4
    assert [len(s) for s in solver.seen] == [7, 7, 7, 7]
    assert result.evaluations == [None] * 4  # n_eval == 0 skips evaluation
    assert result.statuses == ["optimal"] * 4
    assert result.feasible_replications == 4


def test_replications_use_independent_samples(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    solver = RecordingSolver()
    run_saa(instance, dist, solver, n=5, replications=3, n_eval=0, seed=0)

    samples = [tuple(_demands(s)) for s in solver.seen]
    assert len(set(samples)) == 3


def test_same_seed_is_reproducible_and_different_seed_is_not(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    first = run_saa(instance, dist, RecordingSolver(), n=5, replications=3, n_eval=0, seed=7)
    again = run_saa(instance, dist, RecordingSolver(), n=5, replications=3, n_eval=0, seed=7)
    other = run_saa(instance, dist, RecordingSolver(), n=5, replications=3, n_eval=0, seed=8)

    objectives = [s.objective for s in first.solutions]
    assert objectives == [s.objective for s in again.solutions]
    assert objectives != [s.objective for s in other.solutions]


def test_adding_replications_keeps_earlier_ones(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    three = run_saa(instance, dist, RecordingSolver(), n=5, replications=3, n_eval=0, seed=0)
    five = run_saa(instance, dist, RecordingSolver(), n=5, replications=5, n_eval=0, seed=0)

    assert [s.objective for s in five.solutions[:3]] == [s.objective for s in three.solutions]


def test_objective_mean_and_std_error(instance: Instance, dist: IndependentLognormalDemand) -> None:
    result = run_saa(instance, dist, RecordingSolver(), n=5, replications=6, n_eval=0, seed=0)

    objectives = np.array([s.objective for s in result.solutions])
    assert result.objective_mean == pytest.approx(objectives.mean())
    assert result.objective_std_error == pytest.approx(objectives.std(ddof=1) / np.sqrt(6))


def test_single_replication_has_nan_std_error(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    result = run_saa(instance, dist, RecordingSolver(), n=5, replications=1, n_eval=0, seed=0)

    assert len(result.solutions) == 1
    assert math.isnan(result.objective_std_error)


@pytest.mark.parametrize(
    ("n", "replications", "n_eval"),
    [(0, 3, 0), (5, 0, 0), (5, 3, -1)],
)
def test_invalid_sizes_raise(
    instance: Instance,
    dist: IndependentLognormalDemand,
    n: int,
    replications: int,
    n_eval: int,
) -> None:
    with pytest.raises(InvalidSAAConfigError):
        run_saa(instance, dist, RecordingSolver(), n, replications, n_eval, seed=0)


# --- Integration with the real extensive form ---


def test_runs_with_extensive_form(instance: Instance, dist: IndependentLognormalDemand) -> None:
    result = run_saa(instance, dist, ExtensiveForm(), n=10, replications=3, n_eval=0, seed=0)

    assert len(result.solutions) == 3
    assert all(s.status == "optimal" for s in result.solutions)
    assert math.isfinite(result.objective_mean)
    assert result.objective_std_error >= 0.0


def test_evaluates_every_replication_on_one_shared_sample(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    result = run_saa(instance, dist, ExtensiveForm(), n=10, replications=3, n_eval=200, seed=0)

    evaluations = [e for e in result.evaluations if e is not None]
    assert len(evaluations) == 3
    assert all(e.n == 200 for e in evaluations)
    # Shared sample: identical demands across replications' evaluations.
    first = evaluations[0].total_demands
    assert all(np.array_equal(e.total_demands, first) for e in evaluations)
    # Out-of-sample cost estimates are finite and at least the build cost.
    assert all(math.isfinite(e.mean) and e.mean >= e.buildout_cost for e in evaluations)


# --- Replications without a solution ---


class FailingSolver(RecordingSolver):
    """Fake solver that raises NoSolutionError on the replications listed in `fail_on`."""

    def __init__(self, fail_on: set[int], error: Exception | None = None) -> None:
        super().__init__()
        self.fail_on = fail_on
        self.error = error
        self.calls = 0

    def solve(self, instance: Instance, scenarios: ScenarioSet) -> Solution:
        call = self.calls
        self.calls += 1
        if call in self.fail_on:
            raise self.error or NoSolutionError("no solution", status="infeasible")
        return super().solve(instance, scenarios)


def test_infeasible_replications_are_recorded_not_raised(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    result = run_saa(instance, dist, FailingSolver({1, 3}), n=5, replications=4, n_eval=0, seed=0)

    assert result.statuses == ["optimal", "infeasible", "optimal", "infeasible"]
    assert result.solutions[1] is None and result.solutions[3] is None
    assert result.feasible_replications == 2
    assert result.evaluations == [None] * 4


def test_objective_statistics_use_only_feasible_replications(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    result = run_saa(instance, dist, FailingSolver({0}), n=5, replications=4, n_eval=0, seed=0)

    feasible = np.array([s.objective for s in result.solutions if s is not None])
    assert len(feasible) == 3
    assert result.objective_mean == pytest.approx(feasible.mean())
    assert result.objective_std_error == pytest.approx(feasible.std(ddof=1) / np.sqrt(3))


def test_one_feasible_replication_has_nan_std_error(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    result = run_saa(instance, dist, FailingSolver({0, 1}), n=5, replications=3, n_eval=0, seed=0)

    assert math.isfinite(result.objective_mean)
    assert math.isnan(result.objective_std_error)


def test_all_infeasible_gives_nan_statistics(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    result = run_saa(
        instance, dist, FailingSolver({0, 1, 2}), n=5, replications=3, n_eval=0, seed=0
    )

    assert result.feasible_replications == 0
    assert math.isnan(result.objective_mean)
    assert math.isnan(result.objective_std_error)


def test_failed_replication_skips_evaluation_but_others_are_evaluated(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    result = run_saa(instance, dist, FailingSolver({1}), n=5, replications=3, n_eval=20, seed=0)

    assert result.evaluations[1] is None
    assert result.evaluations[0] is not None and result.evaluations[2] is not None


def test_other_solver_errors_still_propagate(
    instance: Instance, dist: IndependentLognormalDemand
) -> None:
    solver = FailingSolver({0}, error=RuntimeError("real bug"))
    with pytest.raises(RuntimeError):
        run_saa(instance, dist, solver, n=5, replications=2, n_eval=0, seed=0)


def test_real_infeasible_chance_constraint_is_recorded() -> None:
    # Capacity 1, no budget, every demand >= 2: no scenario can be fully served, so requiring
    # full service (tau = 0) in every scenario (epsilon = 0) is infeasible.
    nodes = {"a": Node("a"), "b": Node("b")}
    tight = Instance(
        nodes,
        {EDGE: Edge("a", "b", 1.0, 1.0)},
        {"apples": Commodity("apples", "a", "b", 5.0)},
        budget=0.0,
    )
    dist = IndependentLognormalDemand(tight, {"apples": 4.0}, sigma=0.0)  # demand exactly 4
    solver = ExtensiveForm(variant=ChanceConstrained(tau=0.0, epsilon=0.0))

    result = run_saa(tight, dist, solver, n=3, replications=2, n_eval=0, seed=0)

    assert result.statuses == ["infeasible", "infeasible"]
    assert result.feasible_replications == 0
