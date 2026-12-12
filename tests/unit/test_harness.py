import csv
import math
from pathlib import Path

import pytest

from ncf.distributions import IndependentLognormalDemand
from ncf.formulations.base import NoSolutionError, Solver
from ncf.formulations.extensive import ExtensiveForm
from ncf.harness import (
    ExperimentConfig,
    Row,
    build_column,
    build_from_row,
    read_csv,
    run_experiments,
    write_csv,
)
from ncf.instance import Commodity, Edge, Instance, Node
from ncf.scenarios import ScenarioSet
from ncf.solution import Solution
from ncf.variants import ChanceConstrained, MeanCVaR

EDGE = ("a", "b")


def _instance(capacity: float = 3.0) -> Instance:
    nodes = {"a": Node("a"), "b": Node("b")}
    edges = {EDGE: Edge("a", "b", capacity, 1.0)}
    return Instance(nodes, edges, {"apples": Commodity("apples", "a", "b", 5.0)}, budget=10.0)


class RecordingSolver:
    """Fake solver (no Gurobi): objective = sample-average demand; records the samples it saw."""

    name = "recording"

    def __init__(self) -> None:
        self.seen: list[list[float]] = []

    def solve(self, instance: Instance, scenarios: ScenarioSet) -> Solution:
        demands = [s.demand["apples"] for s in scenarios.scenarios]
        self.seen.append(demands)
        average = sum(demands) / len(demands)
        return Solution(
            build={EDGE: 0.0},
            objective=average,
            bound=average,
            runtime_s=0.0,
            status="optimal",
            info={"iterations": 1.0},
        )


def _config(
    solvers: dict[str, Solver],
    *,
    instances: dict[str, Instance] | None = None,
    sample_sizes: tuple[int, ...] = (3, 5),
    replications: int = 2,
    n_eval: int = 0,
    seed: int = 0,
    eval_tau: float | None = None,
    eval_epsilon: float | None = None,
) -> ExperimentConfig:
    instances = instances if instances is not None else {"toy": _instance()}
    first = next(iter(instances.values()))
    dist = IndependentLognormalDemand(first, {"apples": 4.0}, sigma=0.5)
    return ExperimentConfig(
        instances=instances,
        distributions={"lognormal": dist},
        solvers=solvers,
        sample_sizes=sample_sizes,
        replications=replications,
        n_eval=n_eval,
        seed=seed,
        eval_tau=eval_tau,
        eval_epsilon=eval_epsilon,
    )


# --- Grid mechanics (fake solver) ---


def test_one_row_per_setting_and_replication() -> None:
    config = _config({"s1": RecordingSolver(), "s2": RecordingSolver()}, replications=3)
    rows = run_experiments(config)

    # 1 instance x 1 distribution x 2 solvers x 2 sizes x 3 replications
    assert len(rows) == 12
    settings = {(r["solver"], r["n"], r["replication"]) for r in rows}
    assert len(settings) == 12


def test_setting_and_in_sample_columns() -> None:
    row = run_experiments(_config({"fake": RecordingSolver()}))[0]

    assert row["instance"] == "toy"
    assert row["distribution"] == "lognormal"
    assert row["solver"] == "fake"
    assert row["method"] == "recording"
    assert row["variant"] == ""  # the fake solver has no variant
    assert row["status"] == "optimal"
    assert row["units_built"] == 0.0
    assert row["info_iterations"] == 1.0
    assert row["eval_n"] == 0
    assert math.isnan(float(row["eval_mean"]))
    assert row["saa_feasible_replications"] == 2


def test_saa_aggregates_repeat_across_a_settings_replications() -> None:
    rows = [r for r in run_experiments(_config({"fake": RecordingSolver()})) if r["n"] == 5]

    objectives = [float(r["objective"]) for r in rows]
    assert all(r["saa_objective_mean"] == pytest.approx(sum(objectives) / 2) for r in rows)


def test_all_solvers_see_the_same_samples() -> None:
    first, second = RecordingSolver(), RecordingSolver()
    run_experiments(_config({"first": first, "second": second}))

    assert first.seen == second.seen


def test_samples_are_nested_across_sample_sizes() -> None:
    solver = RecordingSolver()
    run_experiments(_config({"fake": solver}, sample_sizes=(3, 5), replications=1))

    small, large = solver.seen
    assert large[:3] == small


def test_results_are_reproducible_and_seed_dependent() -> None:
    def objectives(seed: int) -> list[float]:
        rows = run_experiments(_config({"fake": RecordingSolver()}, seed=seed))
        return [float(r["objective"]) for r in rows]

    assert objectives(0) == objectives(0)
    assert objectives(0) != objectives(1)


def test_instance_seed_does_not_depend_on_dict_order() -> None:
    a, b = _instance(3.0), _instance(4.0)
    forward = run_experiments(_config({"fake": RecordingSolver()}, instances={"a": a, "b": b}))
    backward = run_experiments(_config({"fake": RecordingSolver()}, instances={"b": b, "a": a}))

    def by_instance(rows: list[Row]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for r in rows:
            out.setdefault(str(r["instance"]), []).append(float(r["objective"]))
        return out

    assert by_instance(forward) == by_instance(backward)


def test_on_row_is_called_for_every_row() -> None:
    seen: list[Row] = []
    rows = run_experiments(_config({"fake": RecordingSolver()}), on_row=seen.append)

    assert seen == rows


# --- With the real extensive form ---


def test_variants_are_labelled_and_parameterized() -> None:
    solvers: dict[str, Solver] = {
        "ef_expected": ExtensiveForm(),
        "ef_cc": ExtensiveForm(variant=ChanceConstrained(tau=0.1, epsilon=0.2)),
        "ef_meancvar": ExtensiveForm(variant=MeanCVaR(epsilon=0.2, lam=0.5)),
    }
    rows = run_experiments(_config(solvers, sample_sizes=(5,), replications=1))
    by_solver = {r["solver"]: r for r in rows}

    assert by_solver["ef_expected"]["variant"] == "expected_cost"
    assert "param_tau" not in by_solver["ef_expected"]
    assert by_solver["ef_cc"]["variant"] == "chance_constrained"
    assert by_solver["ef_cc"]["param_tau"] == 0.1
    assert by_solver["ef_cc"]["param_epsilon"] == 0.2
    assert by_solver["ef_meancvar"]["param_lam"] == 0.5
    assert all(r["method"] == "extensive" and r["status"] == "optimal" for r in rows)


def test_evaluation_columns_when_evaluating() -> None:
    config = _config(
        {"ef": ExtensiveForm()},
        sample_sizes=(5,),
        replications=2,
        n_eval=100,
        eval_tau=0.1,
        eval_epsilon=0.2,
    )
    rows = run_experiments(config)

    for row in rows:
        assert row["eval_n"] == 100
        assert math.isfinite(float(row["eval_mean"]))
        assert 0.0 <= float(row["eval_violation_probability"]) <= 1.0
        assert float(row["eval_recourse_cvar"]) >= 0.0


def test_unconfigured_risk_metrics_are_nan() -> None:
    rows = run_experiments(
        _config({"ef": ExtensiveForm()}, sample_sizes=(5,), replications=1, n_eval=50)
    )

    assert math.isfinite(float(rows[0]["eval_mean"]))
    assert math.isnan(float(rows[0]["eval_violation_probability"]))
    assert math.isnan(float(rows[0]["eval_recourse_cvar"]))


# --- CSV output ---


def test_write_csv_uses_union_of_columns(tmp_path: Path) -> None:
    rows: list[Row] = [
        {"solver": "a", "objective": 1.5},
        {"solver": "b", "objective": 2.0, "param_tau": 0.1},
    ]
    path = tmp_path / "nested" / "results.csv"

    write_csv(rows, path)

    with path.open() as f:
        read = list(csv.DictReader(f))
    assert list(read[0]) == ["solver", "objective", "param_tau"]
    assert read[0]["param_tau"] == ""
    assert read[1] == {"solver": "b", "objective": "2.0", "param_tau": "0.1"}


# --- Replications without a solution ---


class InfeasibleOnFirstCall(RecordingSolver):
    """Fake solver whose first call raises NoSolutionError (status "infeasible")."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def solve(self, instance: Instance, scenarios: ScenarioSet) -> Solution:
        self.calls += 1
        if self.calls == 1:
            raise NoSolutionError("no solution", status="infeasible")
        return super().solve(instance, scenarios)


def test_infeasible_replication_gets_a_row_with_nan_values() -> None:
    config = _config(
        {"flaky": InfeasibleOnFirstCall()}, sample_sizes=(5,), replications=2, n_eval=20
    )
    rows = run_experiments(config)

    failed, ok = rows
    assert failed["status"] == "infeasible"
    for column in ("objective", "bound", "runtime_s", "units_built", "eval_mean"):
        assert math.isnan(float(failed[column]))
    assert failed["eval_n"] == 0
    assert ok["status"] == "optimal"
    assert ok["eval_n"] == 20
    # Setting-level aggregates count only the feasible replication.
    assert failed["saa_feasible_replications"] == ok["saa_feasible_replications"] == 1
    assert failed["saa_objective_mean"] == pytest.approx(float(ok["objective"]))


def test_infeasible_rows_do_not_stop_the_sweep() -> None:
    solvers: dict[str, Solver] = {"flaky": InfeasibleOnFirstCall(), "fine": RecordingSolver()}
    rows = run_experiments(_config(solvers, sample_sizes=(3, 5), replications=2))

    assert len(rows) == 8
    assert [r["status"] for r in rows].count("infeasible") == 1


# --- Build columns and reading results back ---


def test_rows_carry_the_build_per_edge() -> None:
    rows = run_experiments(_config({"recording": RecordingSolver()}, replications=1))

    assert build_column(EDGE) == "build:a->b"
    assert all(row["build:a->b"] == 0.0 for row in rows)
    assert build_from_row(rows[0]) == {EDGE: 0.0}


def test_infeasible_row_has_no_build() -> None:
    rows = run_experiments(_config({"infeasible": InfeasibleOnFirstCall()}, replications=1))

    assert build_from_row(rows[0]) == {}
    assert build_from_row(rows[1]) == {EDGE: 0.0}


def test_read_csv_round_trips_types(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    rows: list[Row] = [
        {"solver": "a", "n": 10, "objective": 1.5, "build:a->b": 2.0},
        {"solver": "b", "n": 20, "objective": math.nan, "extra": "x"},
    ]
    write_csv(rows, path)
    back = read_csv(path)

    assert back[0] == {"solver": "a", "n": 10, "objective": 1.5, "build:a->b": 2.0}
    assert isinstance(back[0]["n"], int)
    assert back[1]["solver"] == "b" and back[1]["extra"] == "x"
    assert math.isnan(float(back[1]["objective"]))
    assert "build:a->b" not in back[1]  # empty cells are dropped
    assert build_from_row(back[0]) == {EDGE: 2.0}
