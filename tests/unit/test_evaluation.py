"""Tests for fixed-build evaluation.

Main toy: one edge a -> b with capacity 2, a build of 1 (so 3 units of capacity), buildout cost
1 per unit, penalty 3, and equiprobable demands 2, 4, 6:
    unmet  = max(d - 3, 0)          = 0, 1, 3
    Q_s    = 3 * unmet              = 0, 3, 9      (mean 4, so total cost 1 + 4 = 5)
    std(Q, ddof=1) = sqrt(21)  ->  std error = sqrt(21) / sqrt(3) = sqrt(7)
"""

import math

import numpy as np
import pytest

from ncf.evaluation import (
    Evaluation,
    InvalidBuildError,
    discrete_cvar,
    evaluate_out_of_sample,
    solve_recourse,
    solve_scenario_flows,
)
from ncf.formulations.extensive import ExtensiveForm
from ncf.instance import Commodity, Edge, Instance, Node, ScenarioMismatchError
from ncf.scenarios import Scenario, ScenarioSet
from ncf.variants import ChanceConstrained

TOL = 1e-6
EDGE = ("a", "b")
BUILD = {EDGE: 1.0}


def _edge_instance(budget: float = 10.0) -> Instance:
    nodes = {"a": Node("a"), "b": Node("b")}
    edges = {EDGE: Edge("a", "b", 2.0, 1.0)}
    return Instance(nodes, edges, {"apples": Commodity("apples", "a", "b", 3.0)}, budget)


def _demands(*demands: float) -> ScenarioSet:
    return ScenarioSet.equiprobable([{"apples": d} for d in demands])


@pytest.fixture
def toy_evaluation() -> Evaluation:
    return evaluate_out_of_sample(_edge_instance(), BUILD, _demands(2.0, 4.0, 6.0))


# --- Per-scenario outcomes and the cost estimate ---


def test_per_scenario_outcomes(toy_evaluation: Evaluation) -> None:
    assert toy_evaluation.n == 3
    assert toy_evaluation.recourse_costs == pytest.approx([0.0, 3.0, 9.0], abs=TOL)
    assert toy_evaluation.unmet_totals == pytest.approx([0.0, 1.0, 3.0], abs=TOL)
    assert toy_evaluation.total_demands == pytest.approx([2.0, 4.0, 6.0])
    assert toy_evaluation.buildout_cost == pytest.approx(1.0)


def test_mean_and_std_error(toy_evaluation: Evaluation) -> None:
    assert toy_evaluation.mean == pytest.approx(5.0, abs=TOL)
    assert toy_evaluation.std_error == pytest.approx(math.sqrt(7.0), abs=TOL)


def test_single_scenario_std_error_is_nan() -> None:
    evaluation = evaluate_out_of_sample(_edge_instance(), BUILD, _demands(6.0))
    assert math.isnan(evaluation.std_error)


def test_unequal_probabilities_weight_the_mean() -> None:
    scenarios = ScenarioSet([Scenario({"apples": 2.0}, 0.75), Scenario({"apples": 6.0}, 0.25)])
    evaluation = evaluate_out_of_sample(_edge_instance(), BUILD, scenarios)

    assert evaluation.mean == pytest.approx(1.0 + 0.25 * 9.0, abs=TOL)


# --- Risk metrics ---


# Service limits tau * D for D = 2, 4, 6 against unmet 0, 1, 3:
#   tau = 0:    limits 0, 0, 0       -> scenarios 2 and 3 violate -> 2/3
#   tau = 0.25: limits 0.5, 1, 1.5   -> only scenario 3 violates (1 <= 1 is fine) -> 1/3
#   tau = 0.5:  limits 1, 2, 3       -> none (3 <= 3 is fine) -> 0
@pytest.mark.parametrize(("tau", "expected"), [(0.0, 2 / 3), (0.25, 1 / 3), (0.5, 0.0)])
def test_violation_probability(toy_evaluation: Evaluation, tau: float, expected: float) -> None:
    assert toy_evaluation.violation_probability(tau) == pytest.approx(expected)


# Worst-first tail of Q = 0, 3, 9 (each 1/3): eps 1/3 -> 9; eps 2/3 -> (9 + 3)/2; eps 1 -> mean.
@pytest.mark.parametrize(("epsilon", "expected"), [(1 / 3, 9.0), (2 / 3, 6.0), (1.0, 4.0)])
def test_recourse_cvar(toy_evaluation: Evaluation, epsilon: float, expected: float) -> None:
    assert toy_evaluation.recourse_cvar(epsilon) == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize(
    ("epsilon", "expected"),
    [(0.25, 5.0), (0.5, 4.0), (0.75, 3.0), (1.0, 2.5)],  # same case as the add_cvar tests
)
def test_discrete_cvar_splits_atoms(epsilon: float, expected: float) -> None:
    values = np.array([1.0, 5.0, 3.0])
    probabilities = np.array([0.5, 0.25, 0.25])
    assert discrete_cvar(values, probabilities, epsilon) == pytest.approx(expected)


def test_invalid_risk_parameters_raise(toy_evaluation: Evaluation) -> None:
    for tau in (-0.1, 1.1):
        with pytest.raises(ValueError):
            toy_evaluation.violation_probability(tau)
    for epsilon in (0.0, 1.1):
        with pytest.raises(ValueError):
            toy_evaluation.recourse_cvar(epsilon)


# --- Recourse problem ---


def test_solve_recourse_single_scenario() -> None:
    assert solve_recourse(_edge_instance(), BUILD, Scenario({"apples": 6.0}, 1.0)) == (
        pytest.approx(9.0, abs=TOL)
    )


def test_recourse_routes_over_parallel_paths() -> None:
    # Diamond a->b->d / a->c->d, caps 3, no build: demand 7 leaves 1 unit unmet (penalty 10).
    nodes = {n: Node(n) for n in "abcd"}
    edges = {
        (s, t): Edge(s, t, 3.0, 1.0) for s, t in [("a", "b"), ("b", "d"), ("a", "c"), ("c", "d")]
    }
    instance = Instance(nodes, edges, {"x": Commodity("x", "a", "d", 10.0)}, budget=0.0)
    build = dict.fromkeys(edges, 0.0)

    assert solve_recourse(instance, build, Scenario({"x": 7.0}, 1.0)) == pytest.approx(10.0)


def test_build_over_budget_is_still_evaluated() -> None:
    # Evaluation scores a given build; the budget only constrains how a build is chosen.
    evaluation = evaluate_out_of_sample(_edge_instance(budget=0.0), BUILD, _demands(6.0))
    assert evaluation.recourse_costs == pytest.approx([9.0], abs=TOL)


def test_tiny_negative_build_is_clipped() -> None:
    evaluation = evaluate_out_of_sample(_edge_instance(), {EDGE: -1e-12}, _demands(2.0))
    assert evaluation.recourse_costs == pytest.approx([0.0], abs=TOL)


@pytest.mark.parametrize(
    "build", [{}, {EDGE: 1.0, ("b", "a"): 0.0}, {EDGE: -1.0}], ids=["missing", "extra", "negative"]
)
def test_invalid_build_raises(build: dict[tuple[str, str], float]) -> None:
    with pytest.raises(InvalidBuildError):
        evaluate_out_of_sample(_edge_instance(), build, _demands(2.0))


def test_mismatched_scenarios_raise() -> None:
    with pytest.raises(ScenarioMismatchError):
        evaluate_out_of_sample(_edge_instance(), BUILD, ScenarioSet.equiprobable([{"x": 1.0}]))


# --- Consistency with the solver ---


def test_in_sample_evaluation_reproduces_expected_cost_objective() -> None:
    # Re-scoring the SAA build on its own training scenarios must give back its objective.
    instance = _edge_instance()
    scenarios = _demands(1.0, 3.5, 5.0, 8.0)
    solution = ExtensiveForm().solve(instance, scenarios)

    evaluation = evaluate_out_of_sample(instance, solution.build, scenarios)

    assert evaluation.mean == pytest.approx(solution.objective, abs=TOL)


def test_chance_constrained_build_meets_epsilon_in_sample() -> None:
    # Penalty 3 > cost 1 would build to the median anyway; the chance constraint with tau = 0
    # and epsilon = 0.25 forces serving at least 3 of the 4 scenarios fully.
    instance = _edge_instance()
    scenarios = _demands(1.0, 3.5, 5.0, 8.0)
    solution = ExtensiveForm(variant=ChanceConstrained(tau=0.0, epsilon=0.25)).solve(
        instance, scenarios
    )

    evaluation = evaluate_out_of_sample(instance, solution.build, scenarios)

    assert evaluation.violation_probability(tau=0.0) <= 0.25 + TOL


# --- Scenario flows (for drawing a scenario's routing) ---


def _diamond() -> tuple[Instance, dict[tuple[str, str], float]]:
    """Diamond a->b->d / a->c->d, caps 3, commodity x from a to d with penalty 10."""
    nodes = {n: Node(n) for n in "abcd"}
    edges = {
        (s, t): Edge(s, t, 3.0, 1.0) for s, t in [("a", "b"), ("b", "d"), ("a", "c"), ("c", "d")]
    }
    instance = Instance(nodes, edges, {"x": Commodity("x", "a", "d", 10.0)}, budget=0.0)
    return instance, dict.fromkeys(edges, 0.0)


def test_scenario_flows_saturate_both_paths() -> None:
    instance, build = _diamond()
    recourse = solve_scenario_flows(instance, build, Scenario({"x": 7.0}, 1.0))

    for edge in instance.edges:
        assert recourse.edge_flow(edge) == pytest.approx(3.0, abs=TOL)
    assert recourse.unmet == pytest.approx({"x": 1.0}, abs=TOL)
    assert recourse.cost == pytest.approx(10.0, abs=TOL)


def test_scenario_flows_conserve_flow_and_respect_capacity() -> None:
    instance, build = _diamond()
    build[("a", "b")] = 2.0  # path a->b->d still capped at 3 by b->d
    recourse = solve_scenario_flows(instance, build, Scenario({"x": 4.0}, 1.0))

    into_d = recourse.edge_flow(("b", "d")) + recourse.edge_flow(("c", "d"))
    assert into_d + recourse.unmet["x"] == pytest.approx(4.0, abs=TOL)
    assert recourse.unmet["x"] == pytest.approx(0.0, abs=TOL)
    for edge, e in instance.edges.items():
        assert recourse.edge_flow(edge) <= e.capacity + build[edge] + TOL


def test_scenario_flows_per_commodity() -> None:
    nodes = {n: Node(n) for n in "ab"}
    instance = Instance(
        nodes,
        {EDGE: Edge("a", "b", 5.0, 1.0)},
        {"x": Commodity("x", "a", "b", 10.0), "y": Commodity("y", "a", "b", 1.0)},
        budget=0.0,
    )
    recourse = solve_scenario_flows(instance, {EDGE: 0.0}, Scenario({"x": 4.0, "y": 3.0}, 1.0))

    # Capacity 5 goes to the expensive commodity first: x fully served, y gets the last unit.
    assert recourse.edge_flow(EDGE, "x") == pytest.approx(4.0, abs=TOL)
    assert recourse.edge_flow(EDGE, "y") == pytest.approx(1.0, abs=TOL)
    assert recourse.edge_flow(EDGE) == pytest.approx(5.0, abs=TOL)
    assert recourse.unmet == pytest.approx({"x": 0.0, "y": 2.0}, abs=TOL)
    assert recourse.cost == pytest.approx(2.0, abs=TOL)


def test_scenario_flows_invalid_build_raises() -> None:
    instance, _ = _diamond()
    with pytest.raises(InvalidBuildError):
        solve_scenario_flows(instance, {("a", "b"): 1.0}, Scenario({"x": 1.0}, 1.0))
