"""Tests guiding the implementation of `ExtensiveForm`.

Every `solve` test uses a tiny instance whose optimum is worked out by hand (the reasoning is in
the comment above each case), so a failure points at a specific piece of the formulation.
Suggested implementation order: no-shortfall -> bottleneck -> buildout trade-off -> budget ->
commodity competition -> routing -> stochastic weighting -> invariants.
"""

import pytest

from ncf.formulations.base import NoSolutionError
from ncf.formulations.extensive import ExtensiveForm, InvalidSolverConfigError
from ncf.instance import Commodity, Edge, Instance, Node, ScenarioMismatchError
from ncf.scenarios import Scenario, ScenarioSet
from ncf.solution import Solution
from ncf.variants import ChanceConstrained

TOL = 1e-6


# --- Helpers ---


def _line_instance(
    capacities: list[float],
    buildout_costs: list[float],
    penalty: float,
    budget: float,
) -> Instance:
    """Line network n0 -> n1 -> ... -> nk with one commodity "apples" from n0 to nk."""
    node_ids = [f"n{i}" for i in range(len(capacities) + 1)]
    nodes = {i: Node(i) for i in node_ids}
    edges = {}
    for i, (cap, cost) in enumerate(zip(capacities, buildout_costs, strict=True)):
        edge = Edge(node_ids[i], node_ids[i + 1], cap, cost)
        edges[edge.key] = edge
    apples = Commodity("apples", node_ids[0], node_ids[-1], penalty)
    return Instance(nodes=nodes, edges=edges, commodities={"apples": apples}, budget=budget)


def _apple_scenarios(demands: list[float], probs: list[float] | None = None) -> ScenarioSet:
    """Scenarios over the single commodity "apples" (equiprobable unless probs given)."""
    if probs is None:
        return ScenarioSet.equiprobable([{"apples": d} for d in demands])
    return ScenarioSet([Scenario({"apples": d}, p) for d, p in zip(demands, probs, strict=True)])


def _solve(instance: Instance, scenarios: ScenarioSet) -> Solution:
    return ExtensiveForm().solve(instance, scenarios)


def _units_built(solution: Solution) -> float:
    return sum(solution.build.values())


# --- Configuration (already implemented in __init__) ---


def test_name_is_extensive() -> None:
    assert ExtensiveForm().name == "extensive"


def test_config_defaults_and_storage() -> None:
    default = ExtensiveForm()
    assert default.time_limit_s is None
    assert default.output_flag is False

    configured = ExtensiveForm(time_limit_s=30.0, output_flag=True)
    assert configured.time_limit_s == 30.0
    assert configured.output_flag is True


def test_negative_time_limit_raises() -> None:
    with pytest.raises(InvalidSolverConfigError):
        ExtensiveForm(time_limit_s=-1.0)


# --- Hand-computed optima, single commodity ---
# Each row: (capacities, buildout costs, penalty, budget, demands, probs,
#            expected build per edge, expected objective)
#
# no_shortfall: capacity 10 >= demand 4 in both scenarios -> nothing to build, nothing unmet.
#   objective 0, build 0.
# bottleneck_no_budget: line caps (3, 5), demand 5, budget 0. The cap-3 edge limits flow to 3,
#   unmet 2 * penalty 2 = 4. Tests that the *minimum* capacity along the path binds.
# build_pays_off: cap 2, cost 1, penalty 3, demand 5. A unit built (1) saves a unit unmet (3),
#   so build exactly 3 (more is wasted). objective = 3*1 = 3.
# build_does_not_pay: cap 2, cost 4, penalty 3, demand 5. Building 3 costs 12 > leaving 3 unmet
#   (9). build 0, objective 9.
# budget_binds: as build_pays_off but budget 2 (units of capacity, not cost). Build 2 (cost 2),
#   unmet 1 * 3 = 3 -> objective 5.
# stochastic_hedge: cap 0, cost 2, penalty 3, demand 2 or 6 (50/50). Units 1-2 save 3 each
#   (needed in both scenarios) > cost 2 -> build. Units 3-6 save 3*0.5 = 1.5 < 2 -> don't.
#   Build 2 (cost 4) + 0.5 * (4 unmet * 3 = 12) = 10. (Build 0 -> 12, build 6 -> 12.)
# stochastic_weights: same as above but P(demand 6) = 0.25: build 2 (cost 4) + 0.25 * 12 = 7.
#   Checks probabilities are used as weights, not treated as uniform.
SINGLE_EDGE = ("n0", "n1")

SINGLE_COMMODITY_CASES = [
    pytest.param(
        [10.0, 10.0], [1.0, 1.0], 5.0, 100.0, [4.0, 4.0], None,
        {("n0", "n1"): 0.0, ("n1", "n2"): 0.0}, 0.0,
        id="no_shortfall",
    ),
    pytest.param(
        [3.0, 5.0], [1.0, 1.0], 2.0, 0.0, [5.0], None,
        {("n0", "n1"): 0.0, ("n1", "n2"): 0.0}, 4.0,
        id="bottleneck_no_budget",
    ),
    pytest.param(
        [2.0], [1.0], 3.0, 100.0, [5.0], None,
        {SINGLE_EDGE: 3.0}, 3.0,
        id="build_pays_off",
    ),
    pytest.param(
        [2.0], [4.0], 3.0, 100.0, [5.0], None,
        {SINGLE_EDGE: 0.0}, 9.0,
        id="build_does_not_pay",
    ),
    pytest.param(
        [2.0], [1.0], 3.0, 2.0, [5.0], None,
        {SINGLE_EDGE: 2.0}, 5.0,
        id="budget_binds",
    ),
    pytest.param(
        [0.0], [2.0], 3.0, 100.0, [2.0, 6.0], None,
        {SINGLE_EDGE: 2.0}, 10.0,
        id="stochastic_hedge",
    ),
    pytest.param(
        [0.0], [2.0], 3.0, 100.0, [2.0, 6.0], [0.75, 0.25],
        {SINGLE_EDGE: 2.0}, 7.0,
        id="stochastic_weights",
    ),
]  # fmt: skip


CASE_ARGNAMES = (
    "capacities",
    "costs",
    "penalty",
    "budget",
    "demands",
    "probs",
    "exp_build",
    "exp_obj",
)


@pytest.mark.parametrize(CASE_ARGNAMES, SINGLE_COMMODITY_CASES)
def test_single_commodity_hand_computed_optimum(
    capacities: list[float],
    costs: list[float],
    penalty: float,
    budget: float,
    demands: list[float],
    probs: list[float] | None,
    exp_build: dict[tuple[str, str], float],
    exp_obj: float,
) -> None:
    instance = _line_instance(capacities, costs, penalty, budget)
    solution = _solve(instance, _apple_scenarios(demands, probs))

    assert solution.objective == pytest.approx(exp_obj, abs=TOL)
    assert solution.build == pytest.approx(exp_build, abs=TOL)


# budget_split_across_edges: line caps (1, 1), costs (1, 3), penalty 10, demand 5, budget 4 UNITS.
#   Flow is limited by the *smaller* capacity, so both edges must grow together by t, using 2t
#   units of budget -> t = 4/2 = 2. Each t costs 1 + 3 = 4 <= saving 10, so the budget is spent
#   in full. Flow 3, unmet 2 * 10 = 20, buildout cost 2*1 + 2*3 = 8 -> objective 28.
#   (Budget limits units; cost differs per edge and only shows up in the objective.)
def test_budget_split_across_edges() -> None:
    instance = _line_instance([1.0, 1.0], [1.0, 3.0], penalty=10.0, budget=4.0)
    solution = _solve(instance, _apple_scenarios([5.0]))

    assert solution.build == pytest.approx({("n0", "n1"): 2.0, ("n1", "n2"): 2.0}, abs=TOL)
    assert solution.objective == pytest.approx(28.0, abs=TOL)


# --- Multiple commodities and routing ---


# commodities_compete_for_capacity: one edge a->b, cap 4, no budget. "hi" (penalty 5, demand 3)
#   and "lo" (penalty 2, demand 3) share it. Optimal: ship all 3 of hi, 1 of lo; lo unmet 2 * 2 = 4.
#   Tests that the capacity row sums over commodities and the higher penalty gets priority.
def test_commodities_compete_for_capacity() -> None:
    nodes = {"a": Node("a"), "b": Node("b")}
    edge = Edge("a", "b", 4.0, 1.0)
    commodities = {
        "hi": Commodity("hi", "a", "b", 5.0),
        "lo": Commodity("lo", "a", "b", 2.0),
    }
    instance = Instance(nodes, {edge.key: edge}, commodities, budget=0.0)
    scenarios = ScenarioSet.equiprobable([{"hi": 3.0, "lo": 3.0}])

    solution = _solve(instance, scenarios)

    assert solution.objective == pytest.approx(4.0, abs=TOL)
    assert solution.build == pytest.approx({("a", "b"): 0.0}, abs=TOL)


# commodities_flow_in_opposite_directions: a->b cap 3 carries "east", b->a cap 3 carries "west".
#   Different directed edges don't share capacity, so both are fully served. objective 0.
def test_opposite_direction_commodities_do_not_share_capacity() -> None:
    nodes = {"a": Node("a"), "b": Node("b")}
    edges = {
        ("a", "b"): Edge("a", "b", 3.0, 1.0),
        ("b", "a"): Edge("b", "a", 3.0, 1.0),
    }
    commodities = {
        "east": Commodity("east", "a", "b", 5.0),
        "west": Commodity("west", "b", "a", 5.0),
    }
    instance = Instance(nodes, edges, commodities, budget=0.0)
    scenarios = ScenarioSet.equiprobable([{"east": 3.0, "west": 3.0}])

    assert _solve(instance, scenarios).objective == pytest.approx(0.0, abs=TOL)


# diamond: a->b->d and a->c->d, every edge cap 3, penalty 10, budget 0.
#   Demand 6 splits 3 + 3 over the two paths -> objective 0 (flow must be allowed to split).
#   Demand 7 -> 1 unit unmet * 10 -> objective 10.
@pytest.mark.parametrize(("demand", "expected"), [(6.0, 0.0), (7.0, 10.0)])
def test_flow_splits_across_parallel_paths(demand: float, expected: float) -> None:
    nodes = {n: Node(n) for n in "abcd"}
    edges = {
        (s, t): Edge(s, t, 3.0, 1.0) for s, t in [("a", "b"), ("b", "d"), ("a", "c"), ("c", "d")]
    }
    instance = Instance(nodes, edges, {"x": Commodity("x", "a", "d", 10.0)}, budget=0.0)
    scenarios = ScenarioSet.equiprobable([{"x": demand}])

    assert _solve(instance, scenarios).objective == pytest.approx(expected, abs=TOL)


# transit_through_intermediate_node: a->b->c with commodity b->c ("local") and a->c ("through").
#   Edge b->c (cap 4) is shared; edge a->b (cap 10) is used only by "through". Both penalty 1,
#   demands 3 each, budget 0: b->c carries 4 total, 2 unmet * 1 = 2. Tests balance constraints
#   at a node that is neither producer nor consumer of "through" (flow passes straight through).
def test_transit_flow_and_shared_downstream_edge() -> None:
    nodes = {n: Node(n) for n in "abc"}
    edges = {("a", "b"): Edge("a", "b", 10.0, 1.0), ("b", "c"): Edge("b", "c", 4.0, 1.0)}
    commodities = {
        "local": Commodity("local", "b", "c", 1.0),
        "through": Commodity("through", "a", "c", 1.0),
    }
    instance = Instance(nodes, edges, commodities, budget=0.0)
    scenarios = ScenarioSet.equiprobable([{"local": 3.0, "through": 3.0}])

    assert _solve(instance, scenarios).objective == pytest.approx(2.0, abs=TOL)


# --- Solution contents, for any instance ---


@pytest.mark.parametrize(CASE_ARGNAMES, SINGLE_COMMODITY_CASES)
def test_solution_metadata_is_consistent(
    capacities: list[float],
    costs: list[float],
    penalty: float,
    budget: float,
    demands: list[float],
    probs: list[float] | None,
    exp_build: dict[tuple[str, str], float],
    exp_obj: float,
) -> None:
    instance = _line_instance(capacities, costs, penalty, budget)

    solution = _solve(instance, _apple_scenarios(demands, probs))

    assert solution.status == "optimal"
    assert solution.runtime_s >= 0.0
    # Exact solve: proven bound meets the objective.
    assert solution.bound == pytest.approx(solution.objective, abs=TOL)
    # One build entry per edge, nonnegative, within budget.
    assert set(solution.build) == set(instance.edges)
    assert all(units >= -TOL for units in solution.build.values())
    assert _units_built(solution) <= instance.budget + TOL


# --- Invariants of the deterministic equivalent ---


def _stochastic_instance_and_scenarios() -> tuple[Instance, ScenarioSet]:
    instance = _line_instance([1.0, 2.0], [1.0, 2.0], penalty=6.0, budget=10.0)
    return instance, _apple_scenarios([1.0, 3.0, 5.0, 8.0], [0.1, 0.4, 0.3, 0.2])


def test_scenario_order_does_not_matter() -> None:
    instance, scenarios = _stochastic_instance_and_scenarios()
    reversed_set = ScenarioSet(list(reversed(scenarios.scenarios)))

    assert _solve(instance, reversed_set).objective == pytest.approx(
        _solve(instance, scenarios).objective, abs=TOL
    )


def test_duplicated_scenarios_with_split_probability_do_not_change_objective() -> None:
    instance, scenarios = _stochastic_instance_and_scenarios()
    doubled = ScenarioSet([Scenario(s.demand, s.probability / 2) for s in scenarios.scenarios] * 2)

    assert _solve(instance, doubled).objective == pytest.approx(
        _solve(instance, scenarios).objective, abs=TOL
    )


def test_zero_probability_scenario_is_ignored() -> None:
    instance, scenarios = _stochastic_instance_and_scenarios()
    with_extra = ScenarioSet([*scenarios.scenarios, Scenario({"apples": 1000.0}, 0.0)])

    assert _solve(instance, with_extra).objective == pytest.approx(
        _solve(instance, scenarios).objective, abs=TOL
    )


def test_zero_demand_scenario_costs_nothing() -> None:
    instance = _line_instance([2.0], [1.0], penalty=3.0, budget=100.0)

    solution = _solve(instance, _apple_scenarios([0.0]))

    assert solution.objective == pytest.approx(0.0, abs=TOL)
    assert solution.build == pytest.approx({SINGLE_EDGE: 0.0}, abs=TOL)


def test_larger_budget_never_increases_objective() -> None:
    _, scenarios = _stochastic_instance_and_scenarios()
    objectives = [
        _solve(_line_instance([1.0, 2.0], [1.0, 2.0], 6.0, budget), scenarios).objective
        for budget in (0.0, 2.0, 5.0, 10.0, 100.0)
    ]

    assert all(a >= b - TOL for a, b in zip(objectives, objectives[1:], strict=False))


def test_solving_twice_gives_same_objective() -> None:
    instance, scenarios = _stochastic_instance_and_scenarios()
    solver = ExtensiveForm()

    first = solver.solve(instance, scenarios)
    second = solver.solve(instance, scenarios)

    assert first.objective == pytest.approx(second.objective, abs=TOL)


# --- Scenario compatibility (solve must call instance.validate_scenarios first) ---


def test_scenario_missing_a_commodity_raises() -> None:
    instance = _line_instance([2.0], [1.0], penalty=3.0, budget=100.0)
    scenarios = ScenarioSet.equiprobable([{"bananas": 5.0}])

    with pytest.raises(ScenarioMismatchError):
        _solve(instance, scenarios)


def test_scenario_with_extra_commodity_raises() -> None:
    instance = _line_instance([2.0], [1.0], penalty=3.0, budget=100.0)
    scenarios = ScenarioSet.equiprobable([{"apples": 5.0, "bananas": 5.0}])

    with pytest.raises(ScenarioMismatchError):
        _solve(instance, scenarios)


# --- No solution ---


def test_infeasible_model_raises_no_solution_error_with_status() -> None:
    # Capacity 2, no budget, demand 5: requiring full service in every scenario is impossible.
    instance = _line_instance([2.0], [1.0], penalty=3.0, budget=0.0)
    solver = ExtensiveForm(variant=ChanceConstrained(tau=0.0, epsilon=0.0))

    with pytest.raises(NoSolutionError) as excinfo:
        solver.solve(instance, _apple_scenarios([5.0]))

    assert excinfo.value.status == "infeasible"
