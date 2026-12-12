"""Tests guiding the implementation of the problem variants in `ncf.variants`.

All solve tests use one edge n0 -> n1 with capacity 0, one commodity "apples", a large budget,
and two equiprobable demand scenarios (2 and 6). Expected values were worked out by hand and
cross-checked by brute force over the single decision (units built). Implementation order:
parameter validation -> ChanceConstrained -> CVaRChanceApproximation -> MeanCVaR.
"""

import gurobipy as gp
import pytest
from gurobipy import GRB

from ncf.formulations.extensive import ExtensiveForm
from ncf.instance import Commodity, Edge, Instance, Node
from ncf.scenarios import Scenario, ScenarioSet
from ncf.variants import (
    ChanceConstrained,
    CVaRChanceApproximation,
    ExpectedCost,
    InvalidVariantParameterError,
    MeanCVaR,
    ProblemVariant,
    add_cvar,
)

TOL = 1e-6
EDGE = ("n0", "n1")


def _instance(buildout_cost: float, penalty: float) -> Instance:
    nodes = {"n0": Node("n0"), "n1": Node("n1")}
    edges = {EDGE: Edge("n0", "n1", 0.0, buildout_cost)}
    commodities = {"apples": Commodity("apples", "n0", "n1", penalty)}
    return Instance(nodes, edges, commodities, budget=100.0)


def _scenarios() -> ScenarioSet:
    return ScenarioSet.equiprobable([{"apples": 2.0}, {"apples": 6.0}])


def _solve(instance: Instance, variant: ProblemVariant) -> tuple[float, float]:
    """Return (units built on the single edge, objective)."""
    solution = ExtensiveForm(variant=variant).solve(instance, _scenarios())
    return solution.build[EDGE], solution.objective


# --- Names, parameters, defaults (these pass once the stubs exist) ---


def test_default_variant_is_expected_cost() -> None:
    assert isinstance(ExtensiveForm().variant, ExpectedCost)


def test_variant_names_and_parameters() -> None:
    assert ExpectedCost().name == "expected_cost"
    assert ExpectedCost().parameters() == {}
    assert ChanceConstrained(0.1, 0.05).parameters() == {"tau": 0.1, "epsilon": 0.05}
    assert CVaRChanceApproximation(0.1, 0.05).parameters() == {"tau": 0.1, "epsilon": 0.05}
    assert MeanCVaR(0.05, 0.3).parameters() == {"epsilon": 0.05, "lam": 0.3}
    names = {
        ExpectedCost().name,
        ChanceConstrained(0.1, 0.05).name,
        CVaRChanceApproximation(0.1, 0.05).name,
        MeanCVaR(0.05, 0.3).name,
    }
    assert len(names) == 4


def test_explicit_expected_cost_matches_default() -> None:
    instance = _instance(buildout_cost=2.0, penalty=3.0)
    default = ExtensiveForm().solve(instance, _scenarios())
    explicit = ExtensiveForm(variant=ExpectedCost()).solve(instance, _scenarios())

    assert explicit.objective == pytest.approx(default.objective, abs=TOL)
    assert explicit.objective == pytest.approx(10.0, abs=TOL)  # build 2 (see test_extensive)


# --- Parameter validation ---


@pytest.mark.parametrize("tau", [-0.1, 1.1])
def test_tau_outside_unit_interval_raises(tau: float) -> None:
    with pytest.raises(InvalidVariantParameterError):
        ChanceConstrained(tau, 0.1)
    with pytest.raises(InvalidVariantParameterError):
        CVaRChanceApproximation(tau, 0.1)


@pytest.mark.parametrize("epsilon", [-0.1, 1.1])
def test_epsilon_outside_unit_interval_raises(epsilon: float) -> None:
    with pytest.raises(InvalidVariantParameterError):
        ChanceConstrained(0.1, epsilon)
    with pytest.raises(InvalidVariantParameterError):
        CVaRChanceApproximation(0.1, epsilon)
    with pytest.raises(InvalidVariantParameterError):
        MeanCVaR(epsilon, 0.5)


def test_zero_epsilon_invalid_for_cvar_variants_but_valid_for_chance() -> None:
    ChanceConstrained(0.1, 0.0)  # "never violate" is a legitimate chance constraint
    with pytest.raises(InvalidVariantParameterError):
        CVaRChanceApproximation(0.1, 0.0)  # would divide by epsilon
    with pytest.raises(InvalidVariantParameterError):
        MeanCVaR(0.0, 0.5)


@pytest.mark.parametrize("lam", [-0.1, 1.1])
def test_lambda_outside_unit_interval_raises(lam: float) -> None:
    with pytest.raises(InvalidVariantParameterError):
        MeanCVaR(0.5, lam)


# --- ChanceConstrained: P(unmet <= tau * demand) >= 1 - epsilon ---
# Instance: cost 1, penalty 0.5. Unconstrained optimum builds 0 (objective 2.0).
#   (tau=1, eps=1):   constraint is vacuous            -> build 0, objective 2.0
#   (tau=0, eps=.5):  fully serve one scenario (the cheap one, demand 2) -> build 2,
#                     cost 2 + 0.5 * (4 unmet * 0.5) = 3.0
#   (tau=0, eps=.4):  can't afford violating either scenario -> build 6, objective 6.0
#   (tau=.5, eps=.5): scenario 1 may leave 1 unmet -> build 1, 1 + .5*(.5) + .5*(5*.5) = 2.5
#   (tau=.5, eps=.4): both must meet their limit; scenario 2 may leave 3 -> build 3,
#                     3 + .5*(3*.5) = 3.75
@pytest.mark.parametrize(
    ("tau", "epsilon", "exp_build", "exp_obj"),
    [
        (1.0, 1.0, 0.0, 2.0),
        (0.0, 0.5, 2.0, 3.0),
        (0.0, 0.4, 6.0, 6.0),
        (0.5, 0.5, 1.0, 2.5),
        (0.5, 0.4, 3.0, 3.75),
    ],
)
def test_chance_constrained_hand_computed(
    tau: float, epsilon: float, exp_build: float, exp_obj: float
) -> None:
    build, objective = _solve(_instance(1.0, 0.5), ChanceConstrained(tau, epsilon))

    assert build == pytest.approx(exp_build, abs=TOL)
    assert objective == pytest.approx(exp_obj, abs=TOL)


# --- CVaRChanceApproximation: CVaR_eps(unmet - tau * demand) <= 0 ---
# Same instance. Conservative: never cheaper than the exact chance constraint.
#   (tau=0, eps=.5): tail is the worst scenario alone -> must serve both -> build 6, obj 6.0
#   (tau=.5, eps=.5): worst-scenario excess <= 0 -> build 3, objective 3.75
#   (tau=.5, eps=1):  CVaR_1 is the mean excess <= 0 -> build 2, 2 + .5*(4*.5) = 3.0
@pytest.mark.parametrize(
    ("tau", "epsilon", "exp_build", "exp_obj"),
    [
        (0.0, 0.5, 6.0, 6.0),
        (0.5, 0.5, 3.0, 3.75),
        (0.5, 1.0, 2.0, 3.0),
    ],
)
def test_cvar_chance_approximation_hand_computed(
    tau: float, epsilon: float, exp_build: float, exp_obj: float
) -> None:
    build, objective = _solve(_instance(1.0, 0.5), CVaRChanceApproximation(tau, epsilon))

    assert build == pytest.approx(exp_build, abs=TOL)
    assert objective == pytest.approx(exp_obj, abs=TOL)


def test_cost_ordering_expected_le_chance_le_cvar_approximation() -> None:
    instance = _instance(1.0, 0.5)
    _, expected = _solve(instance, ExpectedCost())
    _, chance = _solve(instance, ChanceConstrained(0.5, 0.5))
    _, cvar = _solve(instance, CVaRChanceApproximation(0.5, 0.5))

    assert expected - TOL <= chance <= cvar + TOL
    assert (expected, chance, cvar) == pytest.approx((2.0, 2.5, 3.75), abs=TOL)


# --- MeanCVaR: buildout + (1 - lam) * E[Q] + lam * CVaR_eps(Q), Q = recourse cost ---
# Instance: cost 2, penalty 3 (risk-neutral optimum: build 2, objective 10.0).
#   lam=0:           identical to ExpectedCost                       -> build 2, 10.0
#   (lam=.5, eps=.5): hedges against the bad scenario                -> build 6, 12.0
#   (lam=1, eps=.5):  CVaR_.5 is the worst scenario's cost: 18 - b   -> build 6, 12.0
#   (lam=1, eps=1):   CVaR_1 is the mean, so same as ExpectedCost    -> build 2, 10.0
@pytest.mark.parametrize(
    ("epsilon", "lam", "exp_build", "exp_obj"),
    [
        (0.5, 0.0, 2.0, 10.0),
        (0.5, 0.5, 6.0, 12.0),
        (0.5, 1.0, 6.0, 12.0),
        (1.0, 1.0, 2.0, 10.0),
    ],
)
def test_mean_cvar_hand_computed(
    epsilon: float, lam: float, exp_build: float, exp_obj: float
) -> None:
    build, objective = _solve(_instance(2.0, 3.0), MeanCVaR(epsilon, lam))

    assert build == pytest.approx(exp_build, abs=TOL)
    assert objective == pytest.approx(exp_obj, abs=TOL)


# --- add_cvar helper ---
# Constant losses 1, 5, 3 with probabilities .5, .25, .25. Minimizing the returned expression
# over the helper's own variables must give the discrete CVaR (worst epsilon-tail average):
#   eps = .25: tail is the loss 5 alone                -> 5.0
#   eps = .5:  tail is 5 and 3, each weight .25         -> (5*.25 + 3*.25) / .5 = 4.0
#   eps = .75: tail is 5, 3 and half of 1's mass       -> (1.25 + .75 + .25) / .75 = 3.0
#   eps = 1:   whole distribution, i.e. the mean        -> .5 + 1.25 + .75 = 2.5
@pytest.mark.parametrize(
    ("epsilon", "expected"),
    [(0.25, 5.0), (0.5, 4.0), (0.75, 3.0), (1.0, 2.5)],
)
def test_add_cvar_minimizes_to_discrete_cvar(epsilon: float, expected: float) -> None:
    scenarios = ScenarioSet([Scenario({"apples": 0.0}, p) for p in (0.5, 0.25, 0.25)])
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as model:
            losses = {s: gp.LinExpr(loss) for s, loss in enumerate((1.0, 5.0, 3.0))}
            cvar = add_cvar(model, losses, scenarios, epsilon)
            model.setObjective(cvar, GRB.MINIMIZE)
            model.optimize()

            assert model.ObjVal == pytest.approx(expected, abs=TOL)


def test_add_cvar_can_be_used_twice_in_one_model() -> None:
    scenarios = ScenarioSet.equiprobable([{"apples": 0.0}, {"apples": 0.0}])
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as model:
            first = add_cvar(model, {0: gp.LinExpr(1.0), 1: gp.LinExpr(3.0)}, scenarios, 0.5, "a")
            second = add_cvar(model, {0: gp.LinExpr(2.0), 1: gp.LinExpr(4.0)}, scenarios, 0.5, "b")
            model.setObjective(first + second, GRB.MINIMIZE)
            model.optimize()

            # Worst half of each: 3 + 4.
            assert model.ObjVal == pytest.approx(7.0, abs=TOL)
