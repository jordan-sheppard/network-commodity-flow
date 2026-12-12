"""Problem variants: *which* optimization problem is solved, independent of *how*.

A solver (e.g. `ExtensiveForm`) builds the shared base model (variables, budget, capacity, flow
balance), then hands it to a `ProblemVariant`, which adds its own constraints/variables and sets
the objective. Swapping the variant changes the problem without touching the solver.

Not every solver can handle every variant (e.g. a chance constraint adds binaries that a plain
L-shaped method cannot cut on). A solver that can't handle a variant should raise
`UnsupportedVariantError` instead of silently solving a different problem.

Notation: epsilon is a *probability* level, tau a *fraction* of a scenario's total demand,
lam (lambda) a weight in [0, 1].
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import gurobipy as gp
from gurobipy import GRB

from ncf.formulations.variables import ModelVariables
from ncf.instance import Instance
from ncf.scenarios import ScenarioSet


class UnsupportedVariantError(Exception):
    """A solver was given a problem variant it does not know how to solve."""


class InvalidVariantParameterError(Exception):
    """A variant parameter (tau, epsilon, lam) is outside its valid domain."""


class ProblemVariant(Protocol):
    """A choice of risk treatment layered on top of the base two-stage model."""

    @property
    def name(self) -> str:
        """Short identifier for results tables (e.g. "expected_cost")."""
        ...

    def parameters(self) -> dict[str, float]:
        """Parameters to record alongside results (e.g. {"tau": 0.1, "epsilon": 0.05})."""
        ...

    def apply(
        self,
        model: gp.Model,
        instance: Instance,
        scenarios: ScenarioSet,
        variables: ModelVariables,
    ) -> None:
        """Add this variant's constraints/variables to `model` and set its objective.

        Args:
            model: The model, already holding the base variables and constraints.
            instance: Deterministic problem data.
            scenarios: Finite scenario set (probabilities p_s, demands d_{s,k}).
            variables: The base variables and per-scenario cost/unmet expressions.
        """
        ...


@dataclass(frozen=True)
class ExpectedCost:
    """Risk-neutral problem: min buildout cost + E[recourse cost]."""

    @property
    def name(self) -> str:
        """Short identifier for results tables."""
        return "expected_cost"

    def parameters(self) -> dict[str, float]:
        """No parameters."""
        return {}

    def apply(
        self,
        model: gp.Model,
        instance: Instance,
        scenarios: ScenarioSet,
        variables: ModelVariables,
    ) -> None:
        """Set the objective to buildout cost plus expected recourse cost."""
        set_expected_cost_objective(model, scenarios, variables)


@dataclass(frozen=True)
class ChanceConstrained:
    """Expected-cost objective subject to a first-stage chance constraint.

    P( total unmet demand <= tau * total demand ) >= 1 - epsilon, where "total" is summed over
    commodities within a scenario. Solved exactly via per-scenario binaries (a MIP).

    Attributes:
        tau: Allowed unmet fraction of a scenario's total demand, in [0, 1].
        epsilon: Allowed probability of violating that, in [0, 1].
    """

    tau: float
    epsilon: float

    def __post_init__(self) -> None:
        """Validate parameters."""
        if self.tau < 0 or self.tau > 1:
            raise InvalidVariantParameterError(f"tau must be in [0,1]; got {self.tau}")
        if self.epsilon < 0 or self.epsilon > 1:
            raise InvalidVariantParameterError(f"epsilon must be in [0,1]; got {self.epsilon}")

    @property
    def name(self) -> str:
        """Short identifier for results tables."""
        return "chance_constrained"

    def parameters(self) -> dict[str, float]:
        """Parameters to record alongside results."""
        return {"tau": self.tau, "epsilon": self.epsilon}

    def apply(
        self,
        model: gp.Model,
        instance: Instance,
        scenarios: ScenarioSet,
        variables: ModelVariables,
    ) -> None:
        """Add the big-M chance constraint and the expected-cost objective.

        For each scenario s, a binary w[s] = 1 marks s as allowed to violate the unmet-demand
        limit; the violating scenarios' total probability is capped at epsilon:

            unmet_total[s] <= tau * D_s + M_s * w[s]     for every s
            sum_s p_s * w[s] <= epsilon

        where D_s is the total demand of scenario s. M_s = (1 - tau) * D_s is the tightest valid
        big-M, since unmet demand can never exceed D_s (u[s, k] <= demand is in the base model):
        with w[s] = 1 the row relaxes to unmet_total[s] <= D_s, which always holds.
        """
        scenario_idxs = range(len(scenarios))
        w = model.addVars(scenario_idxs, vtype=GRB.BINARY, name="violate")

        for s, scenario in enumerate(scenarios.scenarios):
            total_demand = sum(scenario.demand.values())
            big_m = (1.0 - self.tau) * total_demand
            model.addConstr(
                variables.unmet_total[s] <= self.tau * total_demand + big_m * w[s],
                name=f"service_level[{s}]",
            )

        model.addConstr(
            gp.quicksum(
                scenario.probability * w[s] for s, scenario in enumerate(scenarios.scenarios)
            )
            <= self.epsilon,
            name="chance",
        )

        set_expected_cost_objective(model, scenarios, variables)


@dataclass(frozen=True)
class CVaRChanceApproximation:
    """Expected-cost objective with a CVaR constraint standing in for the chance constraint.

    Let L_s = (total unmet in scenario s) - tau * (total demand in scenario s). Requires
    CVaR_epsilon(L) <= 0, the tightest convex conservative approximation of
    P(L <= 0) >= 1 - epsilon. Stays an LP (no binaries). Here CVaR_epsilon is the average of
    the worst epsilon-probability tail.

    Attributes:
        tau: Allowed unmet fraction of a scenario's total demand, in [0, 1].
        epsilon: Tail probability level, in (0, 1].
    """

    tau: float
    epsilon: float

    def __post_init__(self) -> None:
        """Validate parameters."""
        if self.tau < 0 or self.tau > 1:
            raise InvalidVariantParameterError(f"tau must be in [0,1]; got {self.tau}")
        if self.epsilon <= 0 or self.epsilon > 1:
            raise InvalidVariantParameterError(f"epsilon must be in (0,1]; got {self.epsilon}")

    @property
    def name(self) -> str:
        """Short identifier for results tables."""
        return "cvar_chance_approx"

    def parameters(self) -> dict[str, float]:
        """Parameters to record alongside results."""
        return {"tau": self.tau, "epsilon": self.epsilon}

    def apply(
        self,
        model: gp.Model,
        instance: Instance,
        scenarios: ScenarioSet,
        variables: ModelVariables,
    ) -> None:
        """Add the Rockafellar-Uryasev CVaR constraint and the expected-cost objective.

        With D_s the total demand of scenario s, the loss is L_s = unmet_total[s] - tau * D_s
        (positive exactly when s misses its service level), and we require CVaR_epsilon(L) <= 0.
        """
        losses = {
            s: variables.unmet_total[s] - self.tau * sum(scenario.demand.values())
            for s, scenario in enumerate(scenarios.scenarios)
        }
        cvar = add_cvar(model, losses, scenarios, self.epsilon, name="chance_cvar")
        model.addConstr(cvar <= 0.0, name="chance_cvar_limit")

        set_expected_cost_objective(model, scenarios, variables)


@dataclass(frozen=True)
class MeanCVaR:
    """Soft risk-averse objective: buildout + (1 - lam) * E[Q] + lam * CVaR_epsilon(Q).

    Q is the per-scenario recourse (unmet-penalty) cost. lam = 0 recovers `ExpectedCost`.
    CVaR_epsilon is the average of the worst epsilon-probability tail. Stays an LP.

    Attributes:
        epsilon: Tail probability level, in (0, 1].
        lam: Weight on the CVaR term, in [0, 1].
    """

    epsilon: float
    lam: float

    def __post_init__(self) -> None:
        """Validate parameters."""
        if self.lam < 0 or self.lam > 1:
            raise InvalidVariantParameterError(f"lam must be in [0,1]; got {self.lam}")
        if self.epsilon <= 0 or self.epsilon > 1:
            raise InvalidVariantParameterError(f"epsilon must be in (0,1]; got {self.epsilon}")

    @property
    def name(self) -> str:
        """Short identifier for results tables."""
        return "mean_cvar"

    def parameters(self) -> dict[str, float]:
        """Parameters to record alongside results."""
        return {"epsilon": self.epsilon, "lam": self.lam}

    def apply(
        self,
        model: gp.Model,
        instance: Instance,
        scenarios: ScenarioSet,
        variables: ModelVariables,
    ) -> None:
        """Add the CVaR linearization and set the mean-CVaR objective."""
        cvar = add_cvar(model, variables.recourse_cost, scenarios, self.epsilon, "recourse_cvar")
        expected_recourse = gp.quicksum(
            scenario.probability * variables.recourse_cost[s]
            for s, scenario in enumerate(scenarios.scenarios)
        )
        model.setObjective(
            variables.buildout_cost + (1.0 - self.lam) * expected_recourse + self.lam * cvar,
            GRB.MINIMIZE,
        )


def set_expected_cost_objective(
    model: gp.Model, scenarios: ScenarioSet, variables: ModelVariables
) -> None:
    """Set min buildout cost + sum_s p_s * recourse_cost[s] (shared by several variants).

    Args:
        model: The model to set the objective on.
        scenarios: Supplies the probabilities p_s.
        variables: Supplies the buildout and per-scenario recourse cost expressions.
    """
    expected_recourse = gp.quicksum(
        scenario.probability * variables.recourse_cost[s]
        for s, scenario in enumerate(scenarios.scenarios)
    )
    model.setObjective(variables.buildout_cost + expected_recourse, GRB.MINIMIZE)


def add_cvar(
    model: gp.Model,
    losses: Mapping[int, gp.LinExpr],
    scenarios: ScenarioSet,
    epsilon: float,
    name: str = "cvar",
) -> gp.LinExpr:
    """Add the Rockafellar-Uryasev linearization of CVaR and return its expression.

    CVaR_epsilon(L) = min over eta of  eta + (1/epsilon) * sum_s p_s * max(L_s - eta, 0),
    the average of the worst epsilon-probability tail of the loss L. This adds the free variable
    eta (the VaR level) and the excess variables t[s] >= max(L_s - eta, 0), and returns
    eta + (1/epsilon) * sum_s p_s * t[s].

    The returned expression equals CVaR only at the optimum of the inner min over eta, which
    holds whenever the model is *minimizing* it: as an objective term with a positive weight,
    or on the small side of a `<=` constraint. Don't use it in a `>=` constraint or maximize it.

    Args:
        model: The model to add variables and constraints to.
        losses: The loss L_s for each scenario index s (any linear expression).
        scenarios: Supplies the probabilities p_s (indexed like `losses`).
        epsilon: Tail probability level, in (0, 1].
        name: Prefix for the added variables/constraints, so the helper can be used more than
            once per model without name clashes.

    Returns:
        The linear expression eta + (1/epsilon) * sum_s p_s * t[s].
    """
    scenario_idxs = list(losses.keys())
    eta = model.addVar(lb=-GRB.INFINITY, name=f"{name}_eta")  # VaR level, free sign
    t = model.addVars(scenario_idxs, lb=0.0, name=f"{name}_excess")  # t[s] >= max(L_s - eta, 0)
    for s in scenario_idxs:
        model.addConstr(t[s] >= losses[s] - eta, name=f"{name}_excess[{s}]")

    tail_mean = gp.quicksum(scenarios.scenarios[s].probability * t[s] for s in scenario_idxs)
    return eta + (1.0 / epsilon) * tail_mean
