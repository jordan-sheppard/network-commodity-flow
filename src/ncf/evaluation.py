"""Fixed-first-stage evaluation: the recourse LP and out-of-sample cost estimation.

With the build x fixed, scenarios no longer interact, so the true cost of x can be estimated on
a large independent sample. For now the recourse problems are solved by reusing the extensive
form's model with x pinned (lb = ub = build): the model is block-separable by scenario, so
minimizing the probability-weighted sum minimizes every scenario's recourse cost. This is
correct but not the fastest option; a per-scenario LP with RHS updates can replace it later
(and double as the Benders subproblem).
"""

from collections.abc import Callable
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
import numpy.typing as npt
from gurobipy import GRB

from ncf.formulations.base import NoSolutionError
from ncf.formulations.extensive import ExtensiveForm
from ncf.formulations.variables import ModelVariables
from ncf.instance import Instance
from ncf.scenarios import Scenario, ScenarioSet

FloatArray = npt.NDArray[np.float64]

# Absolute tolerance when deciding whether a scenario violates its service level, so LP
# round-off (e.g. unmet = tau * D + 1e-12) isn't counted as a violation.
_VIOLATION_TOL = 1e-6


class InvalidBuildError(Exception):
    """A build doesn't cover exactly the instance's edges, or has negative entries."""


@dataclass(frozen=True, eq=False)
class Evaluation:
    """Out-of-sample outcomes of a fixed build, one entry per evaluation scenario.

    Keeps the per-scenario results so any risk metric can be computed afterwards. The
    standard error assumes the scenarios are an iid (equiprobable) sample, as produced by
    `DemandDistribution.sample`.

    Attributes:
        buildout_cost: First-stage cost of the build, sum_e buildout_cost[e] * build[e].
        probabilities: p_s of each evaluation scenario.
        recourse_costs: Q_s, the optimal unmet-demand penalty in each scenario.
        unmet_totals: Total units unmet (summed over commodities) in each scenario.
        total_demands: Total demand (summed over commodities) in each scenario.
    """

    buildout_cost: float
    probabilities: FloatArray
    recourse_costs: FloatArray
    unmet_totals: FloatArray
    total_demands: FloatArray

    @property
    def n(self) -> int:
        """Number of evaluation scenarios."""
        return len(self.recourse_costs)

    @property
    def mean(self) -> float:
        """Estimated true total cost: buildout cost + sum_s p_s * Q_s."""
        return self.buildout_cost + float(self.probabilities @ self.recourse_costs)

    @property
    def std_error(self) -> float:
        """Standard error of the recourse mean (NaN with a single scenario)."""
        if self.n < 2:
            return float("nan")
        return float(self.recourse_costs.std(ddof=1) / np.sqrt(self.n))

    def violation_probability(self, tau: float) -> float:
        """Estimated P(total unmet > tau * total demand), the chance-constraint violation rate.

        Args:
            tau: Allowed unmet fraction of a scenario's total demand, in [0, 1].

        Raises:
            ValueError: If tau is outside [0, 1].
        """
        if not 0.0 <= tau <= 1.0:
            raise ValueError(f"tau must be in [0, 1]; got {tau}.")
        violated = self.unmet_totals > tau * self.total_demands + _VIOLATION_TOL
        return float(self.probabilities @ violated)

    def recourse_cvar(self, epsilon: float) -> float:
        """Estimated CVaR_epsilon of the recourse cost: mean of the worst epsilon tail.

        Args:
            epsilon: Tail probability level, in (0, 1]. epsilon = 1 gives the mean.

        Raises:
            ValueError: If epsilon is outside (0, 1].
        """
        return discrete_cvar(self.recourse_costs, self.probabilities, epsilon)


def discrete_cvar(values: FloatArray, probabilities: FloatArray, epsilon: float) -> float:
    """CVaR_epsilon of a discrete distribution: the average of its worst epsilon-probability tail.

    Takes the largest values first until epsilon probability mass is used, splitting the last
    atom if needed. Matches the Rockafellar-Uryasev value that `ncf.variants.add_cvar` optimizes.

    Args:
        values: The outcomes (losses; larger is worse).
        probabilities: Their probabilities (summing to 1).
        epsilon: Tail probability level, in (0, 1].

    Raises:
        ValueError: If epsilon is outside (0, 1].
    """
    if not 0.0 < epsilon <= 1.0:
        raise ValueError(f"epsilon must be in (0, 1]; got {epsilon}.")
    order = np.argsort(values)[::-1]  # worst first
    tail_mass = np.minimum(np.cumsum(probabilities[order]), epsilon)
    weights = np.diff(tail_mass, prepend=0.0)  # mass of each atom that falls in the tail
    return float(weights @ values[order] / epsilon)


def evaluate_recourse(
    instance: Instance, build: dict[tuple[str, str], float], scenarios: ScenarioSet
) -> tuple[FloatArray, FloatArray]:
    """Solve every scenario's second-stage problem with the build fixed.

    Args:
        instance: Deterministic problem data.
        build: Fixed first-stage capacity added per edge (must cover exactly instance.edges).
        scenarios: The demand realizations.

    Returns:
        (recourse_costs, unmet_totals), one entry per scenario, in scenario order.

    Raises:
        InvalidBuildError: If the build's edges don't match the instance, or a value is
            negative beyond round-off.
        ScenarioMismatchError: If the scenarios' commodity ids don't match the instance.
        NoSolutionError: If Gurobi fails to solve the recourse problems.
    """

    def read(variables: ModelVariables) -> tuple[FloatArray, FloatArray]:
        scenario_idxs = range(len(scenarios))
        costs = np.array([variables.recourse_cost[s].getValue() for s in scenario_idxs])
        unmet = np.array([variables.unmet_total[s].getValue() for s in scenario_idxs])
        return costs, unmet

    return _solve_with_fixed_build(instance, build, scenarios, read)


@dataclass(frozen=True)
class ScenarioRecourse:
    """The optimal second-stage plan for one scenario under a fixed build.

    Attributes:
        flows: Units of each commodity shipped on each edge, keyed by (edge, commodity id).
        unmet: Units of each commodity's demand left unmet, keyed by commodity id.
        cost: The recourse cost, sum_k unmet_penalty[k] * unmet[k].
    """

    flows: dict[tuple[tuple[str, str], str], float]
    unmet: dict[str, float]
    cost: float

    def edge_flow(self, edge: tuple[str, str], commodity: str | None = None) -> float:
        """Flow on `edge`: of one commodity, or summed over all commodities if None."""
        return sum(
            amount
            for (e, k), amount in self.flows.items()
            if e == edge and (commodity is None or k == commodity)
        )


def solve_scenario_flows(
    instance: Instance, build: dict[tuple[str, str], float], scenario: Scenario
) -> ScenarioRecourse:
    """Solve one scenario's second-stage problem and return the full routing plan.

    Used to *show* decisions (e.g. drawing flows on the network). When several routings are
    equally cheap, Gurobi returns one of them.

    Args:
        instance: Deterministic problem data.
        build: Fixed first-stage capacity added per edge.
        scenario: The demand realization.

    Returns:
        Per-(edge, commodity) flows, per-commodity unmet demand, and the recourse cost.
    """
    single = ScenarioSet([Scenario(scenario.demand, 1.0)])

    def read(variables: ModelVariables) -> ScenarioRecourse:
        return ScenarioRecourse(
            flows={(e, k): max(0.0, var.X) for (_, e, k), var in variables.flow.items()},
            unmet={k: max(0.0, var.X) for (_, k), var in variables.unmet.items()},
            cost=variables.recourse_cost[0].getValue(),
        )

    return _solve_with_fixed_build(instance, build, single, read)


def _solve_with_fixed_build[T](
    instance: Instance,
    build: dict[tuple[str, str], float],
    scenarios: ScenarioSet,
    read: Callable[[ModelVariables], T],
) -> T:
    """Build the recourse model with x pinned to `build`, solve it, and `read` the results.

    `read` runs while the model is still alive (values vanish once it is disposed).
    """
    _validate_build(instance, build)
    instance.validate_scenarios(scenarios)

    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("recourse", env=env) as model:
            # Default variant is ExpectedCost: min buildout + sum_s p_s * Q_s.
            variables = ExtensiveForm().build_gurobipy_model(model, instance, scenarios)

            # Pin x to the build (clipping LP round-off like -1e-12) and drop the budget row:
            # evaluation scores a given build, it doesn't re-check how it was chosen.
            for edge, var in variables.build.items():
                var.LB = var.UB = max(0.0, build[edge])
            model.update()
            budget_row = model.getConstrByName("budget")
            if budget_row is not None:
                model.remove(budget_row)

            model.optimize()
            if model.Status != GRB.OPTIMAL:
                raise NoSolutionError(
                    f"Recourse evaluation failed (Gurobi status {model.Status}).",
                    status=f"status_{model.Status}",
                )
            return read(variables)


def solve_recourse(
    instance: Instance, build: dict[tuple[str, str], float], scenario: Scenario
) -> float:
    """Solve the second-stage LP Q(x, xi) for one scenario with x fixed.

    Args:
        instance: Deterministic problem data.
        build: Fixed first-stage capacity added per edge.
        scenario: The demand realization.

    Returns:
        Optimal recourse cost (unmet-demand penalties).
    """
    costs, _ = evaluate_recourse(instance, build, ScenarioSet([Scenario(scenario.demand, 1.0)]))
    return float(costs[0])


def evaluate_out_of_sample(
    instance: Instance, build: dict[tuple[str, str], float], scenarios: ScenarioSet
) -> Evaluation:
    """Estimate the true outcomes of `build` on a large independent scenario set.

    Args:
        instance: Deterministic problem data.
        build: Fixed first-stage capacity added per edge.
        scenarios: A large sample (N' >> N) independent of the one used to compute `build`.

    Returns:
        Per-scenario outcomes, from which the cost estimate (an upper-bound estimate on the
        optimum for the risk-neutral problem), violation rate, and CVaR are derived.
    """
    costs, unmet = evaluate_recourse(instance, build, scenarios)
    return Evaluation(
        buildout_cost=sum(instance.edges[e].buildout_cost * max(0.0, x) for e, x in build.items()),
        probabilities=np.array([s.probability for s in scenarios.scenarios]),
        recourse_costs=costs,
        unmet_totals=unmet,
        total_demands=np.array([sum(s.demand.values()) for s in scenarios.scenarios]),
    )


def _validate_build(instance: Instance, build: dict[tuple[str, str], float]) -> None:
    """Raise InvalidBuildError unless `build` covers exactly the edges with values >= 0."""
    if set(build) != set(instance.edges):
        raise InvalidBuildError(
            f"Build covers edges {sorted(build)}, but the instance has {sorted(instance.edges)}."
        )
    negative = {e: x for e, x in build.items() if x < -_VIOLATION_TOL}
    if negative:
        raise InvalidBuildError(f"Build has negative capacity additions: {negative}.")
