"""Extensive form (deterministic equivalent): one big model containing every scenario."""

from ncf.instance import Instance
from ncf.scenarios import ScenarioSet
from ncf.solution import Solution


class ExtensiveForm:
    """Solve the whole scenario set as a single gurobipy model (ground truth for small N)."""

    name = "extensive"

    def __init__(self, time_limit_s: float | None = None, output_flag: bool = False) -> None:
        """Configure the solver.

        Args:
            time_limit_s: Optional Gurobi TimeLimit.
            output_flag: Whether Gurobi prints its log.
        """
        # TODO(you): store the settings.
        raise NotImplementedError

    def solve(self, instance: Instance, scenarios: ScenarioSet) -> Solution:
        """Build and solve the deterministic equivalent.

        Args:
            instance: Deterministic problem data.
            scenarios: Finite scenario set.

        Returns:
            The optimal first-stage build and objective.
        """
        # TODO(you): build a gurobipy Model, keep variables in local dicts (NOT on Instance):
        #   x[e]       first stage, lb=0: capacity added on edge e.
        #   y[s,e,k]   lb=0: flow of commodity k on edge e in scenario s.
        #   u[s,k]     lb=0: unmet demand of commodity k in scenario s.
        # Constraints:
        #   budget:    sum_e buildout_cost[e] * x[e] <= instance.budget
        #   capacity:  for each (s, e): sum_k y[s,e,k] <= capacity[e] + x[e]
        #   balance:   for each (s, k, node n): out_flow - in_flow
        #                = +(demand[s][k] - u[s,k]) if n == producer
        #                = -(demand[s][k] - u[s,k]) if n == consumer, else 0
        #              (use instance.graph().in_edges / out_edges)
        #   u[s,k] <= demand[s][k]
        # Objective: sum_e cost*x + sum_s p_s * sum_k unmet_penalty[k] * u[s,k]
        # Then optimize, read x into Solution.build, and fill objective / bound
        #   (ObjVal, ObjBound) / runtime / status.
        raise NotImplementedError
