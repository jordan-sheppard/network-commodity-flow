"""Extensive form (deterministic equivalent): one big model containing every scenario."""

from dataclasses import dataclass
from itertools import product
from typing import Any

import gurobipy as gp
import networkx as nx
import numpy as np
import scipy.sparse as sp
from gurobipy import GRB

from ncf.instance import Instance
from ncf.scenarios import ScenarioSet
from ncf.solution import Solution


class InvalidSolverConfigError(Exception):
    """Raised when invalid solver configuration is provided to Gurobi."""


class NoSolutionError(Exception):
    """Gurobi finished without any solution to report (e.g. a time limit hit too early)."""


# Human-readable names for the Gurobi status codes we expect to see.
_STATUS_NAMES: dict[int, str] = {
    GRB.OPTIMAL: "optimal",
    GRB.TIME_LIMIT: "time_limit",
    GRB.INFEASIBLE: "infeasible",
    GRB.INF_OR_UNBD: "infeasible_or_unbounded",
    GRB.UNBOUNDED: "unbounded",
}


@dataclass(frozen=True)
class ModelVariables:
    """The gurobipy decision variables of one extensive-form model.

    Attributes:
        build: x[e], first-stage capacity added on edge `e = (src, dest)`.
        flow: y[s, e, k], units of commodity `k` shipped on edge `e` in scenario `s`.
        unmet: u[s, k], units of commodity `k` left unmet in scenario `s`.
    """

    build: gp.tupledict[Any, gp.Var]
    flow: gp.tupledict[Any, gp.Var]
    unmet: gp.tupledict[Any, gp.Var]


class ExtensiveForm:
    """Solve the whole scenario set as a single gurobipy model (ground truth for small N)."""

    name = "extensive"

    def __init__(self, time_limit_s: float | None = None, output_flag: bool = False) -> None:
        """Configure the solver.

        Args:
            time_limit_s: Optional Gurobi TimeLimit.
            output_flag: Whether Gurobi prints its log.
        """
        # Validate inputs
        if time_limit_s is not None and time_limit_s < 0:
            raise InvalidSolverConfigError(
                f"Cannot provide gurobi with negative time limit {time_limit_s}"
            )

        # Store solver config options
        self.time_limit_s = time_limit_s
        self.output_flag = output_flag

    def solve(self, instance: Instance, scenarios: ScenarioSet) -> Solution:
        """Build and solve the deterministic equivalent.

        Args:
            instance: Deterministic problem data.
            scenarios: Finite scenario set.

        Returns:
            The optimal first-stage build and objective.

        Raises:
            ScenarioMismatchError: If any scenario's demand keys differ from
                `instance.commodities` (a commodity is missing a demand, or a demand has no
                commodity).
            NoSolutionError: If Gurobi stops without a solution (e.g. a very short time limit).
        """
        # 1. Validate scenarios (ensure commodities are all in common)
        instance.validate_scenarios(scenarios)

        # 2. Create the model in its own environment, build it, and solve it
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", int(self.output_flag))
            if self.time_limit_s is not None:
                env.setParam("TimeLimit", self.time_limit_s)
            env.start()
            with gp.Model("extensive", env=env) as model:
                variables = self.build_gurobipy_model(model, instance, scenarios)
                model.optimize()

                # 3. Read results here: values are gone once the model is disposed
                if model.SolCount == 0:
                    status = _STATUS_NAMES.get(model.Status, f"status_{model.Status}")
                    raise NoSolutionError(f"Gurobi returned no solution (status: {status}).")

                return Solution(
                    build={e: var.X for e, var in variables.build.items()},
                    objective=model.ObjVal,
                    # ObjBound only exists for MIPs; for an LP the bound is the objective.
                    bound=model.ObjBound if model.IsMIP else model.ObjVal,
                    runtime_s=model.Runtime,
                    status=_STATUS_NAMES.get(model.Status, f"status_{model.Status}"),
                )

    def build_gurobipy_model(
        self, model: gp.Model, instance: Instance, scenarios: ScenarioSet
    ) -> ModelVariables:
        """Build a gurobipy model to solve the extensive form.

        Adds the variables, constraints, and objective to `model` but does not optimize it.

        Args:
            model: The instantiated Gurobipy model
            instance: Deterministic problem data.
            scenarios: Finite scenario set.

        Returns:
            The decision variables, so the caller can read their values after optimizing.
        """
        ## 1. Get graph/network information
        graph: nx.DiGraph[str] = instance.graph()
        edges = list(instance.edges)
        commodities = list(instance.commodities)
        scenario_idxs = range(len(scenarios))
        flow_keys: list[Any] = list(product(scenario_idxs, edges, commodities))

        ## 2. Add variables
        # x := First-stage buildout decisions on each edge
        x = model.addVars(edges, lb=0.0, name="x")

        # z := Second-stage shipping/routing decision variables
        # z[s, e, c] = Amount of commodity c shipped on edge e in scenario s.
        z = model.addVars(flow_keys, lb=0.0, name="y")

        # u := Second-stage amount of unmet demand decision variables
        # u[s, c] := Amount of unmet demand of commodity c in scenario s
        u = model.addVars(scenario_idxs, commodities, lb=0.0, name="u")

        ## 3. Add constraints
        # Resource constraint: caps units of capacity added (cost is in the objective)
        model.addConstr(gp.quicksum(x[e] for e in edges) <= instance.budget, name="budget")

        # Capacity constraint: In stage 2, for each (scenario, edge), total amount shipped (over
        # all possible commodities) cannot exceed initial edge capacity plus built-out capacity
        # from stage 1 on that edge.
        for s in scenario_idxs:
            for e in edges:
                model.addConstr(
                    gp.quicksum(z[s, e, k] for k in commodities)
                    <= instance.edges[e].capacity + x[e],
                    name=f"cap[{s},{e}]",
                )

        # Flow balance, per (scenario, commodity): M z_{s,k} + b_k u_{s,k} = d_{s,k} b_k
        #   M is the oriented incidence matrix (-1 at an edge's src, +1 at its dest), so
        #   M @ z is (inflow - outflow) per node. b_k = e_consumer - e_producer is node-indexed,
        #   so the consumer nets +(d - u), the producer nets -(d - u), and all else nets 0.
        #   Rows/columns MUST follow our own node/edge order, not networkx's default.
        nodes = list(instance.nodes)
        node_idx = {n: i for i, n in enumerate(nodes)}
        M = nx.incidence_matrix(graph, nodelist=nodes, edgelist=edges, oriented=True)

        for k in commodities:
            commodity = instance.commodities[k]
            b = np.zeros(len(nodes))
            b[node_idx[commodity.consumer]] += 1.0
            b[node_idx[commodity.producer]] -= 1.0
            A = sp.csr_array(sp.hstack([M, sp.csr_array(b[:, None])]))  # |V| x (|E| + 1)

            for s in scenario_idxs:
                demand = scenarios.scenarios[s].demand[k]
                flow_and_unmet = [z[s, e, k] for e in edges] + [u[s, k]]
                model.addConstr(u[s, k] <= demand, name=f"unmet_cap[{s},{k}]")
                # gurobipy accepts scipy sparse matrices at runtime; its stubs only list ndarray.
                model.addMConstr(  # type: ignore[call-overload]
                    A, flow_and_unmet, "=", demand * b, name=f"bal[{s},{k}]"
                )

        ## 4. Objective: buildout cost + expected unmet-demand penalty
        buildout_cost = gp.quicksum(instance.edges[e].buildout_cost * x[e] for e in edges)
        expected_penalty = gp.quicksum(
            scenarios.scenarios[s].probability * instance.commodities[k].unmet_penalty * u[s, k]
            for s in scenario_idxs
            for k in commodities
        )
        model.setObjective(buildout_cost + expected_penalty, GRB.MINIMIZE)

        return ModelVariables(build=x, flow=z, unmet=u)
