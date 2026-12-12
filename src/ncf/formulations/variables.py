"""The gurobipy variables and reusable expressions of one extensive-form model."""

from dataclasses import dataclass
from typing import Any

import gurobipy as gp


@dataclass(frozen=True)
class ModelVariables:
    """Decision variables plus per-scenario expressions that problem variants build on.

    Attributes:
        build: x[e], first-stage capacity added on edge `e = (src, dest)`.
        flow: y[s, e, k], units of commodity `k` shipped on edge `e` in scenario `s`.
        unmet: u[s, k], units of commodity `k` left unmet in scenario `s`.
        buildout_cost: sum_e buildout_cost[e] * x[e] (first-stage cost).
        unmet_total: Per scenario `s`, sum_k u[s, k] (total units unmet).
        recourse_cost: Per scenario `s`, sum_k unmet_penalty[k] * u[s, k] (second-stage cost).
    """

    build: gp.tupledict[Any, gp.Var]
    flow: gp.tupledict[Any, gp.Var]
    unmet: gp.tupledict[Any, gp.Var]
    buildout_cost: gp.LinExpr
    unmet_total: dict[int, gp.LinExpr]
    recourse_cost: dict[int, gp.LinExpr]
