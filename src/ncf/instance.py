"""Problem data: nodes, edges, commodities, and the `Instance` that bundles them.

Everything here is *immutable data*. No decision variables and no gurobipy objects live in this
module; each formulation owns its own variables (see `ncf.formulations`). Objects refer to each
other by string id, never by object reference, so they are hashable, printable, and picklable.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import networkx as nx

from ncf.scenarios import ScenarioSet


class InvalidCommodityError(Exception):
    """No valid path exists in the graph for a given commodity to ship."""


class UnknownNodeError(Exception):
    """No known node exists in the graph for a given request."""


class ParameterDomainError(Exception):
    """A parameter is outside of its valid domain."""


class ScenarioMismatchError(Exception):
    """A scenario set's commodity ids don't match the instance's commodities."""


@dataclass(frozen=True)
class Node:
    """A network node."""

    id: str


@dataclass(frozen=True)
class Edge:
    """A directed network edge.

    Attributes:
        src: Id of the tail node.
        dest: Id of the head node.
        capacity: Units that can be shipped before any buildout.
        buildout_cost: Cost per unit of capacity added (first stage).
    """

    src: str
    dest: str
    capacity: float
    buildout_cost: float

    @property
    def key(self) -> tuple[str, str]:
        """The `(src, dest)` pair that uniquely identifies this edge."""
        return (self.src, self.dest)


@dataclass(frozen=True)
class Commodity:
    """A commodity: demand at `consumer` for product made at `producer`.

    The demand *amount* is random and is NOT stored here; it lives in a `Scenario`
    (see `ncf.scenarios`), keyed by `Commodity.id`.

    Attributes:
        id: Unique commodity id.
        producer: Id of the node supplying this commodity.
        consumer: Id of the node demanding this commodity.
        unmet_penalty: Cost per unit of unmet demand (second stage).
    """

    id: str
    producer: str
    consumer: str
    unmet_penalty: float


@dataclass(frozen=True)
class Instance:
    """A full (deterministic-part) problem instance.

    Attributes:
        nodes: All nodes, keyed by id.
        edges: All directed edges, keyed by `(src, dest)`.
        commodities: All commodities, keyed by id.
        budget: Cap on total units of capacity added, i.e. sum(units added) <= budget.
            (Buildout *cost* is not constrained; it is paid in the objective.)
    """

    nodes: Mapping[str, Node]
    edges: Mapping[tuple[str, str], Edge]
    commodities: Mapping[str, Commodity]
    budget: float

    def __post_init__(self) -> None:
        """Validate the instance on construction."""
        self.validate()

    def graph(self) -> nx.DiGraph[str]:
        """Build a *derived* networkx view of the network (do not store data/Vars on it).

        Useful for `in_edges` / `out_edges` when writing flow balance, and for path checks.

        Returns:
            A DiGraph whose nodes are node ids and whose edges are `(src, dest)`.
        """
        graph: nx.DiGraph[str] = nx.DiGraph()
        graph.add_nodes_from(self.nodes.keys())
        graph.add_edges_from(self.edges.keys())
        return graph

    def validate(self) -> None:
        """Check the instance is well formed.

        Raises:
            InvalidCommodityError: If a commodity has no producer->consumer path.
            UnknownNodeError: If an edge/commodity references an unknown node.
            ParameterDomainError: If any capacity/cost/penalty/budget is negative.
        """
        # Check (1): Every edge endpoint and commodity producer/consumer is in self.nodes
        self._validate_nodes()

        # Check (2): Parameter domain checks
        self._validate_parameter_domains()

        # Check (3): For each commodity, exists a path from producer to consumer
        self._validate_commodities()

    def validate_scenarios(self, scenarios: ScenarioSet) -> None:
        """Check that a scenario set is compatible with this instance.

        Every solver should call this first thing in `solve` (and drivers like `run_saa` may call
        it once up front to fail fast). `ScenarioSet` already guarantees its scenarios agree with
        each other, so this only needs to compare the first scenario's commodity keys against
        this instance's commodity keys.

        Args:
            scenarios: The scenario set to check.

        Raises:
            ScenarioMismatchError: If any scenario's demand keys differ from
                `self.commodities` (a commodity is missing a demand, or a demand has no
                commodity).
        """
        scenario_set_commodity_keys = set(scenarios.scenarios[0].demand.keys())
        instance_commodity_keys = set(self.commodities.keys())
        if scenario_set_commodity_keys != instance_commodity_keys:
            scenario_set_extra = scenario_set_commodity_keys.difference(instance_commodity_keys)
            scenario_set_missing = instance_commodity_keys.difference(scenario_set_commodity_keys)
            raise ScenarioMismatchError(
                f"Scenario set has extra commodity keys: {scenario_set_extra}, "
                f"and missing commodity keys: {scenario_set_missing}."
            )

    def _validate_nodes(self) -> None:
        """Check that very edge endpoint and commodity producer/consumer is in self.nodes.

        Raises:
            UnknownNodeError: If an edge/commodity references an unknown node.
        """
        # Check edges
        for src, dest in self.edges:
            if src not in self.nodes:
                raise UnknownNodeError(
                    f"Node {src} not found in network for edge ({src}, {dest}) to exist."
                )
            if dest not in self.nodes:
                raise UnknownNodeError(
                    f"Node {dest} not found in network for edge ({src}, {dest}) to exist."
                )

        # Check commodities
        for commodity_id, commodity in self.commodities.items():
            if commodity.producer not in self.nodes:
                raise UnknownNodeError(
                    f"Producer node {commodity.producer} not found in network for "
                    f"commodity {commodity_id}."
                )
            if commodity.consumer not in self.nodes:
                raise UnknownNodeError(
                    f"Consumer node {commodity.consumer} not found in network for "
                    f"commodity {commodity_id}."
                )

    def _validate_parameter_domains(self) -> None:
        """Check all capacities/costs/penalties/budgets are nonnegative.

        Raises:
            ParameterDomainError: If any capacity/cost/penalty/budget is negative.
        """
        # Check nonnegative budget
        if self.budget < 0:
            raise ParameterDomainError(f"Instance has negative budget of {self.budget}.")

        # Check nonnegative buildout cost and capacity for each edge
        for edge_id, edge in self.edges.items():
            if edge.buildout_cost < 0:
                raise ParameterDomainError(
                    f"Edge {edge_id} has negative buildout cost of {edge.buildout_cost}."
                )
            if edge.capacity < 0:
                raise ParameterDomainError(
                    f"Edge {edge_id} has negative capacity of {edge.capacity}."
                )

        # Check nonnegative penalty for each commodity
        for commodity_id, commodity in self.commodities.items():
            if commodity.unmet_penalty < 0:
                raise ParameterDomainError(
                    f"Commodity {commodity_id} has negative unmet penalty "
                    f"of {commodity.unmet_penalty}."
                )

    def _validate_commodities(self) -> None:
        """Check that all commodities have at least 1 producer -> consumer path.

        Raises:
            InvalidCommodityError: If a commodity has no producer->consumer path.
        """
        graph: nx.DiGraph[str] = self.graph()
        for commodity_id, commodity in self.commodities.items():
            if not nx.has_path(graph, commodity.producer, commodity.consumer):
                raise InvalidCommodityError(
                    f"Commodity {commodity_id} requires a path from {commodity.producer} "
                    f"to {commodity.consumer}; no such path exists in the provided network."
                )
