"""The harness for running simulations."""

from dataclasses import dataclass, field

import networkx as nx


class InvalidCommodityError(Exception):
    """No valid path exists in the graph for a given commodity to ship."""


@dataclass
class Node:
    """A network node."""

    id: str
    producer_of: list[Commodity] = field(default_factory=list)
    consumer_of: list[Commodity] = field(default_factory=list)


@dataclass
class Commodity:
    """A network commodity.

    Represents a certain stochastic demand by a consumer node from a producer node.
    """

    # Deterministic Parameters
    id: str
    producer: Node
    consumer: Node

    # Stochastic Parameters
    demand: float


@dataclass
class DirectedEdge:
    """A directed network edge.

    Represents an edge's capacity and buildout cost per unit capacity added.
    Also holds the decisions for both stages of decision variables for this edge:
        Stage 1: Number of units of capacity built out along this edge
        Stage 2: Number of units of each commodity shipped along this edge
    """

    # Deterministic Parameters
    src: Node
    dest: Node
    initial_capacity: float
    buildout_cost: float

    # 1st-Stage Decision Variables
    units_built_out: float = 0.0

    # 2nd-Stage Decision Variables
    units_shipped: dict[Commodity, float] = field(default_factory=dict)

    def initialize_all_commodities(self, commodities: list[Commodity]) -> None:
        """Add shipping space for all provided commodities along this edge.

        This method initializes all commodities to have 0 units shipped by default.
        Any commodities already existing for this edge are dropped before
        the new ones are initialized.
        """
        self.units_shipped = {commodity: 0.0 for commodity in commodities}


class CommodityFlowProblem:
    """Represents a full commodity flow problem with all variables and parameters."""

    def __init__(
        self,
        nodes: list[Node],
        commodities: list[Commodity],
        directed_edges: list[DirectedEdge],
    ) -> None:
        """Initialize a commodity flow problem from given data.

        Raises:
            InvalidCommodityError: If there is no viable shipping path for a commodity.
        """
        # Store problem data
        self.nodes = nodes
        self.edges = directed_edges
        self.commodities = commodities

        # Build and validate network flow problem as graph
        self._network = self._build_network()
        self._validate_commodities()

    def _build_network(self) -> nx.DiGraph[str]:
        """Build a directed network from given nodes and edges."""
        network: nx.DiGraph[str] = nx.DiGraph()
        network.add_nodes_from([(node.id, {"node_data": node}) for node in self.nodes])
        network.add_edges_from(
            [(edge.src.id, edge.dest.id, {"edge_data": edge}) for edge in self.edges]
        )
        return network

    def _validate_commodities(self) -> None:
        """Validate that there exists at least 1 path between all commodities.

        Raises:
            InvalidCommodityError: If there is no viable shipping path for a commodity.
        """
        for commodity in self.commodities:
            if not nx.has_path(self._network, commodity.producer.id, commodity.consumer.id):
                err_msg = (
                    f"Commodity {commodity.id} requires path from node "
                    f"{commodity.producer.id} to node {commodity.consumer.id}; "
                    "no such path exists in the network. Aborting."
                )
                raise InvalidCommodityError(err_msg)
