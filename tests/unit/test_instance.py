from dataclasses import FrozenInstanceError

import pytest

from ncf.instance import (
    Commodity,
    Edge,
    Instance,
    InvalidCommodityError,
    Node,
    ParameterDomainError,
    ScenarioMismatchError,
    UnknownNodeError,
)
from ncf.scenarios import ScenarioSet


@pytest.fixture
def well_formed_instance() -> Instance:
    node_1 = Node("1")
    node_2 = Node("2")
    node_3 = Node("3")
    edge_1_2 = Edge("1", "2", 3.5, 7.2)
    edge_2_3 = Edge("2", "3", 4.2, 10.5)
    commodity_1_3 = Commodity("apples", "1", "3", 15.3)

    nodes = {node_1.id: node_1, node_2.id: node_2, node_3.id: node_3}
    edges = {edge_1_2.key: edge_1_2, edge_2_3.key: edge_2_3}
    commodities = {commodity_1_3.id: commodity_1_3}
    instance = Instance(nodes=nodes, edges=edges, commodities=commodities, budget=25.2)
    return instance


def _instance_with(edge: Edge, commodity: Commodity, budget: float = 25.2) -> Instance:
    """Helper for 2-node network ('1' and '2')."""
    nodes = {"1": Node("1"), "2": Node("2")}
    return Instance(
        nodes=nodes,
        edges={edge.key: edge},
        commodities={commodity.id: commodity},
        budget=budget,
    )


def test_dataclasses_are_hashable_and_printable(well_formed_instance: Instance) -> None:
    # Check that dataclasses (except Instance) are hashable
    hash(well_formed_instance.nodes["1"])  # Node
    hash(well_formed_instance.edges[("1", "2")])  # Edge
    hash(well_formed_instance.commodities["apples"])  # Commodity

    # Check repr() doesn't recurse infinitely
    repr(well_formed_instance.nodes["1"])  # Node
    repr(well_formed_instance.edges[("1", "2")])  # Edge
    repr(well_formed_instance.commodities["apples"])  # Commodity
    repr(well_formed_instance)  # Instance


def test_commodity_without_path_raises() -> None:
    edge = Edge("1", "2", 3.5, 7.2)
    commodity = Commodity("apples", "2", "1", 15.3)

    # Test instance construction raises invalid commodity error
    with pytest.raises(InvalidCommodityError):
        _instance_with(edge, commodity)


def test_unknown_node_in_edge_raises() -> None:
    edge = Edge("1", "3", 3.5, 7.2)
    commodity = Commodity("apples", "1", "2", 15.3)

    # Test instance construction raises unknown node error
    with pytest.raises(UnknownNodeError):
        _instance_with(edge, commodity)


def test_unknown_node_in_commodity_raises() -> None:
    edge = Edge("1", "2", 3.5, 7.2)
    commodity = Commodity("apples", "1", "3", 15.3)

    # Test instance construction raises unknown node error
    with pytest.raises(UnknownNodeError):
        _instance_with(edge, commodity)


def test_negative_budget_raises() -> None:
    edge = Edge("1", "2", 3.5, 7.2)
    commodity = Commodity("apples", "1", "1", 15.3)
    budget = -16.4

    # Test instance construction raises unknown node error
    with pytest.raises(ParameterDomainError):
        _instance_with(edge, commodity, budget)


def test_negative_edge_buildout_cost_raises() -> None:
    edge = Edge("1", "2", 3.5, -7.2)
    commodity = Commodity("apples", "1", "2", 15.3)

    with pytest.raises(ParameterDomainError):
        _instance_with(edge, commodity)


def test_negative_edge_capacity_raises() -> None:
    edge = Edge("1", "2", -3.5, 7.2)
    commodity = Commodity("apples", "1", "2", 15.3)

    with pytest.raises(ParameterDomainError):
        _instance_with(edge, commodity)


def test_negative_unmet_penalty_raises() -> None:
    edge = Edge("1", "2", 3.5, 7.2)
    commodity = Commodity("apples", "1", "2", -15.3)

    with pytest.raises(ParameterDomainError):
        _instance_with(edge, commodity)


# --- Unknown nodes (each endpoint checked separately) ---


def test_unknown_src_node_in_edge_raises() -> None:
    edge = Edge("3", "2", 3.5, 7.2)
    commodity = Commodity("apples", "1", "2", 15.3)

    with pytest.raises(UnknownNodeError):
        _instance_with(edge, commodity)


def test_unknown_producer_node_in_commodity_raises() -> None:
    edge = Edge("1", "2", 3.5, 7.2)
    commodity = Commodity("apples", "3", "2", 15.3)

    with pytest.raises(UnknownNodeError):
        _instance_with(edge, commodity)


# --- Boundary values (zero is valid, only negatives are rejected) ---


def test_zero_valued_parameters_accepted() -> None:
    edge = Edge("1", "2", 0.0, 0.0)
    commodity = Commodity("apples", "1", "2", 0.0)

    instance = _instance_with(edge, commodity, budget=0.0)

    assert instance.budget == 0.0


def test_commodity_with_same_producer_and_consumer_accepted() -> None:
    edge = Edge("1", "2", 3.5, 7.2)
    commodity = Commodity("apples", "1", "1", 15.3)

    _instance_with(edge, commodity)


def test_instance_with_no_edges_or_commodities_accepted() -> None:
    instance = Instance(nodes={"1": Node("1")}, edges={}, commodities={}, budget=0.0)

    assert len(instance.nodes) == 1


# --- Path validation ---


def test_multi_hop_path_is_valid(well_formed_instance: Instance) -> None:
    # Fixture's commodity goes 1 -> 2 -> 3; construction succeeding is the assertion.
    assert well_formed_instance.commodities["apples"].consumer == "3"


def test_one_commodity_without_path_among_valid_ones_raises() -> None:
    nodes = {"1": Node("1"), "2": Node("2"), "3": Node("3")}
    edges = {("1", "2"): Edge("1", "2", 3.5, 7.2)}
    reachable = Commodity("apples", "1", "2", 15.3)
    unreachable = Commodity("bananas", "1", "3", 15.3)

    with pytest.raises(InvalidCommodityError):
        Instance(
            nodes=nodes,
            edges=edges,
            commodities={reachable.id: reachable, unreachable.id: unreachable},
            budget=25.2,
        )


# --- Validation ordering: unknown nodes are reported before domain/path errors ---


def test_unknown_node_reported_before_negative_parameter() -> None:
    edge = Edge("1", "3", -3.5, 7.2)
    commodity = Commodity("apples", "1", "2", 15.3)

    with pytest.raises(UnknownNodeError):
        _instance_with(edge, commodity)


def test_negative_parameter_reported_before_missing_path() -> None:
    edge = Edge("1", "2", -3.5, 7.2)
    commodity = Commodity("apples", "2", "1", 15.3)

    with pytest.raises(ParameterDomainError):
        _instance_with(edge, commodity)


# --- graph() ---


def test_graph_has_expected_nodes_and_directed_edges(well_formed_instance: Instance) -> None:
    graph = well_formed_instance.graph()

    assert set(graph.nodes) == {"1", "2", "3"}
    assert set(graph.edges) == {("1", "2"), ("2", "3")}
    assert not graph.has_edge("2", "1")


def test_graph_is_a_fresh_view_each_call(well_formed_instance: Instance) -> None:
    graph = well_formed_instance.graph()
    graph.add_node("extra")

    assert "extra" not in well_formed_instance.graph().nodes


# --- Dataclass behaviour ---


def test_edge_key_is_src_dest_pair() -> None:
    assert Edge("1", "2", 3.5, 7.2).key == ("1", "2")


def test_equal_dataclasses_hash_equal() -> None:
    assert Node("1") == Node("1")
    assert hash(Node("1")) == hash(Node("1"))
    assert hash(Edge("1", "2", 3.5, 7.2)) == hash(Edge("1", "2", 3.5, 7.2))
    assert hash(Commodity("apples", "1", "2", 15.3)) == hash(Commodity("apples", "1", "2", 15.3))


def test_dataclasses_are_frozen(well_formed_instance: Instance) -> None:
    with pytest.raises(FrozenInstanceError):
        well_formed_instance.nodes["1"].id = "x"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        well_formed_instance.edges[("1", "2")].capacity = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        well_formed_instance.commodities["apples"].unmet_penalty = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        well_formed_instance.budget = 0.0  # type: ignore[misc]


# --- validate_scenarios ---


def test_validate_scenarios_accepts_matching_commodity_ids(
    well_formed_instance: Instance,
) -> None:
    scenarios = ScenarioSet.equiprobable([{"apples": 1.0}, {"apples": 2.0}])

    well_formed_instance.validate_scenarios(scenarios)


def test_validate_scenarios_accepts_multiple_commodities() -> None:
    nodes = {"1": Node("1"), "2": Node("2")}
    edges = {("1", "2"): Edge("1", "2", 3.5, 7.2)}
    commodities = {
        "apples": Commodity("apples", "1", "2", 15.3),
        "bananas": Commodity("bananas", "1", "2", 4.0),
    }
    instance = Instance(nodes, edges, commodities, budget=25.2)
    scenarios = ScenarioSet.equiprobable([{"apples": 1.0, "bananas": 2.0}])

    instance.validate_scenarios(scenarios)


def test_validate_scenarios_missing_commodity_raises(well_formed_instance: Instance) -> None:
    # Instance has "apples"; the scenarios only know "bananas".
    scenarios = ScenarioSet.equiprobable([{"bananas": 1.0}])

    with pytest.raises(ScenarioMismatchError):
        well_formed_instance.validate_scenarios(scenarios)


def test_validate_scenarios_partially_missing_commodity_raises() -> None:
    nodes = {"1": Node("1"), "2": Node("2")}
    edges = {("1", "2"): Edge("1", "2", 3.5, 7.2)}
    commodities = {
        "apples": Commodity("apples", "1", "2", 15.3),
        "bananas": Commodity("bananas", "1", "2", 4.0),
    }
    instance = Instance(nodes, edges, commodities, budget=25.2)
    scenarios = ScenarioSet.equiprobable([{"apples": 1.0}])

    with pytest.raises(ScenarioMismatchError):
        instance.validate_scenarios(scenarios)


def test_validate_scenarios_extra_commodity_raises(well_formed_instance: Instance) -> None:
    scenarios = ScenarioSet.equiprobable([{"apples": 1.0, "cherries": 2.0}])

    with pytest.raises(ScenarioMismatchError):
        well_formed_instance.validate_scenarios(scenarios)
