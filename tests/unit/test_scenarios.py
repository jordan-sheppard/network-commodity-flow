from dataclasses import FrozenInstanceError

import pytest

from ncf.scenarios import InvalidScenarioSetError, Scenario, ScenarioSet


def _scenario(prob: float, apples: float = 1.0, bananas: float = 2.0) -> Scenario:
    return Scenario(demand={"apples": apples, "bananas": bananas}, probability=prob)


# --- ScenarioSet validation ---


def test_empty_scenario_set_raises() -> None:
    with pytest.raises(InvalidScenarioSetError):
        ScenarioSet([])


def test_negative_probability_raises() -> None:
    # Sums to 1, so only the negativity check can trigger.
    with pytest.raises(InvalidScenarioSetError):
        ScenarioSet([_scenario(-0.5), _scenario(1.5)])


def test_probabilities_summing_above_one_raise() -> None:
    with pytest.raises(InvalidScenarioSetError):
        ScenarioSet([_scenario(0.6), _scenario(0.6)])


def test_probabilities_summing_below_one_raise() -> None:
    with pytest.raises(InvalidScenarioSetError):
        ScenarioSet([_scenario(0.3), _scenario(0.3)])


def test_missing_commodity_id_raises() -> None:
    partial = Scenario(demand={"apples": 1.0}, probability=0.5)
    with pytest.raises(InvalidScenarioSetError):
        ScenarioSet([_scenario(0.5), partial])


def test_extra_commodity_id_raises() -> None:
    extra = Scenario(demand={"apples": 1.0, "bananas": 2.0, "cherries": 3.0}, probability=0.5)
    with pytest.raises(InvalidScenarioSetError):
        ScenarioSet([_scenario(0.5), extra])


# --- ScenarioSet happy paths ---


def test_valid_set_constructs_and_preserves_order() -> None:
    first = _scenario(0.2, apples=1.0)
    second = _scenario(0.3, apples=2.0)
    third = _scenario(0.5, apples=3.0)
    scenario_set = ScenarioSet([first, second, third])

    assert len(scenario_set) == 3
    assert list(scenario_set.scenarios) == [first, second, third]


def test_probabilities_summing_to_one_within_float_error_accepted() -> None:
    # Ten 0.1's sum to 0.9999999999999999 in floating point.
    scenario_set = ScenarioSet([_scenario(0.1) for _ in range(10)])
    assert len(scenario_set) == 10


def test_zero_probability_scenario_accepted() -> None:
    scenario_set = ScenarioSet([_scenario(0.0), _scenario(1.0)])
    assert len(scenario_set) == 2


# --- ScenarioSet.equiprobable ---


def test_equiprobable_builds_uniform_scenarios_in_order() -> None:
    demands = [
        {"apples": 1.0, "bananas": 2.0},
        {"apples": 3.0, "bananas": 4.0},
        {"apples": 5.0, "bananas": 6.0},
        {"apples": 7.0, "bananas": 8.0},
    ]
    scenario_set = ScenarioSet.equiprobable(demands)

    assert len(scenario_set) == 4
    for scenario, demand in zip(scenario_set.scenarios, demands, strict=True):
        assert scenario.probability == pytest.approx(0.25)
        assert dict(scenario.demand) == demand


def test_equiprobable_empty_raises() -> None:
    with pytest.raises(InvalidScenarioSetError):
        ScenarioSet.equiprobable([])


def test_equiprobable_single_demand_has_probability_one() -> None:
    scenario_set = ScenarioSet.equiprobable([{"apples": 1.0}])

    assert len(scenario_set) == 1
    assert scenario_set.scenarios[0].probability == 1.0


# --- Dataclass behaviour ---
def test_scenario_and_scenario_set_are_frozen() -> None:
    scenario = _scenario(1.0)
    scenario_set = ScenarioSet([scenario])

    with pytest.raises(FrozenInstanceError):
        scenario.probability = 0.5  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        scenario_set.scenarios = []  # type: ignore[misc]
