import numpy as np
import pytest

from ncf.distributions import IndependentLognormalDemand, InvalidDistributionError
from ncf.instance import Commodity, Edge, Instance, Node


@pytest.fixture
def instance() -> Instance:
    nodes = {"a": Node("a"), "b": Node("b")}
    edges = {("a", "b"): Edge("a", "b", 3.0, 1.0)}
    commodities = {
        "apples": Commodity("apples", "a", "b", 5.0),
        "bananas": Commodity("bananas", "a", "b", 2.0),
    }
    return Instance(nodes, edges, commodities, budget=10.0)


MEANS = {"apples": 4.0, "bananas": 10.0}


# --- Sampling ---


def test_sample_shape_keys_and_probabilities(instance: Instance) -> None:
    dist = IndependentLognormalDemand(instance, MEANS, sigma=0.5)
    scenarios = dist.sample(7, np.random.default_rng(0))

    assert len(scenarios) == 7
    for scenario in scenarios.scenarios:
        assert set(scenario.demand) == {"apples", "bananas"}
        assert scenario.probability == pytest.approx(1 / 7)
        assert all(d > 0 for d in scenario.demand.values())


def test_sample_is_compatible_with_instance(instance: Instance) -> None:
    dist = IndependentLognormalDemand(instance, MEANS, sigma=0.5)

    instance.validate_scenarios(dist.sample(3, np.random.default_rng(0)))


def test_same_seed_reproduces_samples(instance: Instance) -> None:
    dist = IndependentLognormalDemand(instance, MEANS, sigma=0.5)

    first = dist.sample(5, np.random.default_rng(42))
    second = dist.sample(5, np.random.default_rng(42))

    assert [s.demand for s in first.scenarios] == [s.demand for s in second.scenarios]


def test_different_seeds_give_different_samples(instance: Instance) -> None:
    dist = IndependentLognormalDemand(instance, MEANS, sigma=0.5)

    first = dist.sample(5, np.random.default_rng(1))
    second = dist.sample(5, np.random.default_rng(2))

    assert [s.demand for s in first.scenarios] != [s.demand for s in second.scenarios]


def test_zero_sigma_is_deterministic_at_the_mean(instance: Instance) -> None:
    dist = IndependentLognormalDemand(instance, MEANS, sigma=0.0)

    for scenario in dist.sample(4, np.random.default_rng(0)).scenarios:
        assert dict(scenario.demand) == pytest.approx(MEANS)


def test_sample_mean_matches_requested_mean(instance: Instance) -> None:
    # Checks the mu = log(mean) - sigma^2 / 2 correction. With sigma = 0.5 the coefficient of
    # variation is sqrt(exp(0.25) - 1) ~ 0.53, so the standard error over 200k draws is ~0.12%
    # of the mean; a 1% tolerance is > 8 standard errors. Without the correction the mean would
    # be off by exp(0.125) - 1 ~ 13%.
    dist = IndependentLognormalDemand(instance, MEANS, sigma=0.5)
    scenarios = dist.sample(200_000, np.random.default_rng(0))

    for k, mean in MEANS.items():
        sample_mean = np.mean([s.demand[k] for s in scenarios.scenarios])
        assert sample_mean == pytest.approx(mean, rel=0.01)


# --- Validation ---


def test_means_must_match_commodities(instance: Instance) -> None:
    with pytest.raises(InvalidDistributionError):
        IndependentLognormalDemand(instance, {"apples": 4.0}, sigma=0.5)  # missing bananas
    with pytest.raises(InvalidDistributionError):
        IndependentLognormalDemand(instance, {**MEANS, "cherries": 1.0}, sigma=0.5)  # extra


@pytest.mark.parametrize("bad_mean", [0.0, -1.0])
def test_nonpositive_mean_raises(instance: Instance, bad_mean: float) -> None:
    with pytest.raises(InvalidDistributionError):
        IndependentLognormalDemand(instance, {"apples": bad_mean, "bananas": 10.0}, sigma=0.5)


def test_negative_sigma_raises(instance: Instance) -> None:
    with pytest.raises(InvalidDistributionError):
        IndependentLognormalDemand(instance, MEANS, sigma=-0.1)


@pytest.mark.parametrize("n", [0, -3])
def test_nonpositive_sample_size_raises(instance: Instance, n: int) -> None:
    dist = IndependentLognormalDemand(instance, MEANS, sigma=0.5)
    with pytest.raises(InvalidDistributionError):
        dist.sample(n, np.random.default_rng(0))
