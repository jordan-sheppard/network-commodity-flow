"""Random instance generators for experiments."""

import numpy as np

from ncf.instance import Instance


def grid_instance(
    rows: int,
    cols: int,
    n_commodities: int,
    rng: np.random.Generator,
    budget: float,
) -> Instance:
    """Generate a bidirectional grid network with random commodities.

    Args:
        rows: Grid rows.
        cols: Grid columns.
        n_commodities: Number of commodities to draw.
        rng: Source of randomness.
        budget: Buildout budget.

    Returns:
        A validated instance (every commodity has a path).
    """
    # TODO(you): nodes "r{i}c{j}"; edges to 4-neighbours in both directions with random
    #   capacity / buildout_cost; commodities pick distinct random producer/consumer pairs
    #   with a random unmet_penalty (make it large vs buildout costs so building pays off).
    raise NotImplementedError
