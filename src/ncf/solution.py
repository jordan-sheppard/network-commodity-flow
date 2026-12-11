"""Result container returned by every solver."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Solution:
    """Outcome of solving a 2-stage problem over a `ScenarioSet`.

    Attributes:
        build: First-stage decision: units of capacity added, keyed by `(src, dest)`.
        objective: Total cost = buildout cost + expected recourse cost (SAA estimate).
        bound: Best proven lower bound (equals `objective` for an exact solve).
        runtime_s: Wall-clock solve time in seconds.
        status: Solver status string (e.g. "optimal", "time_limit").
        info: Method-specific extras (Benders iterations, MIP gap, cut counts, ...).
    """

    build: dict[tuple[str, str], float]
    objective: float
    bound: float
    runtime_s: float
    status: str
    info: dict[str, float] = field(default_factory=dict)
