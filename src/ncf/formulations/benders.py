"""Benders / L-shaped decomposition (single-cut or multi-cut)."""

from ncf.instance import Instance
from ncf.scenarios import ScenarioSet
from ncf.solution import Solution


class Benders:
    """L-shaped method: master over (x, theta) plus one small LP per scenario.

    Valid here because randomness is only in the right-hand side (demand) and unmet-demand
    slack gives relatively complete recourse, so no feasibility cuts are needed.
    """

    name = "benders"

    def __init__(self, multicut: bool = True, tol: float = 1e-6, max_iter: int = 1000) -> None:
        """Configure the method.

        Args:
            multicut: One theta_s per scenario if True, else a single aggregated theta.
            tol: Stop when (upper - lower) / max(1, |upper|) <= tol.
            max_iter: Iteration cap.
        """
        # TODO(you): store the settings.
        raise NotImplementedError

    def solve(self, instance: Instance, scenarios: ScenarioSet) -> Solution:
        """Run the L-shaped loop.

        Args:
            instance: Deterministic problem data.
            scenarios: Finite scenario set.

        Returns:
            The best first-stage build found, with bound and iteration count in `info`.
        """
        # TODO(you):
        #  1. Master: x[e] >= 0, theta (or theta_s), budget constraint; min cost*x + theta.
        #  2. Subproblem for fixed x_hat: reuse the fixed-x recourse LP builder from
        #     ncf.evaluation (the SAME LP used for out-of-sample evaluation).
        #  3. Cut from duals: with pi_e = dual of capacity row e and the demand-side duals,
        #     theta_s >= Q_s(x_hat) + sum_e pi_e * (x[e] - x_hat[e])  (sign depends on how the
        #     constraint is written; derive and unit-test against ExtensiveForm).
        #  4. Loop: solve master (lower bound), solve subproblems (upper bound = cost*x_hat +
        #     expected recourse), add cuts, stop on gap <= tol or max_iter.
        raise NotImplementedError
