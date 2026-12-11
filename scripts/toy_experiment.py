"""Toy end-to-end experiment (stub: shows the intended call flow)."""

from ncf.harness import ExperimentConfig, run_experiments


def main() -> None:
    """Build a small experiment and print its results."""
    # TODO(you):
    #   1. instance = a hand-built 3-node Instance (or generators.grid_instance(...)).
    #   2. dist = IndependentLognormalDemand(instance, mean={...}, sigma=0.5).
    #   3. config = ExperimentConfig(
    #          instances={"toy": instance}, distributions={"lognormal": dist},
    #          solvers=[ExtensiveForm(), Benders()], sample_sizes=[10, 50, 200],
    #          replications=10, n_eval=10_000, seed=0)
    #   4. rows = run_experiments(config); print/aggregate them (e.g. plot objective vs N).
    _ = (ExperimentConfig, run_experiments)
    raise NotImplementedError


if __name__ == "__main__":
    main()
