"""Plot the toy experiment's results.

Reads results/toy.csv (written by scripts/toy_experiment.py; rerun that script if the CSV
predates the build:<src>-><dest> columns) and saves figures to results/figures/:

    dashboard.png        metrics vs N, one line per solver (cost, objective, units, risk, ...)
    risk_tradeoff.png    out-of-sample cost vs P(violation), each solver's path as N grows
    edge_builds.png      capacity added per edge, by solver, at the largest N
    network_builds.png   the network drawn with each solver's mean build at the largest N
    tail_flows.png       one high-cost demand scenario routed under each solver's build

Run with: uv run python scripts/plot_toy.py
"""

import numpy as np
from matplotlib.figure import Figure
from toy_experiment import EPSILON, RESULTS_PATH, build_config, build_instance

from ncf.harness import read_csv
from ncf.viz import metrics, network

FIGURES_DIR = RESULTS_PATH.parent / "figures"
# Which scenario to route in tail_flows.png: this quantile of recourse cost under the
# expected-cost build, among fresh draws from the experiment's demand distribution.
TAIL_QUANTILE = 0.95
TAIL_SAMPLES = 500
TAIL_SEED = 2026


def save(fig: Figure, name: str) -> None:
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def main() -> None:
    if not RESULTS_PATH.exists():
        raise SystemExit(f"{RESULTS_PATH} not found; run scripts/toy_experiment.py first.")
    rows = read_csv(RESULTS_PATH)
    builds = metrics.mean_builds(rows)
    if not builds:
        raise SystemExit(f"{RESULTS_PATH} has no build columns; rerun scripts/toy_experiment.py.")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    instance = build_instance()
    largest_n = max(int(row["n"]) for row in rows)
    target = (EPSILON, f"target {EPSILON:.0%}")

    save(
        metrics.results_dashboard(rows, violation_target=EPSILON, title="Toy experiment"),
        "dashboard.png",
    )
    save(metrics.plot_risk_tradeoff(rows, reference=target), "risk_tradeoff.png")
    save(metrics.plot_edge_builds(rows), "edge_builds.png")
    save(
        network.plot_build_comparison(
            instance, builds, title=f"Mean capacity added per solver (N = {largest_n})"
        ),
        "network_builds.png",
    )

    distribution = next(iter(build_config(instance).distributions.values()))
    draws = distribution.sample(TAIL_SAMPLES, np.random.default_rng(TAIL_SEED))
    reference_build = builds.get("expected", next(iter(builds.values())))
    scenario = network.select_scenario(instance, reference_build, draws, TAIL_QUANTILE)
    demand = ", ".join(f"{k} {d:.1f}" for k, d in scenario.demand.items())
    save(
        network.plot_flows_comparison(
            instance,
            builds,
            scenario,
            title=f"Routing in a {TAIL_QUANTILE:.0%}-quantile demand scenario ({demand})",
        ),
        "tail_flows.png",
    )


if __name__ == "__main__":
    main()
