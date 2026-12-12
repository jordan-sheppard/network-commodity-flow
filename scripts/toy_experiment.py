"""Toy end-to-end experiment: compare the problem variants on a small hand-built network.

Runs SAA with the extensive form for each variant, evaluates every build out of sample, prints a
summary table (averaged over replications), and writes the per-replication rows to
results/toy.csv.

Run from the repository root with:
    uv run scripts/toy_experiment.py
"""

import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from ncf.distributions import IndependentLognormalDemand
from ncf.formulations.base import Solver
from ncf.formulations.extensive import ExtensiveForm
from ncf.harness import ExperimentConfig, Row, run_experiments, write_csv
from ncf.instance import Commodity, Edge, Instance, Node
from ncf.variants import ChanceConstrained, CVaRChanceApproximation, MeanCVaR

RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "toy.csv"

# Risk settings shared by the variants and the out-of-sample metrics, so they line up:
# "at most 10% of a scenario's demand unmet, except in at most 10% of scenarios".
TAU = 0.1
EPSILON = 0.1


def build_instance() -> Instance:
    """A plant shipping two products to two cities through two hubs.

    plant -> hub_n -> city_1        Both cities can be reached through either hub, and
          \\       \\ city_2         hub_n can forward to hub_s, so flow has to be routed
           > hub_s -> city_1        and capacity can be added where it helps most.
                   \\ city_2
    """
    nodes = {n: Node(n) for n in ("plant", "hub_n", "hub_s", "city_1", "city_2")}
    edge_list = [
        # (src, dest, initial capacity, buildout cost per unit)
        Edge("plant", "hub_n", 6.0, 2.0),
        Edge("plant", "hub_s", 5.0, 1.5),
        Edge("hub_n", "hub_s", 3.0, 1.0),
        Edge("hub_n", "city_1", 4.0, 1.0),
        Edge("hub_s", "city_1", 3.0, 1.0),
        Edge("hub_n", "city_2", 2.0, 2.5),
        Edge("hub_s", "city_2", 3.0, 1.0),
    ]
    commodities = {
        # City 1's product is more valuable to deliver than city 2's.
        "widgets": Commodity("widgets", "plant", "city_1", unmet_penalty=10.0),
        "gadgets": Commodity("gadgets", "plant", "city_2", unmet_penalty=6.0),
    }
    return Instance(
        nodes=nodes,
        edges={edge.key: edge for edge in edge_list},
        commodities=commodities,
        # Total units of capacity that may be added. Most demand crosses two edges, so each
        # extra unit delivered costs ~2 units of budget; 15 was too little for the chance
        # constraints to be satisfiable on most samples.
        budget=40.0,
    )


def build_config(instance: Instance) -> ExperimentConfig:
    """Four variants, two SAA sample sizes, a few replications, and a 1000-scenario evaluation."""
    # sigma = 0.4 keeps the demand tail moderate; with sigma = 0.6 single draws ~3x the mean made
    # the service-level constraints unsatisfiable within the budget.
    demand = IndependentLognormalDemand(instance, mean={"widgets": 8.0, "gadgets": 6.0}, sigma=0.4)
    solvers: dict[str, Solver] = {
        "expected": ExtensiveForm(),
        "chance": ExtensiveForm(variant=ChanceConstrained(tau=TAU, epsilon=EPSILON)),
        "cvar_approx": ExtensiveForm(variant=CVaRChanceApproximation(tau=TAU, epsilon=EPSILON)),
        "mean_cvar": ExtensiveForm(variant=MeanCVaR(epsilon=EPSILON, lam=0.5)),
    }
    return ExperimentConfig(
        instances={"toy": instance},
        distributions={"lognormal": demand},
        solvers=solvers,
        sample_sizes=[10, 50],
        replications=3,
        n_eval=1000,
        seed=0,
        eval_tau=TAU,
        eval_epsilon=EPSILON,
    )


def print_progress(row: Row) -> None:
    """One line per finished replication."""
    print(
        f"  {row['solver']:<12} N={row['n']:<4} rep={row['replication']}  "
        f"status={row['status']:<8} objective={float(row['objective']):8.3f}  "
        f"({float(row['runtime_s']):.3f}s)"
    )


def print_summary(rows: list[Row]) -> None:
    """Average each metric over the feasible replications, per (solver, N).

    "feas" counts replications that produced a solution; infeasible ones have NaN values and are
    left out of the averages (a group with none feasible shows nan).
    """
    groups: dict[tuple[str, int], list[Row]] = defaultdict(list)
    for row in rows:
        groups[(str(row["solver"]), int(row["n"]))].append(row)

    def avg(group: list[Row], column: str) -> float:
        values = [float(row[column]) for row in group if not math.isnan(float(row[column]))]
        return mean(values) if values else math.nan

    header = (
        f"{'solver':<12} {'N':>4} {'feas':>5} {'in-sample':>10} {'out-sample':>11} "
        f"{'units':>7} {'P(viol)':>8} {'CVaR(Q)':>8} {'time(s)':>8}"
    )
    print(header)
    print("-" * len(header))
    for (solver, n), group in groups.items():
        print(
            f"{solver:<12} {n:>4} {group[0]['saa_feasible_replications']:>3}/{len(group):<1} "
            f"{avg(group, 'objective'):>10.3f} "
            f"{avg(group, 'eval_mean'):>11.3f} {avg(group, 'units_built'):>7.2f} "
            f"{avg(group, 'eval_violation_probability'):>8.3f} "
            f"{avg(group, 'eval_recourse_cvar'):>8.3f} {avg(group, 'runtime_s'):>8.3f}"
        )
    print(
        f"\nP(viol) = out-of-sample P(unmet > {TAU:.0%} of demand), target <= {EPSILON:.0%} for "
        f"'chance' and 'cvar_approx'. CVaR(Q) = mean recourse cost of the worst {EPSILON:.0%}."
    )


def main() -> None:
    """Build the experiment, run it, and report the results."""
    instance = build_instance()
    config = build_config(instance)

    print("Running replications...")
    rows = run_experiments(config, on_row=print_progress)

    print("\nAverages over replications:")
    print_summary(rows)

    write_csv(rows, RESULTS_PATH)
    print(f"\nWrote {len(rows)} rows to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
