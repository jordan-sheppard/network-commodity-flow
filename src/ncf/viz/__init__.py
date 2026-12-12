"""Visualization of experiment results (matplotlib; every function returns a Figure).

- `ncf.viz.metrics`: charts of the harness's result rows (cost, risk, builds vs N, by solver).
- `ncf.viz.network`: the network itself, drawn with a solution's builds or a scenario's flows.

Nothing here calls `pyplot.show()`; save figures with `fig.savefig(path)`.
"""
