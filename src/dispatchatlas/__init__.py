"""DispatchAtlas: reproducible benchmarking of scheduling algorithms.

The package is organised in layers:

- :mod:`dispatchatlas.core`: the data model, objectives, feasibility checking,
  seeds, serialization, and the solver contract.
- :mod:`dispatchatlas.benchmarks`: instance generators, published benchmark
  suites, and file-format readers.
- :mod:`dispatchatlas.solvers`: the solver registry and its heuristics,
  metaheuristics, exact methods, and learning methods.
- :mod:`dispatchatlas.processes`: pinned child processes for caller-defined
  calls, a resumable rows file, and process tools.
- :mod:`dispatchatlas.experiments`: reproducible, resumable experiments.
- :mod:`dispatchatlas.analysis`: statistics, tables, figures, and reports.
- :mod:`dispatchatlas.tuning`: parameter spaces, racing, and iterated racing, which
  configure a solver's parameters on a set of instances.
- :mod:`dispatchatlas.online`: the online loop: traces of arrivals and failures,
  planners charged in simulated time, the runner, recovery measures, and record
  files.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("dispatchatlas")
except PackageNotFoundError:  # pragma: no cover (running from an uninstalled tree)
    __version__ = "0.0.0"

__all__ = ["__version__"]
