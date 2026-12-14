"""SchedEval: reproducible benchmarking of scheduling algorithms.

The package is organised in layers:

- :mod:`schedeval.core`: the data model, objectives, feasibility checking,
  seeds, serialization, and the solver contract.
- :mod:`schedeval.benchmarks`: instance generators, published benchmark
  suites, and file-format readers.
- :mod:`schedeval.solvers`: the solver registry and its heuristics,
  metaheuristics, exact methods, and learning methods.
- :mod:`schedeval.processes`: pinned child processes for caller-defined
  calls, a resumable rows file, and process tools.
- :mod:`schedeval.campaigns`: reproducible, resumable experiments.
- :mod:`schedeval.analysis`: statistics, tables, figures, and reports.
- :mod:`schedeval.tuning`: parameter spaces, racing, and iterated racing, which
  configure a solver's parameters on a set of instances.
- :mod:`schedeval.online`: the online loop: traces of arrivals and failures,
  planners charged in simulated time, the runner, recovery measures, and record
  files.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("schedeval")
except PackageNotFoundError:  # pragma: no cover - running from an uninstalled tree
    __version__ = "0.0.0"

__all__ = ["__version__"]
