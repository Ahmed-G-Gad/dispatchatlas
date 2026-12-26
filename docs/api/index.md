# API reference

The reference documents every public module of DispatchAtlas, generated from
the docstrings of the installed code. The package is organised in layers,
each depending only on packages above it in this list:

| Package | Holds |
| --- | --- |
| [`dispatchatlas.core`](core.md) | the data model, objectives, feasibility checking, seeds, serialization, and the solver contract. It has no third-party dependency |
| [`dispatchatlas.references`](references.md) | the bibliography of the implemented methods |
| [`dispatchatlas.solvers`](solvers.md) | the solver registry, the search run-time, the schedule builder, and every solver |
| [`dispatchatlas.benchmarks`](benchmarks.md) | benchmark families, published suites, file readers, catalogs, and instance features |
| [`dispatchatlas.online`](online.md) | the online loop: traces of arrivals and failures, planners charged in simulated time, the runner, recovery measures, and record files |
| [`dispatchatlas.processes`](processes.md) | pinned child processes for caller-defined calls, the rows file, process groups, a snapshot of the machine's processes, detached launch, and watching a run |
| [`dispatchatlas.experiments`](experiments.md) | experiment files, planning, execution, records, the check of an experiment directory, and replay |
| [`dispatchatlas.analysis`](analysis.md) | datasets, statistics, tables, figures, and bundles |
| [`dispatchatlas.tuning`](tuning.md) | parameter spaces, racing, and iterated racing, which configure a solver's parameters on a set of instances |
| [`dispatchatlas.cli`](references.md#dispatchatlas.cli) | the command line, a thin layer over the others |

Each package re-exports its main names, so `from dispatchatlas.core import
Problem` and `from dispatchatlas.solvers import solve` work. The reference
documents every name in the module that defines it. The solvers are grouped
by kind: [heuristics and local search](solvers-heuristics.md),
[population and swarm methods](solvers-population.md),
[multi-objective methods](solvers-multiobjective.md),
[learning methods](solvers-learning.md),
[exact and hybrid methods](solvers-exact.md), and
[job shop methods](solvers-shop.md). The analysis has separate
pages for its [statistics](analysis-stats.md) and its
[figures](analysis-figures.md).

Names that start with an underscore are private and may change without
notice. The exceptions of `dispatchatlas.core.errors` derive from
`DispatchAtlasError`, and also from the matching built-in exception, such as
`ValueError` for `ConfigError` and `ModelError`, and `ImportError` for
`MissingDependencyError`. A refused argument can also raise a plain
`ValueError`.
