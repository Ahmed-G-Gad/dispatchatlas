# API reference

The reference documents every public module of SchedEval, generated from
the docstrings of the installed code. The package is organised in layers,
each depending only on packages above it in this list:

| Package | Holds |
| --- | --- |
| [`schedeval.core`](core.md) | the data model, objectives, feasibility checking, seeds, serialization, and the solver contract; no third-party dependency |
| [`schedeval.references`](references.md) | the bibliography of the implemented methods |
| [`schedeval.benchmarks`](benchmarks.md) | benchmark families, published suites, file readers, catalogs, and instance features |
| [`schedeval.solvers`](solvers.md) | the solver registry, the search run-time, the schedule builder, and every solver |
| [`schedeval.online`](online.md) | the online loop: traces of arrivals and failures, planners charged in simulated time, the runner, recovery measures, and record files |
| [`schedeval.processes`](processes.md) | pinned child processes for caller-defined calls, the rows file, process groups and snapshots, detached launch, and watching a run |
| [`schedeval.campaigns`](campaigns.md) | campaign files, planning, execution, records, the check of a campaign directory, and replay |
| [`schedeval.analysis`](analysis.md) | datasets, statistics, tables, figures, and bundles |
| [`schedeval.cli`](references.md#schedeval.cli) | the command line, a thin layer over the others |

Each package re-exports its main names, so `from schedeval.core import
Problem` and `from schedeval.solvers import solve` work; the reference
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
notice. Errors the library raises on purpose derive from
`SchedEvalError`, and also from the matching built-in exception, such as
`ValueError` for `ConfigError` and `ModelError`, and `ImportError` for
`MissingDependencyError`.
