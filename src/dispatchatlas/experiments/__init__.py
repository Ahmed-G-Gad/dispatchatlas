"""Reproducible, resumable experiments.

An experiment runs every solver of a roster on every problem of its instance
sources, under every stopping protocol, with seeds shared across solvers, and
stores one JSON record per run::

    from dispatchatlas.experiments import load_experiment, read_runs, run

    experiment = load_experiment("experiment.toml")
    summary = run(experiment, "results")  # resumes when called again
    records = read_runs(summary.directory)

The modules, in the order an experiment meets them:

- :mod:`~dispatchatlas.experiments.config` and :mod:`~dispatchatlas.experiments.io`:
  the experiment and its strict TOML or JSON file, and the config hash.
- :mod:`~dispatchatlas.experiments.planning`: problems, seeds, run ids, and the
  plan, checked by :mod:`~dispatchatlas.experiments.compatibility` and
  :mod:`~dispatchatlas.experiments.fairness`.
- :mod:`~dispatchatlas.experiments.estimation`: run counts and time bounds.
- :mod:`~dispatchatlas.experiments.costs`: seconds per evaluation measured on run
  records, and the budget an experiment can afford.
- :mod:`~dispatchatlas.experiments.runner`, :mod:`~dispatchatlas.experiments.backends`,
  :mod:`~dispatchatlas.experiments.execution`,
  :mod:`~dispatchatlas.experiments.timeout`, and
  :mod:`~dispatchatlas.experiments.processors`: execution with retries, hard time
  limits, resumption, and the processors the workers run on.
- :mod:`~dispatchatlas.experiments.records`, :mod:`~dispatchatlas.experiments.store`,
  and :mod:`~dispatchatlas.experiments.environment`: what is written, where, and
  in which environment.
- :mod:`~dispatchatlas.experiments.checking`: the check of an experiment directory
  before its results are used.
- :mod:`~dispatchatlas.experiments.replaying`: verification that runs reproduce.
"""

from dispatchatlas.experiments.checking import CheckReport, Finding, check_experiment
from dispatchatlas.experiments.compatibility import Caveat, Compatibility, Exclusion
from dispatchatlas.experiments.config import (
    CatalogSource,
    DirectorySource,
    Execution,
    Experiment,
    FamilySource,
    FileSource,
    InstanceSource,
    Protocol,
    SolverSpec,
    SuiteSource,
)
from dispatchatlas.experiments.costs import Cost, CostModel, first_fitting, largest_budget
from dispatchatlas.experiments.environment import capture_environment
from dispatchatlas.experiments.estimation import Estimate, estimate
from dispatchatlas.experiments.fairness import Fairness
from dispatchatlas.experiments.io import (
    experiment_from_dict,
    experiment_to_dict,
    load_experiment,
    loads_experiment,
)
from dispatchatlas.experiments.planning import (
    Plan,
    PlannedProblem,
    PlannedRun,
    check_compatibility,
    plan,
)
from dispatchatlas.experiments.records import (
    Category,
    FailureRecord,
    Outcome,
    Provenance,
    RunRecord,
    SessionRecord,
)
from dispatchatlas.experiments.replaying import ReplayEntry, ReplayOutcome, ReplayReport, replay
from dispatchatlas.experiments.runner import RunSummary, run
from dispatchatlas.experiments.store import (
    Strays,
    experiment_directory,
    read_experiment,
    read_failures,
    read_plan,
    read_runs,
    read_sessions,
    read_strays,
)

__all__ = [
    "CatalogSource",
    "Category",
    "Caveat",
    "CheckReport",
    "Compatibility",
    "Cost",
    "CostModel",
    "DirectorySource",
    "Estimate",
    "Exclusion",
    "Execution",
    "Experiment",
    "FailureRecord",
    "Fairness",
    "FamilySource",
    "FileSource",
    "Finding",
    "InstanceSource",
    "Outcome",
    "Plan",
    "PlannedProblem",
    "PlannedRun",
    "Protocol",
    "Provenance",
    "ReplayEntry",
    "ReplayOutcome",
    "ReplayReport",
    "RunRecord",
    "RunSummary",
    "SessionRecord",
    "SolverSpec",
    "Strays",
    "SuiteSource",
    "capture_environment",
    "check_compatibility",
    "check_experiment",
    "estimate",
    "experiment_directory",
    "experiment_from_dict",
    "experiment_to_dict",
    "first_fitting",
    "largest_budget",
    "load_experiment",
    "loads_experiment",
    "plan",
    "read_experiment",
    "read_failures",
    "read_plan",
    "read_runs",
    "read_sessions",
    "read_strays",
    "replay",
    "run",
]
