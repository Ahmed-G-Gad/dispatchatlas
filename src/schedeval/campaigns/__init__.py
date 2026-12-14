"""Reproducible, resumable experiment campaigns.

A campaign runs every solver of a roster on every problem of its instance
sources, under every stopping protocol, with seeds shared across solvers, and
stores one JSON record per run::

    from schedeval.campaigns import load_campaign, read_runs, run

    campaign = load_campaign("campaign.toml")
    summary = run(campaign, "results")  # resumes when called again
    records = read_runs(summary.directory)

The modules, in the order a campaign meets them:

- :mod:`~schedeval.campaigns.config` and :mod:`~schedeval.campaigns.io`:
  the campaign and its strict TOML or JSON file, and the config hash;
- :mod:`~schedeval.campaigns.planning`: problems, seeds, run ids, and the
  plan, checked by :mod:`~schedeval.campaigns.compatibility` and
  :mod:`~schedeval.campaigns.fairness`;
- :mod:`~schedeval.campaigns.estimation`: run counts and time bounds;
- :mod:`~schedeval.campaigns.costs`: seconds per evaluation measured on run
  records, and the budget a campaign can afford;
- :mod:`~schedeval.campaigns.runner`, :mod:`~schedeval.campaigns.backends`,
  :mod:`~schedeval.campaigns.execution`,
  :mod:`~schedeval.campaigns.timeout`, and
  :mod:`~schedeval.campaigns.processors`: execution with retries, hard time
  limits, resumption, and the processors the workers run on;
- :mod:`~schedeval.campaigns.records`, :mod:`~schedeval.campaigns.store`,
  and :mod:`~schedeval.campaigns.environment`: what is written, where, and
  in which environment;
- :mod:`~schedeval.campaigns.checking`: the check of a campaign directory
  before its results are used;
- :mod:`~schedeval.campaigns.replaying`: verification that runs reproduce.
"""

from schedeval.campaigns.checking import CheckReport, Finding, check_campaign
from schedeval.campaigns.compatibility import Caveat, Compatibility, Exclusion
from schedeval.campaigns.config import (
    Campaign,
    CatalogSource,
    DirectorySource,
    Execution,
    FamilySource,
    FileSource,
    InstanceSource,
    Protocol,
    SolverSpec,
    SuiteSource,
)
from schedeval.campaigns.costs import Cost, CostModel, first_fitting, largest_budget
from schedeval.campaigns.environment import capture_environment
from schedeval.campaigns.estimation import Estimate, estimate
from schedeval.campaigns.fairness import Fairness
from schedeval.campaigns.io import (
    campaign_from_dict,
    campaign_to_dict,
    load_campaign,
    loads_campaign,
)
from schedeval.campaigns.planning import (
    Plan,
    PlannedProblem,
    PlannedRun,
    check_compatibility,
    plan,
)
from schedeval.campaigns.records import (
    Category,
    FailureRecord,
    Outcome,
    Provenance,
    RunRecord,
    SessionRecord,
)
from schedeval.campaigns.replaying import ReplayEntry, ReplayReport, Verdict, replay
from schedeval.campaigns.runner import RunSummary, run
from schedeval.campaigns.store import (
    Strays,
    campaign_directory,
    read_campaign,
    read_failures,
    read_plan,
    read_runs,
    read_sessions,
    read_strays,
)

__all__ = [
    "Campaign",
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
    "ReplayReport",
    "RunRecord",
    "RunSummary",
    "SessionRecord",
    "SolverSpec",
    "Strays",
    "SuiteSource",
    "Verdict",
    "campaign_directory",
    "campaign_from_dict",
    "campaign_to_dict",
    "capture_environment",
    "check_campaign",
    "check_compatibility",
    "estimate",
    "first_fitting",
    "largest_budget",
    "load_campaign",
    "loads_campaign",
    "plan",
    "read_campaign",
    "read_failures",
    "read_plan",
    "read_runs",
    "read_sessions",
    "read_strays",
    "replay",
    "run",
]
