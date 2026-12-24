"""Online scheduling: a loop that plans while workflows arrive and nodes fail.

A static solver sees every task at once. An online scheduler sees workflows
as they arrive, cannot move what has started, loses the work running on a
node that fails, and pays for its own computation in the time it schedules.
This package runs that loop, deterministically and with every raw record
kept:

- :mod:`~dispatchatlas.online.events`: workflows, arrivals, failures,
  repairs, and the :class:`Trace` that holds them, with a content hash.
- :mod:`~dispatchatlas.online.generators`: seeded Poisson and submitted
  arrivals, and failures and repairs from an availability model, on common
  random numbers.
- :mod:`~dispatchatlas.online.failures`: failures by the laws of each tier
  from a long-run start, their intensity, and injected failures.
- :mod:`~dispatchatlas.online.state`: task statuses, attempts, and the
  :class:`SystemState` a planner sees.
- :mod:`~dispatchatlas.online.planning`: the :class:`Planner` protocol, the
  :class:`Plan` it returns, its :class:`Budget`, and the
  :class:`PlanningClock` that charges planning in simulated time.
- :mod:`~dispatchatlas.online.planners`: the greedy reference
  :class:`OnlineEft`, :class:`EventHeft` and :class:`WarmRestart` of a static solver.
- :mod:`~dispatchatlas.online.runner`: :func:`run_online`, the loop, and
  the rules it follows.
- :mod:`~dispatchatlas.online.metrics`: response times and recovery after
  each event.
- :mod:`~dispatchatlas.online.readings`: readings of finished runs for an
  analysis: passes over budget, the starts that answers decided, recovery
  against a reference run, and the costs of passes.
- :mod:`~dispatchatlas.online.records`: one compressed JSON-lines record file
  per job, written atomically, read strictly.
- :mod:`~dispatchatlas.online.validation`: :func:`check_run`, an independent
  check of an executed schedule.
- :mod:`~dispatchatlas.online.lower_bounds`: :func:`response_bounds`, lower
  bounds on the mean response time of workflows of a trace.
- :mod:`~dispatchatlas.online.clairvoyant`: :func:`clairvoyant_heft`, a
  schedule made with every event of a trace known.
- :mod:`~dispatchatlas.online.trace_analysis`: decision points, events,
  failures, starts, utilisation, the work of each tier and the
  communication-to-computation ratio of a trace, from the records of one run.
- :mod:`~dispatchatlas.online.arrival_gaps`: the gaps between arrivals beside
  those of a Poisson process.

The package sits above :mod:`dispatchatlas.solvers`, whose schedule builder
it uses, and :mod:`dispatchatlas.benchmarks`, whose instance features it uses,
and below :mod:`dispatchatlas.experiments`.
"""

from dispatchatlas.online.clairvoyant import ClairvoyantSchedule, PlacedTask, clairvoyant_heft
from dispatchatlas.online.events import (
    TRACE_FORMAT,
    Arrival,
    Event,
    EventKind,
    Failure,
    Repair,
    Trace,
    Workflow,
    down_intervals,
    is_initial_outage,
    workflows_from_problem,
)
from dispatchatlas.online.failures import (
    FAILURE_TRACE_ARCHIVE,
    FailureIntensity,
    FailureProneTrace,
    InjectedFailure,
    failure_intensity,
    failure_prone_trace,
    failure_rates,
    inject_failures,
    stationary_availability_events,
)
from dispatchatlas.online.generators import (
    AlternatingRenewal,
    Distribution,
    Exponential,
    LogNormal,
    RateAdjustment,
    StationaryDistribution,
    Weibull,
    as_workflow,
    availability_events,
    poisson_arrivals,
    poisson_arrivals_at_load,
    rate_for_load,
    submitted_arrivals,
    submitted_arrivals_at_load,
    times_at_rate,
    workflow_work,
)
from dispatchatlas.online.lower_bounds import ResponseBounds, response_bounds
from dispatchatlas.online.metrics import cohort_response, recovery
from dispatchatlas.online.planners import EventHeft, OnlineEft, RecordingPlanner, WarmRestart
from dispatchatlas.online.planning import (
    Budget,
    BudgetExhausted,
    Estimate,
    PassOutcome,
    Plan,
    Planner,
    PlanningClock,
    PlanningContext,
    Residual,
)
from dispatchatlas.online.readings import (
    AnsweredStarts,
    OverBudgetPass,
    OverBudgetPasses,
    PassCost,
    ReferenceRecovery,
    answered_starts,
    over_budget_passes,
    pass_cost_share,
    pass_costs,
    reference_recovery,
    restricted_mean_recovery,
    restricted_mean_recovery_difference,
)
from dispatchatlas.online.records import RECORDS_FORMAT, RecordWriter, read_records, write_records
from dispatchatlas.online.runner import (
    RESULT_FORMAT,
    OnlineResult,
    PassRule,
    online_problem,
    run_online,
)
from dispatchatlas.online.state import Attempt, AttemptOutcome, SystemState, TaskStatus
from dispatchatlas.online.validation import check_run

__all__ = [
    "FAILURE_TRACE_ARCHIVE",
    "RECORDS_FORMAT",
    "RESULT_FORMAT",
    "TRACE_FORMAT",
    "AlternatingRenewal",
    "AnsweredStarts",
    "Arrival",
    "Attempt",
    "AttemptOutcome",
    "Budget",
    "BudgetExhausted",
    "ClairvoyantSchedule",
    "Distribution",
    "Estimate",
    "Event",
    "EventHeft",
    "EventKind",
    "Exponential",
    "Failure",
    "FailureIntensity",
    "FailureProneTrace",
    "InjectedFailure",
    "LogNormal",
    "OnlineEft",
    "OnlineResult",
    "OverBudgetPass",
    "OverBudgetPasses",
    "PassCost",
    "PassOutcome",
    "PassRule",
    "PlacedTask",
    "Plan",
    "Planner",
    "PlanningClock",
    "PlanningContext",
    "RateAdjustment",
    "RecordWriter",
    "RecordingPlanner",
    "ReferenceRecovery",
    "Repair",
    "Residual",
    "ResponseBounds",
    "StationaryDistribution",
    "SystemState",
    "TaskStatus",
    "Trace",
    "WarmRestart",
    "Weibull",
    "Workflow",
    "answered_starts",
    "as_workflow",
    "availability_events",
    "check_run",
    "clairvoyant_heft",
    "cohort_response",
    "down_intervals",
    "failure_intensity",
    "failure_prone_trace",
    "failure_rates",
    "inject_failures",
    "is_initial_outage",
    "online_problem",
    "over_budget_passes",
    "pass_cost_share",
    "pass_costs",
    "poisson_arrivals",
    "poisson_arrivals_at_load",
    "rate_for_load",
    "read_records",
    "recovery",
    "reference_recovery",
    "response_bounds",
    "restricted_mean_recovery",
    "restricted_mean_recovery_difference",
    "run_online",
    "stationary_availability_events",
    "submitted_arrivals",
    "submitted_arrivals_at_load",
    "times_at_rate",
    "workflow_work",
    "workflows_from_problem",
    "write_records",
]
