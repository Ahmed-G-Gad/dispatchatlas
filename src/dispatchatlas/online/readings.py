"""Readings of finished online runs: budgets, answers, recovery against a reference, and costs.

:mod:`~dispatchatlas.online.metrics` computes the recovery that every run record carries, which
compares a run with its own forecast before each event. The functions here read finished records
for an analysis, and take every choice of that analysis as an argument.

- :func:`over_budget_passes` lists the passes that exceeded their budget.
- :func:`answered_starts` counts the task starts that an answer of the dispatcher decided, over
  the whole run and within a window after each event.
- :func:`reference_recovery` measures the recovery after each event against the response that a
  reference run on the same trace plans just after it, so that several runs share one level.
- :func:`restricted_mean_recovery` averages the recovery times up to a horizon, and
  :func:`restricted_mean_recovery_difference` compares two runs by that mean.
- :func:`pass_costs` and :func:`pass_cost_share` summarize numeric fields of pass records, those
  of the runner or those that a planner keeps of its own.

A record that was read from a file is a mapping, and
:meth:`~dispatchatlas.online.runner.OnlineResult.from_dict` turns it into the
:class:`~dispatchatlas.online.runner.OnlineResult` that these functions take.
"""

from __future__ import annotations

import math
import statistics
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from operator import itemgetter
from typing import Any

from dispatchatlas.core.errors import ModelError
from dispatchatlas.online._common import (
    non_negative,
    pass_field,
    pass_number,
    planning_window,
    positive,
)
from dispatchatlas.online._engine import TIME_TOLERANCE
from dispatchatlas.online.metrics import cohort_response
from dispatchatlas.online.runner import OnlineResult

__all__ = [
    "AnsweredStarts",
    "OverBudgetPass",
    "OverBudgetPasses",
    "PassCost",
    "ReferenceRecovery",
    "answered_starts",
    "over_budget_passes",
    "pass_cost_share",
    "pass_costs",
    "reference_recovery",
    "restricted_mean_recovery",
    "restricted_mean_recovery_difference",
]


@dataclass(frozen=True, slots=True)
class OverBudgetPass:
    """One pass that exceeded its budget.

    Attributes:
        index: The index of the pass in the run.
        began: The decision time at which it began.
        outcome: ``"overrun"``, or ``"interrupted"`` when an event came before its charged time
            had elapsed.
        charged: The simulated seconds it was charged, the budget's seconds when it has any.
        wall: The measured seconds of the planner's call.
        placements: The placements it made.
    """

    index: int
    began: float
    outcome: str
    charged: float
    wall: float
    placements: int


@dataclass(frozen=True, slots=True)
class OverBudgetPasses:
    """The passes of a run that exceeded their budget.

    Attributes:
        passes: Number of passes of the run.
        share: The share of them over budget, or ``None`` for a run without a pass.
        clock: The mode of the run's clock, or ``None`` when the record does not name it.
        median_wall_ratio: The median of ``wall / charged`` over the passes over budget, or
            ``None`` without one. It is also ``None`` under a work-based clock, whose charge is
            simulated time and does not compare with the measured seconds of the host.
        max_wall_ratio: The largest ``wall / charged``, or ``None`` in the same cases.
        over_budget: The passes over budget, in the order of the run.
    """

    passes: int
    share: float | None
    clock: str | None
    median_wall_ratio: float | None
    max_wall_ratio: float | None
    over_budget: tuple[OverBudgetPass, ...]


@dataclass(frozen=True, slots=True)
class AnsweredStarts:
    """The task starts of a run that an answer of the dispatcher decided.

    Attributes:
        starts: Number of starts, one for every attempt of a task.
        answered: How many of them an answer decided.
        share: ``answered / starts``, or ``None`` without a start.
        near_starts: Number of starts within the window after the latest event.
        near_answered: How many of those an answer decided.
        near_share: ``near_answered / near_starts``, or ``None`` without such a start.
    """

    starts: int
    answered: int
    share: float | None
    near_starts: int
    near_answered: int
    near_share: float | None


@dataclass(frozen=True, slots=True)
class ReferenceRecovery:
    """The recovery of a run after one event, against the level of a reference run.

    The last five attributes are ``None`` for an empty cohort, and for one whose response the
    reference run cannot predict just after the event.

    Attributes:
        event: The index of the event.
        time: Its time.
        kind: Its kind, such as ``"failure"``.
        subject: What it concerns, such as the node that failed.
        cohort: Number of workflows in the cohort.
        level: The cohort's mean planned response in the reference run just after the event.
        recovery_time: The time from the event to the first forecast that returns to the level
            within the tolerance, or the horizon when none does.
        recovered: Whether such a forecast exists within the horizon. If not, the recovery time is
            censored.
        overshoot: The largest excess of the cohort's mean planned response over the level, up to
            the recovery or the horizon.
        degradation: The integral of that excess over the same time.
    """

    event: int
    time: float
    kind: str
    subject: str
    cohort: int
    level: float | None = None
    recovery_time: float | None = None
    recovered: bool | None = None
    overshoot: float | None = None
    degradation: float | None = None


@dataclass(frozen=True, slots=True)
class PassCost:
    """One numeric field over the passes of a run.

    Attributes:
        median: Its median over the passes, or ``None`` without a pass.
        total: Its sum over the passes.
    """

    median: float | None
    total: float


def over_budget_passes(result: OnlineResult) -> OverBudgetPasses:
    """Return the passes of a run that exceeded their budget, with their charge and wall time.

    A pass over budget is one whose ``over_budget`` is true. Its outcome alone does not tell,
    because an event that comes before its charged time has elapsed relabels it ``"interrupted"``.
    Under a measured clock the ratio of the wall time to the charge says by how much the planner
    exceeded the budget.

    Args:
        result: The run.

    Returns:
        The passes over budget, their share of all passes, and the median and the largest ratio of
        wall time to charge.

    Raises:
        SerializationError: If a pass lacks ``over_budget``, or a pass over budget lacks a field of
            :class:`OverBudgetPass`.
    """
    rows = tuple(
        OverBudgetPass(
            index=pass_field(row, position, "index", int),
            began=pass_number(row, position, "began"),
            outcome=pass_field(row, position, "outcome", str),
            charged=pass_number(row, position, "charged"),
            wall=pass_number(row, position, "wall"),
            placements=pass_field(row, position, "placements", int),
        )
        for position, row in enumerate(result.passes)
        if pass_field(row, position, "over_budget", bool)
    )
    clock = result.config.get("clock", {}).get("mode")
    ratios = [row.wall / row.charged for row in rows if clock == "measured" and row.charged > 0.0]
    return OverBudgetPasses(
        passes=len(result.passes),
        share=_share(len(rows), len(result.passes)),
        clock=clock,
        median_wall_ratio=statistics.median(ratios) if ratios else None,
        max_wall_ratio=max(ratios, default=None),
        over_budget=rows,
    )


def answered_starts(result: OnlineResult, gain: float) -> AnsweredStarts:
    """Return how many task starts the dispatcher's answers decided, overall and near events.

    A start is one attempt of a task. An answer decided it when an answer of the run reserved the
    same mode of the same task at the same start, even if a plan adopted in between kept that
    reservation. Every other start comes from an adopted plan.

    A start is near an event when it lies at most a window after the latest event at or before it.
    The window is the gain times the mean gap between the distinct decision times up to that
    event, which are the times at which passes began, or the times of the events in a run without a
    pass. A pass without a task, such as one that the runner opens at time zero for a node that
    starts down, counts as well. The window uses the past of the event only, and is zero before
    the second decision time.

    Args:
        result: The run.
        gain: The planning window as a multiple of the mean gap between the decision times, finite
            and non-negative.

    Returns:
        The counts and the shares.

    Raises:
        ModelError: If the gain is not a finite non-negative number.
        SerializationError: If a pass lacks the time at which it began.
    """
    factor = non_negative(gain, "the gain")
    decided = {
        (task, mode, start) for task, _due, _began, _done, mode, start, _cost in result.answers
    }
    events = sorted({time for time, _kind, _subject in result.events})
    decisions = sorted(set(_numbers(result.passes, "began"))) or events
    answered = near = near_answered = 0
    for task, mode, start, _end, _outcome in result.attempts:
        by_answer = (task, mode, start) in decided
        answered += by_answer
        position = bisect_right(events, start)
        if position == 0:
            continue
        latest = events[position - 1]
        if start - latest <= planning_window(decisions, latest, factor):
            near += 1
            near_answered += by_answer
    return AnsweredStarts(
        starts=len(result.attempts),
        answered=answered,
        share=_share(answered, len(result.attempts)),
        near_starts=near,
        near_answered=near_answered,
        near_share=_share(near_answered, near),
    )


def reference_recovery(
    result: OnlineResult, reference: OnlineResult, *, horizon: float, tolerance: float
) -> list[ReferenceRecovery]:
    """Return the recovery of a run after each event, against the level of a reference run.

    :func:`~dispatchatlas.online.metrics.recovery` compares a run with its own forecast before the
    event, so a run that planned badly before it has an easy level to return to. Here the
    reference run sets both the cohort and the level, and every run on the same trace is measured
    against them.

    The cohort of an event holds the workflows that had arrived by its time and were unfinished
    then in the reference run. The level is the cohort's mean planned response, from
    :func:`~dispatchatlas.online.metrics.cohort_response`, at the reference run's first forecast
    at or after the event that is not a ``pre`` forecast.

    The forecasts of ``result`` are read in order from the event on, without its ``pre``
    forecast at the event, which shows the state before it. The recovery time runs to the first
    forecast whose mean planned response is at most ``(1 + tolerance)`` times the level. When no
    forecast up to and including the horizon qualifies, the event is censored and its recovery
    time is the horizon, also in a run whose forecasts end earlier.

    The excess is the mean planned response minus the level, or zero below the level. The
    degradation holds the excess of each forecast constant until the next one, and that of the
    last one until the horizon. A forecast that cannot predict some workflow of the cohort is
    skipped, so the excess before it holds through it. If every forecast up to the horizon is
    skipped, the event is censored and its overshoot and degradation are zero.

    A time within 1e-9 of an event is at the event, as in the runner.

    Args:
        result: The run to measure.
        reference: The run on the same trace that sets the cohort and the level of every event.
        horizon: The longest recovery time that counts, positive and finite.
        tolerance: Relative tolerance on the level, finite and non-negative.

    Returns:
        One row per event of the trace, in the order of the reference run.

    Raises:
        ModelError: If the runs are of different traces, or the horizon or the tolerance is
            outside its range.
    """
    limit = positive(horizon, "the horizon")
    slack = 1.0 + non_negative(tolerance, "the tolerance")
    if result.trace != reference.trace:
        raise ModelError(
            f"the run is of trace {result.trace!r} and the reference of {reference.trace!r}: "
            "both must be of one trace"
        )
    settled = [row for row in reference.forecasts if row[1] != "pre"]
    rows: list[ReferenceRecovery] = []
    for index, (time, kind, subject) in enumerate(reference.events):
        cohort = [
            workflow
            for workflow, (_, arrival, finish, _) in enumerate(reference.workflows)
            if arrival <= time and (finish is None or finish > time)
        ]
        after = _from(settled, time)
        level = cohort_response(reference, cohort, settled[after]) if after < len(settled) else None
        if level is None:
            rows.append(ReferenceRecovery(index, time, kind, subject, len(cohort)))
            continue
        recovery_time, recovered = limit, False
        overshoot = degradation = 0.0
        held: tuple[float, float] | None = None  # the time and the excess of the last forecast
        for row in result.forecasts[_from(result.forecasts, time) :]:
            elapsed = max(0.0, row[0] - time)
            if elapsed <= TIME_TOLERANCE and row[1] == "pre":
                continue
            if elapsed > limit:
                break
            response = cohort_response(result, cohort, row)
            if response is None:
                continue
            if held is not None:
                degradation += held[1] * (row[0] - held[0])
            excess = max(0.0, response - level)
            overshoot = max(overshoot, excess)
            held = (row[0], excess)
            if response <= slack * level:
                recovery_time, recovered = elapsed, True
                break
        if held is not None and not recovered:
            degradation += held[1] * (time + limit - held[0])
        rows.append(
            ReferenceRecovery(
                event=index,
                time=time,
                kind=kind,
                subject=subject,
                cohort=len(cohort),
                level=level,
                recovery_time=recovery_time,
                recovered=recovered,
                overshoot=overshoot,
                degradation=degradation,
            )
        )
    return rows


def restricted_mean_recovery(rows: Iterable[ReferenceRecovery], horizon: float) -> float:
    """Return the mean of the recovery times, each restricted to a horizon.

    An event that recovers later than the horizon, or never, counts with the horizon, so the mean
    stays finite and needs no model of the censored times. Rows without a recovery time are left
    out. The horizon may be shorter than the one that the rows were computed with, and not longer,
    because a censored row does not tell when the event recovers.

    Args:
        rows: The rows of :func:`reference_recovery`.
        horizon: The longest recovery time that counts, positive and finite.

    Returns:
        The mean over the events that have a recovery time.

    Raises:
        ModelError: If no row has a recovery time, a row was censored before the horizon, or the
            horizon is outside its range.
    """
    limit = positive(horizon, "the horizon")
    times: list[float] = []
    for row in rows:
        if row.recovery_time is None:
            continue
        if not row.recovered and row.recovery_time < limit:
            raise ModelError(
                f"event {row.event} was censored at {row.recovery_time!r}, before the horizon "
                f"{limit!r}"
            )
        times.append(min(row.recovery_time, limit))
    if not times:
        raise ModelError("no event has a recovery time")
    return math.fsum(times) / len(times)


def restricted_mean_recovery_difference(
    first: OnlineResult,
    second: OnlineResult,
    reference: OnlineResult,
    *,
    horizon: float,
    tolerance: float,
    arrival_rate: float,
) -> float:
    """Return how much longer one run takes to recover than another, in percent of a mean gap.

    Both runs are measured against the same reference by :func:`reference_recovery`, so their
    restricted means are over the same events. Their difference is divided by the mean gap
    between arrivals, ``1 / arrival_rate``, which makes traces of different rates comparable.

    Args:
        first: The run whose mean comes first.
        second: The run whose mean is subtracted.
        reference: The run on the same trace that sets the cohort and the level of every event.
        horizon: The longest recovery time that counts, positive and finite.
        tolerance: Relative tolerance on the level, finite and non-negative.
        arrival_rate: Workflows that arrive per unit of time, positive and finite.

    Returns:
        ``100 (mean of first - mean of second) arrival_rate``, positive when the second run
        recovers sooner.

    Raises:
        ModelError: If the runs are of different traces, no event has a recovery time, or an
            argument is outside its range.
    """
    rate = positive(arrival_rate, "the arrival rate")
    means = [
        restricted_mean_recovery(
            reference_recovery(run, reference, horizon=horizon, tolerance=tolerance), horizon
        )
        for run in (first, second)
    ]
    return 100.0 * (means[0] - means[1]) * rate


def pass_costs(
    passes: Sequence[Mapping[str, Any] | object], fields: Iterable[str]
) -> dict[str, PassCost]:
    """Return the median per pass and the total of numeric fields of pass records.

    Args:
        passes: One record per pass, a mapping such as a row of
            :attr:`~dispatchatlas.online.runner.OnlineResult.passes`, or an object with the fields
            as attributes, such as a record that a planner keeps.
        fields: The names of the fields, for example ``"placements"``.

    Returns:
        The costs by field name, in the order of ``fields``.

    Raises:
        SerializationError: If a record lacks a field, or the field holds no number.
    """
    costs: dict[str, PassCost] = {}
    for name in fields:
        values = _numbers(passes, name)
        median = statistics.median(values) if values else None
        costs[name] = PassCost(median=median, total=math.fsum(values))
    return costs


def pass_cost_share(
    passes: Sequence[Mapping[str, Any] | object], part: str, rest: Iterable[str]
) -> float | None:
    """Return the share of one field in the total of several fields of pass records.

    The share is the sum of ``part`` over the passes, divided by the sum of ``part`` and of every
    field of ``rest``. With the placements of each kind of evaluation as the fields, it is the
    share of the placements that one kind spent.

    Args:
        passes: One record per pass, as in :func:`pass_costs`.
        part: The name of the field whose share is returned.
        rest: The names of the other fields of the total.

    Returns:
        The share, or ``None`` when the total is zero.

    Raises:
        SerializationError: If a record lacks a field, or the field holds no number.
    """
    amount = math.fsum(_numbers(passes, part))
    total = math.fsum([amount, *(math.fsum(_numbers(passes, name)) for name in rest)])
    return _share(amount, total)


def _share(part: float, whole: float) -> float | None:
    """Return ``part / whole``, or ``None`` when the whole is zero."""
    return part / whole if whole else None


def _from(forecasts: list[list[Any]], time: float) -> int:
    """Return the position of the first forecast at or after a time, within the tolerance.

    The runner applies the events within its tolerance after a step together at that step's time,
    so the forecast of an event can be stamped slightly before the event.
    """
    return bisect_left(forecasts, time - TIME_TOLERANCE, key=itemgetter(0))


def _numbers(passes: Sequence[Mapping[str, Any] | object], name: str) -> list[float]:
    """Return one numeric field of every pass record."""
    return [pass_number(row, position, name) for position, row in enumerate(passes)]
