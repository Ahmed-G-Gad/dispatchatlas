"""What one run shows about a trace: its decision points, failures, starts and load.

The functions compute these measures from the records of one run on the trace:

- :func:`decision_points` lists the decision points with the size of each pass and its **planning
  window**, a multiple of the mean gap between the decision points so far.
- :func:`search_per_pass` gives the number of greedy plans and of evaluations that fit in the
  planning windows at given placement rates.
- :func:`start_shares` gives the share of the task starts that lie within one planning window
  after a decision point. :func:`~dispatchatlas.online.readings.answered_starts` counts the starts
  that the dispatcher's answers decided.
- :func:`failures_and_down_time` counts the failures and the down time of each tier.
- :func:`failure_hits` counts the failures that hit a running or planned task.
- :func:`utilisation` compares the load offered with the load served.

Under a planner that only seeds, such as :class:`~dispatchatlas.online.planners.OnlineEft`, the
placements of a pass are the cost of one greedy plan. A failure at time zero states that its node
starts down. It adds down time and is not counted as a failure of the run.

``node_tiers`` maps the id of each node to its tier, the
:attr:`~dispatchatlas.core.model.Resource.endpoint` of its resource. Every result is a JSON-ready
mapping, like the records of a run.
"""

from __future__ import annotations

import statistics
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from typing import Any

from dispatchatlas.core.errors import ModelError
from dispatchatlas.core.model import Problem
from dispatchatlas.online._common import (
    non_negative,
    pass_field,
    pass_number,
    planning_window,
    positive,
)
from dispatchatlas.online._engine import TIME_TOLERANCE
from dispatchatlas.online.events import Failure, Trace, down_intervals, is_initial_outage
from dispatchatlas.online.planning import PassOutcome, Plan
from dispatchatlas.online.runner import OnlineResult, PlatformLike, online_problem
from dispatchatlas.online.state import AttemptOutcome

__all__ = [
    "decision_points",
    "failure_hits",
    "failures_and_down_time",
    "search_per_pass",
    "start_shares",
    "utilisation",
]


def decision_points(result: OnlineResult, gain: float) -> list[dict[str, Any]]:
    """Return one row per decision point of a run, from its passes.

    A pass without a task at time zero is left out. The runner opens it for nodes that start down,
    and nothing can be decided there. :func:`~dispatchatlas.online.readings.answered_starts` counts
    the time of such a pass among its decision times.

    Args:
        result: The run.
        gain: The planning window as a multiple of the mean gap between the decision points, finite
            and non-negative.

    Returns:
        Per decision point, its ``time``, the ``tasks`` its pass plans, the ``placements`` the pass
        makes, and its planning ``window``: the gain times the mean gap between the decision points
        up to this one, 0 at the first.

    Raises:
        ModelError: If the gain is not a finite non-negative number.
        SerializationError: If a pass lacks one of the fields.
    """
    factor = non_negative(gain, "the gain")
    times: list[float] = []
    rows: list[dict[str, Any]] = []
    for position, row in enumerate(result.passes):
        began = pass_number(row, position, "began")
        tasks = pass_field(row, position, "tasks", int)
        if began == 0.0 and tasks == 0:
            continue
        if not times or began > times[-1] + TIME_TOLERANCE:
            times.append(began)
        rows.append(
            {
                "time": began,
                "tasks": tasks,
                "placements": pass_field(row, position, "placements", int),
                "window": planning_window(times, began, factor),
            }
        )
    return rows


def search_per_pass(
    points: Sequence[Mapping[str, float]], rates: Sequence[float]
) -> dict[str, Any]:
    """Return how many greedy plans and evaluations fit in the planning windows of a run.

    Only the decision points with a positive window, a task and a placement enter the medians.

    Args:
        points: The rows of :func:`decision_points`, under a planner that only seeds.
        rates: Placement rates to read the windows at, in placements per second, positive and
            finite.

    Returns:
        ``decision_points`` and ``with_window``, the numbers of all rows and of those that enter
        the medians. When some row does, ``tasks_median``, ``placements_median`` and
        ``window_median``. Under ``per_rate``, keyed by the rate to six significant digits,
        ``greedy_plans_median``, the greedy plans that fit in a window, and
        ``assigned_evaluations_median``, the evaluations with a named node for every task that fit
        in a window. Both are 0 when no row enters the medians.

    Raises:
        ModelError: If a rate is not positive and finite.
    """
    speeds = [positive(rate, "a placement rate") for rate in rates]
    usable = [p for p in points if p["window"] > 0 and p["placements"] > 0 and p["tasks"] > 0]
    out: dict[str, Any] = {"decision_points": len(points), "with_window": len(usable)}
    if usable:
        for name in ("tasks", "placements", "window"):
            out[f"{name}_median"] = statistics.median(p[name] for p in usable)
    per_rate: dict[str, dict[str, float]] = {}
    for rate in speeds:
        plans = [p["window"] * rate / p["placements"] for p in usable]
        assigned = [p["window"] * rate / p["tasks"] for p in usable]
        per_rate[f"{rate:g}"] = {
            "greedy_plans_median": statistics.median(plans) if plans else 0.0,
            "assigned_evaluations_median": statistics.median(assigned) if assigned else 0.0,
        }
    out["per_rate"] = per_rate
    return out


def start_shares(result: OnlineResult, points: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Return the share of a run's starts within one planning window after a decision point.

    A pass that takes the whole window is adopted after these starts, so its plan does not decide
    them. The share depends on the times alone, whichever pass or answer decided each start.

    Args:
        result: The run.
        points: Its rows of :func:`decision_points`.

    Returns:
        ``starts``, the number of attempts, ``within_window_share``, the share that starts less
        than one planning window after the last decision point, and ``left_for_a_plan``, the rest.
    """
    starts = [float(row[2]) for row in result.attempts]
    times = [p["time"] for p in points]
    within = 0
    for start in starts:
        latest = bisect_right(times, start + TIME_TOLERANCE) - 1
        if latest >= 0 and start - times[latest] < points[latest]["window"]:
            within += 1
    total = len(starts) or 1
    return {
        "starts": len(starts),
        "within_window_share": within / total,
        "left_for_a_plan": 1.0 - within / total,
    }


def failures_and_down_time(
    trace: Trace, node_tiers: Mapping[str, str], horizon: float, end: float
) -> dict[str, dict[str, float]]:
    """Return the failures and the down time of each tier until ``end``.

    Args:
        trace: The trace.
        node_tiers: Tier of each node.
        horizon: Time that ``failures_in_horizon`` stops before, for example the expected time of
            the last arrival.
        end: Time the count stops at, for example the end of a run.

    Returns:
        Per tier, ``failures_in_horizon``, ``failures`` and ``down_seconds``, summed over its nodes.
        A node that starts down adds down time from time zero and no failure.

    Raises:
        ModelError: If ``node_tiers`` lacks a node that fails in the trace.
    """
    _check_nodes(trace, node_tiers)
    names = ("failures_in_horizon", "failures", "down_seconds")
    out = {tier: dict.fromkeys(names, 0.0) for tier in sorted(set(node_tiers.values()))}
    for node, intervals in down_intervals(trace).items():
        row = out[node_tiers[node]]
        for failure, repair in intervals:
            if failure > end:
                break
            if failure > 0.0:
                row["failures"] += 1
                row["failures_in_horizon"] += failure < horizon
            row["down_seconds"] += min(repair, end) - failure
    return out


def failure_hits(
    result: OnlineResult,
    plans: Sequence[Plan | None],
    trace: Trace,
    problem: Problem,
    node_tiers: Mapping[str, str],
    injected: Sequence[Mapping[str, Any]] = (),
) -> dict[str, dict[str, int]]:
    """Return the failures of each tier and those that hit a running or planned task.

    A failure of a node hits a running task when an attempt runs on the node at that time. It hits a
    planned task when the plan current just before that time places on the node a task that has not
    started by then, so a task that the failure interrupts counts as running alone. A task that
    another node starts at the time of the failure has not started before it. The current plan is
    that of the last pass that began before the failure, if the runner adopted it before the
    failure. A task whose mode the plan leaves to the runner, a negative entry, is not counted as
    planned.

    The count reads each plan as its planner returned it. In a run with a
    :class:`~dispatchatlas.online.runner.PassRule` and a clock that charges for planning, a quiet
    event can take a node away while a pass runs, and the runner then places the tasks of that node
    elsewhere when it adopts the plan. Such a task still counts on the node that the plan names.

    Args:
        result: The run.
        plans: The plan of every pass, in pass order, as
            :class:`~dispatchatlas.online.planners.RecordingPlanner` keeps them.
        trace: The run's trace.
        problem: The run's problem, from :func:`~dispatchatlas.online.runner.online_problem`.
        node_tiers: Tier of each node.
        injected: Failures to count apart as well, each a mapping with its ``node`` and ``time``.
            One without a node is skipped.

    Returns:
        Per tier, ``failures``, ``hit``, ``hit_running``, ``hit_planned``, ``injected`` and
        ``injected_hit``. The last two count the failures of ``injected``, which the first four
        include.

    Raises:
        ModelError: If ``plans`` does not hold one entry per pass, or ``node_tiers`` lacks a node
            that fails in the trace.
        SerializationError: If a pass lacks its times or its outcome.
    """
    _check_nodes(trace, node_tiers)
    if len(plans) != len(result.passes):
        raise ModelError(f"{len(plans)} plans for {len(result.passes)} passes")
    nodes = [[frozenset(mode.demands) for mode in task.modes] for task in problem.tasks]
    index = problem.task_index
    attempts = [
        (index[row[0]], int(row[1]), float(row[2]), float(row[3]), row[4] == AttemptOutcome.LOST)
        for row in result.attempts
    ]
    marked = {(row["node"], row["time"]) for row in injected if row.get("node") is not None}
    names = ("failures", "hit", "hit_running", "hit_planned", "injected", "injected_hit")
    out = {tier: dict.fromkeys(names, 0) for tier in sorted(set(node_tiers.values()))}
    for event in trace.events:
        if not isinstance(event, Failure) or is_initial_outage(event):
            continue
        at, node = event.time, event.node
        running = any(
            node in nodes[task][mode]
            and start <= at
            and (end > at or (lost and abs(end - at) <= TIME_TOLERANCE))
            for task, mode, start, end, lost in attempts
        )
        planned = False
        plan = _current_plan(result, plans, at)
        if plan is not None:
            started = {
                task
                for task, mode, start, end, lost in attempts
                if (start < at - TIME_TOLERANCE or (start <= at and node in nodes[task][mode]))
                and (not lost or end >= at - TIME_TOLERANCE)
            }
            planned = any(
                mode >= 0 and task not in started and node in nodes[task][mode]
                for task, mode in plan.mode_of().items()
            )
        row = out[node_tiers[node]]
        row["failures"] += 1
        row["hit"] += running or planned
        row["hit_running"] += running
        row["hit_planned"] += planned
        if any(name == node and abs(time - at) < 1e-6 for name, time in marked):
            row["injected"] += 1
            row["injected_hit"] += running or planned
    return out


def _current_plan(result: OnlineResult, plans: Sequence[Plan | None], at: float) -> Plan | None:
    """Return the plan in force just before ``at``: a pass that begins withdraws the one before."""
    for position in reversed(range(len(plans))):
        row = result.passes[position]
        if pass_number(row, position, "began") < at - TIME_TOLERANCE:
            in_time = pass_number(row, position, "ended") < at - TIME_TOLERANCE
            adopted = pass_field(row, position, "outcome", str) == PassOutcome.ADOPTED
            return plans[position] if in_time and adopted else None
    return None


def _check_nodes(trace: Trace, node_tiers: Mapping[str, str]) -> None:
    """Raise unless every node that fails in the trace has a tier."""
    missing = sorted(trace.nodes - set(node_tiers))
    if missing:
        raise ModelError(f"no tier is given for the nodes {missing}")


def utilisation(
    platform: PlatformLike,
    trace: Trace,
    result: OnlineResult,
    speeds: Mapping[str, float],
    load: float,
) -> dict[str, float | None]:
    """Return the nominal and the realised utilisation of the platform's throughput.

    The throughput is the summed speed of all the cores. The work of a finished attempt is its
    duration times the speed of the cores it held. Work of lost attempts is left out.

    Args:
        platform: The nodes and network.
        trace: The run's trace.
        result: The run.
        speeds: Speed of one core per tier. A tier without an entry has speed 1.
        load: The offered load that set the arrival rate, as
            :func:`~dispatchatlas.online.generators.rate_for_load` defines it.

    Returns:
        ``nominal``, the utilisation that ``load`` offers when the cheapest mode of every task is a
        core of the fastest tier, ``offered``, the realised work over what the platform completes
        between the first and the last arrival, and ``served``, the same work over what it
        completes until the end of the run. The last two are ``None`` over an empty span.
    """
    problem = online_problem(platform, trace)
    index = problem.task_index
    speed_of = {r.id: speeds.get(r.endpoint, 1.0) for r in problem.resources}
    cores = sum(r.capacity for r in problem.resources)
    throughput = sum(r.capacity * speed_of[r.id] for r in problem.resources)
    work = 0.0
    for task_id, mode, start, end, outcome in result.attempts:
        if outcome == AttemptOutcome.FINISHED:
            demands = problem.tasks[index[task_id]].modes[mode].demands
            work += (end - start) * sum(units * speed_of[node] for node, units in demands.items())
    arrivals = [arrival.time for arrival in trace.arrivals]
    span = max(arrivals) - min(arrivals)
    end = float(result.summary["end"])
    return {
        "nominal": load * max(speed_of.values()) * cores / throughput,
        "offered": work / (throughput * span) if span > 0 else None,
        "served": work / (throughput * end) if end > 0 else None,
    }
