"""What one run shows about a trace: its decision points, events, starts, load and placement.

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
- :func:`event_mix` counts the events by kind and tier, and those that open a pass.
- :func:`utilisation` compares the load offered with the load served.
- :func:`work_shares` gives the share of the finished work that each tier has done.
- :func:`realised_ccr` gives the communication-to-computation ratio on the placement of the run,
  split into the part that grows with the data volumes and the part of the latencies.

:mod:`dispatchatlas.online.arrival_gaps` measures the gaps between the arrivals, for which no run is
needed.

Under a planner that only seeds, such as :class:`~dispatchatlas.online.planners.OnlineEft`, the
placements of a pass are the cost of one greedy plan. A failure at time zero states that its node
starts down. It adds down time and is not counted as a failure of the run.

``node_tiers`` maps the id of each node to its tier, the
:attr:`~dispatchatlas.core.model.Resource.endpoint` of its resource. Every result is a JSON-ready
mapping, like the records of a run.
"""

from __future__ import annotations

import statistics
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from dispatchatlas.benchmarks.characterize import features
from dispatchatlas.core.errors import ModelError
from dispatchatlas.core.model import Problem, Scalar
from dispatchatlas.online._common import (
    non_negative,
    pass_field,
    pass_number,
    planning_window,
    positive,
)
from dispatchatlas.online._engine import TIME_TOLERANCE
from dispatchatlas.online.events import (
    Arrival,
    EventKind,
    Failure,
    Trace,
    down_intervals,
    is_initial_outage,
)
from dispatchatlas.online.planning import PassOutcome, Plan
from dispatchatlas.online.runner import OnlineResult, PlatformLike, online_problem
from dispatchatlas.online.state import AttemptOutcome

__all__ = [
    "decision_points",
    "event_mix",
    "failure_hits",
    "failures_and_down_time",
    "realised_ccr",
    "search_per_pass",
    "start_shares",
    "utilisation",
    "work_shares",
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
        ``assigned_evaluations_median``, the evaluations with an explicitly assigned node for
        every task that fit in a window. Both are 0 when no row enters the medians.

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
    planned task when the plan that is current just before that time places on the node a task that
    has not started by then, so a task that the failure interrupts counts as running alone. A task
    that another node starts at the time of the failure has not started before it. The current plan
    is that of the last pass that began before the failure, if the runner adopted it before the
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
    """Return the plan that is current just before ``at``.

    A pass that begins withdraws the plan of the one before.
    """
    for position in reversed(range(len(plans))):
        row = result.passes[position]
        if pass_number(row, position, "began") < at - TIME_TOLERANCE:
            in_time = pass_number(row, position, "ended") < at - TIME_TOLERANCE
            adopted = pass_field(row, position, "outcome", str) == PassOutcome.ADOPTED
            return plans[position] if in_time and adopted else None
    return None


def event_mix(
    result: OnlineResult, trace: Trace, node_tiers: Mapping[str, str], end: float
) -> dict[str, dict[str, int]]:
    """Return the events of a trace until ``end`` by kind and tier, and how many open a pass.

    An event opens a pass when a pass of the run begins at its time, whether or not the pass has a
    task to plan. Under a :class:`~dispatchatlas.online.runner.PassRule` a quiet event therefore
    counts among them when another event of the same instant opens the pass. The runner applies the
    events up to 1e-9 after a step together with that step, so a pass whose time lies this little
    before its event counts as well.

    A failure at time zero states that its node starts down, and it is left out. The repair that
    ends such an outage is counted.

    Args:
        result: The run.
        trace: The run's trace.
        node_tiers: Tier of each node.
        end: Time the count stops at, for example the end of a run. An event at this time, or up to
            1e-9 after it, counts.

    Returns:
        ``events`` and ``opening_a_pass``, two counts, under ``"arrival"`` and, for each tier such
        as ``fog``, under ``"fog failure"`` and ``"fog repair"``. A kind without an event has zeros.

    Raises:
        ModelError: If ``node_tiers`` lacks a node that fails in the trace.
        SerializationError: If a pass lacks the time at which it began.
    """
    _check_nodes(trace, node_tiers)
    began = sorted(pass_number(row, k, "began") for k, row in enumerate(result.passes))
    kinds = [EventKind.ARRIVAL.value]
    for tier in sorted(set(node_tiers.values())):
        kinds += [f"{tier} {EventKind.FAILURE.value}", f"{tier} {EventKind.REPAIR.value}"]
    mix = {kind: {"events": 0, "opening_a_pass": 0} for kind in kinds}
    for event in trace.events:
        if event.time > end + TIME_TOLERANCE:
            break
        if is_initial_outage(event):
            continue
        kind = event.kind.value
        row = mix[kind if isinstance(event, Arrival) else f"{node_tiers[event.subject]} {kind}"]
        row["events"] += 1
        after = bisect_left(began, event.time - TIME_TOLERANCE)
        row["opening_a_pass"] += after < bisect_right(began, event.time + TIME_TOLERANCE)
    return mix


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


def work_shares(
    result: OnlineResult, problem: Problem, speeds: Mapping[str, float] | None = None
) -> dict[str, float]:
    """Return the share of the finished work of a run that each tier has done.

    The work of a finished attempt is its duration times the speed of the cores it held, as in
    :func:`utilisation`. Work of lost attempts is left out, so a task that is lost and runs again
    counts for the tier on which it finishes alone.

    Args:
        result: The run.
        problem: The run's problem, from :func:`~dispatchatlas.online.runner.online_problem`.
        speeds: Speed of one core per tier. A tier without an entry has speed 1, a choice of this
            library, whatever speed its nodes record. ``None`` (the default) takes the speed of
            each node from its ``"speed"`` metadata entry, 1 when absent, as
            :class:`~dispatchatlas.benchmarks.continuum.Platform` does.

    Returns:
        The share of every tier that has a node. The shares sum to 1, and all of them are 0 when no
        work is finished.

    Raises:
        ModelError: If a speed is not a positive finite number, or ``speeds`` names a tier that no
            node has.
    """
    tier_of = {node.id: node.endpoint for node in problem.resources}
    if speeds is None:
        speed_of = {
            node.id: _speed(node.metadata.get("speed", 1.0), f"the speed of node {node.id!r}")
            for node in problem.resources
        }
    else:
        given = {t: positive(s, f"the speed of a {t} core") for t, s in speeds.items()}
        unknown = sorted(set(given) - set(tier_of.values()))
        if unknown:
            raise ModelError(f"the speeds name tiers that no node has: {unknown}")
        speed_of = {node: given.get(tier, 1.0) for node, tier in tier_of.items()}
    index = problem.task_index
    work = dict.fromkeys(sorted(set(tier_of.values())), 0.0)
    for task_id, mode, start, end, outcome in result.attempts:
        if outcome == AttemptOutcome.FINISHED:
            for node, units in problem.tasks[index[task_id]].modes[mode].demands.items():
                work[tier_of[node]] += (end - start) * units * speed_of[node]
    total = sum(work.values())
    return {tier: done / total if total > 0.0 else 0.0 for tier, done in work.items()}


def _speed(value: Scalar, what: str) -> float:
    """Return the speed that a node records, refusing anything but a positive finite number."""
    if isinstance(value, str):
        raise ModelError(f"{what} must be a number, got {value!r}")
    return positive(value, what)


def realised_ccr(result: OnlineResult, problem: Problem) -> dict[str, float]:
    """Return the communication-to-computation ratio on the placement that a run made.

    The ratio is the ``ccr`` of :func:`~dispatchatlas.benchmarks.characterize.features` on the
    problem whose tasks keep one mode each, the mode in which the run finished them: the mean
    transfer time of a dependency over the mean duration of the tasks whose duration is positive. A
    transfer within one node takes no time. ``features`` on the run's problem itself averages over
    every mode instead, so it describes the platform and not the placement.

    The transfer time of a dependency that carries data is ``latency + data / bandwidth``, which
    splits the ratio into two parts. When every data volume is multiplied by one positive factor
    and the placement stays as it is, the ratio is ``latency + factor * data``. A planner may place
    the tasks otherwise on other data volumes.

    **Tasks that run again.** A task that a failure interrupts counts once, on the node where it
    finishes. Its lost attempts add no duration, and the transfers they needed do not count. A task
    that never finishes has no placement, and it is left out with its dependencies.

    Args:
        result: The run.
        problem: The run's problem, from :func:`~dispatchatlas.online.runner.online_problem`.

    Returns:
        ``ccr``, the ratio, and its two parts ``data`` and ``latency``, which sum to it. All three
        are 0 without a network, when no data moves between two nodes, and when no finished task
        has a positive duration.

    Raises:
        ModelError: If no task of the run finishes.
    """
    mode_of = {row[0]: int(row[1]) for row in result.attempts if row[4] == AttemptOutcome.FINISHED}
    if not mode_of:
        raise ModelError("no task of the run finishes, so there is no placement to read")
    placed = replace(
        problem,
        tasks=tuple(
            replace(task, modes=(task.modes[mode_of[task.id]],))
            for task in problem.tasks
            if task.id in mode_of
        ),
        dependencies=tuple(
            d for d in problem.dependencies if d.before in mode_of and d.after in mode_of
        ),
    )
    doubled = replace(
        placed, dependencies=tuple(replace(d, data=2.0 * d.data) for d in placed.dependencies)
    )
    ratio = features(placed)["ccr"]
    data = features(doubled)["ccr"] - ratio
    return {"ccr": ratio, "data": data, "latency": ratio - data}
