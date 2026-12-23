"""A reference that knows the whole trace in advance: HEFT on every workflow at once.

An online planner learns of a workflow when it arrives and of an outage when it begins.
:func:`clairvoyant_heft` schedules the same trace with every arrival and every outage known from the
start. The distance between an online run and this schedule shows what the missing knowledge may
cost.

The schedule is a reference and not a bound. HEFT is a heuristic, so a better schedule may exist,
and an online run can have a lower mean response time than this one. Lower bounds are in
:mod:`dispatchatlas.online.lower_bounds`.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from dispatchatlas.core.errors import ModelError
from dispatchatlas.online.events import Trace, down_intervals
from dispatchatlas.online.runner import PlatformLike, online_problem
from dispatchatlas.solvers.priorities import upward_ranks
from dispatchatlas.solvers.scheduling import EPSILON, Builder, Decoder, precedence_feasible

__all__ = ["ClairvoyantSchedule", "PlacedTask", "clairvoyant_heft"]

type _Outages = tuple[list[float], list[float]]
"""The failure times and the repair times of one node's outages, in order."""


@dataclass(frozen=True, slots=True)
class PlacedTask:
    """One task of a :class:`ClairvoyantSchedule`.

    Attributes:
        task: Task id.
        mode: Mode index of the task.
        node: Id of the node it runs on, the location of its mode, or ``None`` for a mode without
            one.
        start: Start time.
        end: Finish time.
    """

    task: str
    mode: int
    node: str | None
    start: float
    end: float


@dataclass(frozen=True)
class ClairvoyantSchedule:
    """A schedule of every workflow of a trace, made with the whole trace known.

    Attributes:
        tasks: The placed tasks, in the order they were placed.
        responses: Response time of each workflow by id, its last finish minus its arrival, in
            order of arrival.
    """

    tasks: tuple[PlacedTask, ...]
    responses: Mapping[str, float] = field(hash=False)

    def mean_response(self, workflows: Collection[str] | None = None) -> float:
        """Return the mean response time of ``workflows``, by default of all of them.

        Raises:
            ModelError: If no workflow is chosen, or a chosen one is not in the schedule.
        """
        chosen = set(self.responses) if workflows is None else set(workflows)
        unknown = sorted(chosen - set(self.responses))
        if unknown or not chosen:
            raise ModelError(
                f"the schedule has no workflows {unknown}" if unknown else "no workflow is chosen"
            )
        return math.fsum(self.responses[name] for name in chosen) / len(chosen)


def clairvoyant_heft(platform: PlatformLike, trace: Trace) -> ClairvoyantSchedule:
    """Schedule every workflow of ``trace`` by HEFT, with every arrival and outage known.

    The tasks of all the workflows are ranked together by HEFT's upward rank (Topcuoglu, Hariri
    and Wu 2002) and placed by decreasing rank, ties by task index, each after its predecessors. A
    task takes the mode that finishes it earliest, the lowest mode index on ties, and may fill an
    idle gap. It starts no earlier than its workflow's arrival and than the arrival of its
    predecessors' data over the platform's links. It runs without interruption and lies wholly
    inside an interval in which its node is up, so no work is lost. A task whose mode holds no
    resource, such as a dummy source, is bound to no outage, as in the runner.

    Args:
        platform: The nodes and network.
        trace: The arrivals, failures and repairs.

    Raises:
        ModelError: If the trace names an unknown node, has no arrival, or holds a task that fits
            in no interval in which one of its nodes is up.
    """
    problem = online_problem(platform, trace)
    outages: dict[str, _Outages] = {
        node: ([failure for failure, _ in intervals], [repair for _, repair in intervals])
        for node, intervals in down_intervals(trace).items()
    }
    ranks = upward_ranks(problem)
    listed = sorted(range(problem.size), key=lambda task: (-ranks[task], task))
    builder = Decoder(problem).builder()
    placed: list[PlacedTask] = []
    for task in precedence_feasible(problem, listed):
        best: tuple[float, float, int] | None = None
        for index, mode in enumerate(problem.tasks[task].modes):
            down = [outages[node] for node in mode.demands if node in outages]
            fitted = _earliest_up(builder, task, index, down)
            if fitted is not None and (best is None or fitted[1] < best[1] - EPSILON):
                best = (*fitted, index)
        name = problem.tasks[task].id
        if best is None:
            raise ModelError(f"task {name!r} fits in no interval in which one of its nodes is up")
        start, end, chosen = best
        builder.place(task, chosen, start)
        node = problem.tasks[task].modes[chosen].location
        placed.append(PlacedTask(name, chosen, node, start, end))
    responses = {
        arrival.workflow.id: max(builder.ends[t] for t in problem.groups[arrival.workflow.id])
        - arrival.time
        for arrival in trace.arrivals
    }
    return ClairvoyantSchedule(tuple(placed), responses)


def _earliest_up(
    builder: Builder, task: int, mode: int, down: Sequence[_Outages]
) -> tuple[float, float] | None:
    """Return the earliest ``(start, finish)`` of a mode that avoids every outage of its nodes.

    The builder's earliest start is tried first. While it meets an outage, every start before that
    outage's repair meets it too, so the search goes on from the repair. The result is ``None`` when
    a node on the way is never repaired.
    """
    not_before = 0.0
    while math.isfinite(not_before):
        start, finish = builder.earliest(task, mode, not_before=not_before)
        for failures, repairs in down:
            # Only the first outage that ends after the start can meet the task first.
            n = bisect_right(repairs, start)
            if n < len(repairs) and (finish > failures[n] + EPSILON or start >= failures[n]):
                not_before = repairs[n]
                break
        else:
            return start, finish
    return None
