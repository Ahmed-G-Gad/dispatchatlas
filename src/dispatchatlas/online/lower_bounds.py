"""Lower bounds on the mean response time of workflows of an online trace.

:func:`response_bounds` bounds what any online scheduler, and any schedule made with the whole trace
known, can reach on a chosen set of workflows. No planner's result enters it. Failures are left out:
they take capacity away and repeat work, so the bounds hold with them and without them.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Collection, Iterable
from dataclasses import dataclass

from dispatchatlas.core.errors import ModelError
from dispatchatlas.online._common import positive
from dispatchatlas.online.events import Trace
from dispatchatlas.online.runner import PlatformLike, online_problem
from dispatchatlas.solvers.lower_bounds import platform_throughput
from dispatchatlas.solvers.priorities import longest_tails

__all__ = ["ResponseBounds", "response_bounds"]


@dataclass(frozen=True)
class ResponseBounds:
    """Two lower bounds on the mean response time of a set of workflows.

    Attributes:
        critical_path: Mean, over the workflows, of the longest chain of their tasks.
        fluid: Least mean response time of the workflows on one preemptive processor that works at
            the platform's throughput.
    """

    critical_path: float
    fluid: float

    @property
    def best(self) -> float:
        """The larger of the two bounds."""
        return max(self.critical_path, self.fluid)


def response_bounds(
    platform: PlatformLike,
    trace: Trace,
    throughput: float | None = None,
    workflows: Collection[str] | None = None,
) -> ResponseBounds:
    """Return two lower bounds on the mean response time of ``workflows`` in ``trace``.

    - ``critical_path`` is the mean of the workflows' longest chains, each task at its shortest
      duration without transfers. A chain includes the lags on it, and it starts no earlier than
      the release offset of its first task.
    - ``fluid`` is the least mean response time of the workflows on one preemptive processor that
      works at the platform's throughput, the work of a task being its shortest duration. Serving
      the workflow with the least remaining work at every instant attains it (Schrage 1968,
      doi:10.1287/opre.16.3.687).

    The fluid value is a valid lower bound because no schedule on the platform completes more work
    of the workflows by any time than that processor can, so the processor can follow any schedule
    and finish every workflow no later. The work of the other workflows is left out, which can only
    lower the value.

    The mean response time that a run reports covers its finished workflows. When some workflow is
    unfinished, compare that mean with the bounds over ``workflows=<ids of the finished ones>``. The
    bounds over every workflow also count the unfinished ones and can lie above that mean.

    Args:
        platform: The nodes and network.
        trace: The events. Its failures and repairs are not read.
        throughput: Work that the platform completes per second: the summed speed of all its cores
            over the speed at which a task takes its shortest duration. A value below the real
            throughput gives no valid bound. Defaults to
            :func:`~dispatchatlas.solvers.lower_bounds.platform_throughput` of the run's problem.
        workflows: Ids of the workflows to average over. Defaults to every workflow of the trace.

    Raises:
        ModelError: If the throughput is not finite and positive or cannot be read from the modes,
            no workflow is chosen, or a chosen workflow does not arrive in the trace.
    """
    arrivals = {arrival.workflow.id: arrival.time for arrival in trace.arrivals}
    chosen = set(arrivals) if workflows is None else set(workflows)
    unknown = sorted(chosen - set(arrivals))
    if unknown:
        raise ModelError(f"the trace has no arrival of the workflows {unknown}")
    if not chosen:
        raise ModelError("the bounds need at least one workflow")
    problem = online_problem(platform, trace)
    completed = (
        platform_throughput(problem) if throughput is None else positive(throughput, "throughput")
    )
    tails = longest_tails(problem)
    chains: list[float] = []
    jobs: list[tuple[float, float]] = []
    for name, members in problem.groups.items():
        if name not in chosen:
            continue
        arrival = arrivals[name]
        chains.append(max(problem.tasks[t].release - arrival + tails[t] for t in members))
        work = math.fsum(problem.tasks[t].min_duration for t in members)
        jobs.append((arrival, work / completed))
    return ResponseBounds(math.fsum(chains) / len(chains), _least_mean_response(jobs))


def _least_mean_response(jobs: Iterable[tuple[float, float]]) -> float:
    """Return the mean response of ``(arrival, length)`` jobs served shortest remaining first."""
    ordered = sorted(jobs)
    waiting: list[float] = []
    finishes: list[float] = []
    now = 0.0
    for arrival, length in ordered:
        while waiting and now < arrival:
            left = waiting[0]
            if now + left <= arrival:
                heapq.heappop(waiting)
                now += left
                finishes.append(now)
            else:
                heapq.heapreplace(waiting, left - (arrival - now))
                now = arrival
        now = max(now, arrival)
        heapq.heappush(waiting, length)
    for left in sorted(waiting):
        now += left
        finishes.append(now)
    return (math.fsum(finishes) - math.fsum(arrival for arrival, _ in ordered)) / len(ordered)
