"""Lower bounds on the makespan of a problem, read from its tasks and its platform's throughput.

No solver's result enters these bounds. They need no search, so they apply to problems far beyond
the reach of the exact solvers, and they tell how much any solver could still gain over a schedule:
:func:`attainable_improvement` gives that gain in percent of the schedule's makespan. The published
best-known bounds of benchmark instances are in :mod:`dispatchatlas.benchmarks.bound_lists`.

The **work** of a task is its shortest duration, and transfers are left out. The **throughput** of
a platform is the most work it completes per second. Where every core runs each task at a speed of
its own and every task may run on a core of the fastest speed, the throughput is the summed speed
of all the cores over the fastest speed. :func:`platform_throughput` reads it from the modes of a
problem, and it stays valid where some tasks may not run on the fastest cores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dispatchatlas.core.errors import ModelError
from dispatchatlas.core.model import Problem
from dispatchatlas.solvers.priorities import longest_tails, min_durations

__all__ = [
    "MakespanBounds",
    "attainable_improvement",
    "makespan_bounds",
    "platform_throughput",
]


@dataclass(frozen=True)
class MakespanBounds:
    """Three lower bounds on the makespan of a problem.

    Attributes:
        critical_path: Length of the longest chain of tasks.
        work: Total work over the throughput.
        head_tail: Largest sum of a head, a tail, and the work that must run between them over the
            throughput, as :func:`makespan_bounds` defines it.
    """

    critical_path: float
    work: float
    head_tail: float

    @property
    def best(self) -> float:
        """The largest of the three bounds."""
        return max(self.critical_path, self.work, self.head_tail)


def platform_throughput(problem: Problem) -> float:
    """Return the most work that the resources of ``problem`` complete per second.

    A mode completes the work of its task, the task's shortest duration, over its own duration. One
    unit of a resource thus works at most at the largest such rate per unit held among the modes
    that demand it. The throughput is the sum of these rates over all the units of all the
    resources.

    Raises:
        ModelError: If a task with work has a mode that holds no resource, or no task has work.
    """
    rates: dict[str, float] = {}
    for task in problem.tasks:
        work = task.min_duration
        if work <= 0.0:
            continue
        for mode in task.modes:
            if not mode.demands:
                raise ModelError(f"task {task.id!r} has a mode that holds no resource")
            for resource, units in mode.demands.items():
                rate = work / (mode.duration * units)
                if rate > rates.get(resource, 0.0):
                    rates[resource] = rate
    if not rates:
        raise ModelError("no task of the problem has work")
    return math.fsum(r.capacity * rates.get(r.id, 0.0) for r in problem.resources)


def makespan_bounds(problem: Problem, throughput: float | None = None) -> MakespanBounds:
    """Return three lower bounds on the makespan of ``problem``.

    - ``critical_path`` is the longest chain of tasks.
    - ``work`` is the total work over the throughput.
    - ``head_tail`` combines the two. The head of a task is the longest chain before it, and its
      tail is the longest chain after it. The tasks with a head of at least ``h`` and a tail of at
      least ``q`` all start at ``h`` or later and finish at least ``q`` before the end, so the
      makespan is at least ``h + q`` plus their work over the throughput. The bound is the largest
      value over every ``h`` and ``q``. It is never below ``work``, its value at ``h = q = 0``.

    Release times are left out, which keeps the bounds valid and can only lower them.

    Args:
        problem: The problem. Its dependencies must have no lags.
        throughput: Work that the platform completes per second. A value below the real throughput
            gives no valid bound. Defaults to :func:`platform_throughput`.

    Raises:
        ModelError: If the throughput is not finite and positive or cannot be read from the
            problem, or a dependency has a lag.
    """
    if throughput is None:
        throughput = platform_throughput(problem)
    if not (math.isfinite(throughput) and throughput > 0.0):
        raise ModelError(f"throughput must be finite and positive, got {throughput!r}")
    if any(dependency.lag for dependency in problem.dependencies):
        raise ModelError("the makespan bounds need dependencies without lags")
    duration = np.array(min_durations(problem))
    with_task = np.array(longest_tails(problem))
    head = [0.0] * problem.size
    for task in problem.topological_order:
        done = head[task] + float(duration[task])
        for following in problem.successors[task]:
            head[following] = max(head[following], done)
    heads = np.array(head)
    tails = with_task - duration
    by_tail = np.argsort(-tails, kind="stable")
    heads, tails, work = heads[by_tail], tails[by_tail], duration[by_tail] / throughput
    best = 0.0
    for h in np.unique(heads):
        # Tasks come by decreasing tail, so each running sum holds the tasks of one value of q.
        chosen = heads >= h
        best = max(best, float((h + tails[chosen] + np.cumsum(work[chosen])).max()))
    return MakespanBounds(float(with_task.max()), float(duration.sum() / throughput), best)


def attainable_improvement(value: float, bound: float) -> float:
    """Return how far ``value`` could still fall before it meets ``bound``, in percent of it.

    Args:
        value: A schedule's makespan, or any positive measure to be minimised.
        bound: A lower bound on that measure.

    Returns:
        The percentage. It is negative when ``bound`` is above ``value``, and such a bound does
        not hold for the schedule that has this value.

    Raises:
        ModelError: If ``value`` is not finite and positive, or ``bound`` is not finite.
    """
    if not (math.isfinite(value) and value > 0.0):
        raise ModelError(f"the value must be finite and positive, got {value!r}")
    if not math.isfinite(bound):
        raise ModelError(f"the bound must be finite, got {bound!r}")
    return 100.0 * (1.0 - bound / value)
