"""Platforms and traces shared by the tests of the online loop."""

from __future__ import annotations

from dataclasses import dataclass

from dispatchatlas.benchmarks import generate
from dispatchatlas.core import Dependency, Link, Mode, Network, Problem, Resource, Task
from dispatchatlas.online import (
    AlternatingRenewal,
    Arrival,
    Exponential,
    Failure,
    Repair,
    Trace,
    Workflow,
    availability_events,
    poisson_arrivals,
    rate_for_load,
    workflows_from_problem,
)


@dataclass(frozen=True)
class TwoNodes:
    """Two machines, n1 and n2, with no network."""

    resources: tuple[Resource, ...] = (Resource("n1"), Resource("n2"))
    network: Network | None = None


def fork() -> Workflow:
    """Task a, then b and c, on n1 or n2.

    Durations on (n1, n2): a (2, 4), b (3, 3), c (1, 5). Mode 0 runs on n1,
    mode 1 on n2. HEFT's upward ranks are a 6, b 3, c 3, so b comes before c
    when both fall due together.
    """

    def task(name: str, on_n1: float, on_n2: float) -> Task:
        return Task(name, (Mode(on_n1, {"n1": 1.0}), Mode(on_n2, {"n2": 1.0})))

    return Workflow(
        "w",
        (task("a", 2, 4), task("b", 3, 3), task("c", 1, 5)),
        (Dependency("a", "b"), Dependency("a", "c")),
    )


def fork_trace() -> Trace:
    """The fork arrives at 0. n1 fails at 3 and is repaired at 10."""
    return Trace.of([Arrival(0.0, fork()), Failure(3.0, "n1"), Repair(10.0, "n1")])


def continuum_case(
    seed: int, *, applications: int = 6, failures: bool = True, load: float = 0.7
) -> tuple[Problem, Trace]:
    """A continuum workflow problem's platform and a trace of its workflows.

    Arrivals are Poisson at ``load``. With ``failures`` every edge, fog, and
    cloud node fails and recovers until ten arrival spans, with a mean up time
    of one span and a mean outage of a fifth of it.
    """
    problem = generate("continuum-workflow", seed=seed, applications=applications, tasks=5)
    workflows = [workflow for workflow, _ in workflows_from_problem(problem)]
    rate = rate_for_load(workflows, problem.resources, load)
    trace = poisson_arrivals(workflows, rate, seed=seed)
    if failures:
        span = trace.events[-1].time
        nodes = [r.id for r in problem.resources if r.tier != "device"]
        model = AlternatingRenewal(Exponential(span), Exponential(span / 5))
        trace = trace.merged(availability_events(nodes, model, seed=seed, horizon=10 * span))
    return problem, trace


def topcuoglu_graph() -> Workflow:
    """The 10-task sample graph of Topcuoglu, Hariri and Wu (2002), Fig. 3, on P1 to P3."""
    costs = (
        (14, 16, 9),
        (13, 19, 18),
        (11, 13, 19),
        (13, 8, 17),
        (12, 13, 10),
        (13, 16, 9),
        (7, 15, 11),
        (5, 11, 14),
        (18, 12, 20),
        (21, 7, 16),
    )
    edges = (
        (1, 2, 18),
        (1, 3, 12),
        (1, 4, 9),
        (1, 5, 11),
        (1, 6, 14),
        (2, 8, 19),
        (2, 9, 16),
        (3, 7, 23),
        (4, 8, 27),
        (4, 9, 23),
        (5, 9, 13),
        (6, 8, 15),
        (7, 10, 17),
        (8, 10, 11),
        (9, 10, 13),
    )
    return Workflow(
        "sample",
        tuple(
            Task(f"n{n}", tuple(Mode(c, {f"P{p}": 1.0}) for p, c in enumerate(row, start=1)))
            for n, row in enumerate(costs, start=1)
        ),
        tuple(Dependency(f"n{a}", f"n{b}", data=data) for a, b, data in edges),
    )


LINKS = Network((Link("P1", "P2", 1.0), Link("P1", "P3", 1.0), Link("P2", "P3", 1.0)))


@dataclass(frozen=True)
class ThreeProcessors:
    """P1 to P3, each pair joined by a link that moves one unit of data per second."""

    resources: tuple[Resource, ...] = (Resource("P1"), Resource("P2"), Resource("P3"))
    network: Network | None = LINKS
