"""The bounds on the mean response time: hand values, brute force, and simulated runs."""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from functools import cache

import pytest

from dispatchatlas.core import Dependency, Link, Mode, Network, Resource, Task
from dispatchatlas.core.errors import ModelError
from dispatchatlas.online import (
    Arrival,
    EventHeft,
    Failure,
    OnlineEft,
    PlanningClock,
    Repair,
    Trace,
    Workflow,
    online_problem,
    run_online,
)
from dispatchatlas.online.clairvoyant import clairvoyant_heft
from dispatchatlas.online.lower_bounds import response_bounds
from dispatchatlas.solvers.lower_bounds import platform_throughput
from dispatchatlas.solvers.scheduling import Decoder
from tests.online.cases import continuum_case

SPEEDS = {"slow": 1.0, "fast": 2.0}
THROUGHPUT = 1.5


ONE_SECOND_APART = Network((Link("slow", "fast", latency=1.0),))


@dataclass(frozen=True)
class SlowAndFast:
    """One core of speed 1 and one of speed 2, one second apart."""

    resources: tuple[Resource, ...] = (Resource("slow"), Resource("fast"))
    network: Network | None = ONE_SECOND_APART


@dataclass(frozen=True)
class OneCore:
    """A single core."""

    resources: tuple[Resource, ...] = (Resource("core"),)
    network: Network | None = None


def _workflow(name: str, durations: list[float], arcs: list[tuple[int, int]]) -> Workflow:
    """Tasks on either node of :class:`SlowAndFast`. A duration is that of the fast core."""
    return Workflow(
        name,
        tuple(
            Task(
                f"{name}/{i}",
                tuple(Mode(d * 2.0 / speed, {node: 1.0}) for node, speed in SPEEDS.items()),
            )
            for i, d in enumerate(durations)
        ),
        tuple(Dependency(f"{name}/{a}", f"{name}/{b}", data=1.0) for a, b in arcs),
    )


def test_both_bounds_by_hand():
    # Workflow x arrives at 0 with a chain 2, 4 and a task 3 beside it: chain 6, work 9, 6 seconds
    # of the processor at throughput 1.5. Workflow y arrives at 1 with one task of 3: chain 3, 2
    # seconds. At 1, x has 5 seconds left, so y runs first, [1, 3), and x ends at 8.
    trace = Trace.of(
        [
            Arrival(0.0, _workflow("x", [2, 4, 3], [(0, 1)])),
            Arrival(1.0, _workflow("y", [3], [])),
        ]
    )
    bounds = response_bounds(SlowAndFast(), trace, THROUGHPUT)
    assert bounds.critical_path == pytest.approx((6 + 3) / 2)
    assert bounds.fluid == pytest.approx((8 + 2) / 2)
    assert bounds.best == bounds.fluid
    assert response_bounds(SlowAndFast(), trace) == bounds  # the throughput read from the modes
    # On y alone the work of x is left out: 2 seconds of work, below the chain of 3.
    alone = response_bounds(SlowAndFast(), trace, THROUGHPUT, workflows=["y"])
    assert (alone.critical_path, alone.fluid, alone.best) == pytest.approx((3.0, 2.0, 3.0))


def test_the_critical_path_counts_lags_and_release_offsets():
    tasks = (Task.on("a", "core", 2.0, release=5.0), Task.on("b", "core", 1.0))
    workflow = Workflow("w", tasks, (Dependency("a", "b", lag=3.0),))
    bounds = response_bounds(OneCore(), Trace.of([Arrival(4.0, workflow)]))
    assert bounds.critical_path == pytest.approx(5 + 2 + 3 + 1)
    assert bounds.fluid == pytest.approx(3.0)


def _least_total_finish(jobs: tuple[tuple[int, int], ...]) -> int:
    """Try every assignment of unit slots of one processor to ``(arrival, length)`` jobs."""

    @cache
    def best(now: int, left: tuple[int, ...]) -> int:
        if not any(left):
            return 0
        ready = [n for n, (arrival, _) in enumerate(jobs) if left[n] and arrival <= now]
        if not ready:
            return best(now + 1, left)
        costs = []
        for n in ready:
            after = (*left[:n], left[n] - 1, *left[n + 1 :])
            costs.append(best(now + 1, after) + (now + 1 if after[n] == 0 else 0))
        return min(costs)

    return best(0, tuple(length for _, length in jobs))


def test_the_fluid_bound_is_the_least_response_of_one_preemptive_processor():
    rng = random.Random(11)
    for _ in range(60):
        jobs = tuple((rng.randint(0, 8), rng.randint(1, 5)) for _ in range(rng.randint(1, 4)))
        trace = Trace.of(
            Arrival(float(at), Workflow(f"w{n}", (Task.on(f"t{n}", "core", float(length)),)))
            for n, (at, length) in enumerate(jobs)
        )
        expected = (_least_total_finish(jobs) - sum(at for at, _ in jobs)) / len(jobs)
        assert response_bounds(OneCore(), trace).fluid == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(8))
def test_no_schedule_of_a_tiny_trace_beats_the_bound(seed: int):
    # Every order and every choice of nodes, decoded by the serial scheme, holds a schedule that
    # minimises the mean response of any set of workflows.
    rng = random.Random(seed)
    trace = Trace.of(
        Arrival(
            float(rng.randint(0, 6)),
            _workflow(
                f"w{n}",
                [float(rng.randint(1, 6)) for _ in range(2)],
                [(0, 1)] if rng.random() < 0.5 else [],
            ),
        )
        for n in range(2)
    )
    problem = online_problem(SlowAndFast(), trace)
    arrivals = {arrival.workflow.id: arrival.time for arrival in trace.arrivals}
    decoder = Decoder(problem)
    subsets = [("w0",), ("w1",), ("w0", "w1")]
    least = dict.fromkeys(subsets, math.inf)
    for order in itertools.permutations(range(problem.size)):
        for modes in itertools.product(range(2), repeat=problem.size):
            ends = decoder.decode(order, modes).ends
            response = {
                name: max(ends[t] for t in members) - arrivals[name]
                for name, members in problem.groups.items()
            }
            for subset in subsets:
                value = sum(response[name] for name in subset) / len(subset)
                least[subset] = min(least[subset], value)
    for subset, value in least.items():
        bounds = response_bounds(SlowAndFast(), trace, THROUGHPUT, workflows=subset)
        assert bounds.best <= value + 1e-9


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("load", [0.4, 1.5])
def test_no_simulated_run_beats_the_bound(seed: int, load: float):
    platform, trace = continuum_case(seed, applications=8, load=load)
    names = [arrival.workflow.id for arrival in trace.arrivals]
    schedule = clairvoyant_heft(platform, trace)
    runs = [
        run_online(platform, trace, planner, clock=PlanningClock(rate=math.inf))
        for planner in (None, OnlineEft(), EventHeft())
    ]
    for chosen in (names, names[2:6], names[:1]):
        best = response_bounds(platform, trace, workflows=chosen).best
        assert best > 0.0
        assert schedule.mean_response(chosen) >= best - 1e-6
        for run in runs:
            response = {row[0]: row[3] for row in run.workflows}
            assert sum(response[name] for name in chosen) / len(chosen) >= best - 1e-6


def test_a_run_on_one_core_attains_the_bound():
    # One task per workflow on one core. The second arrives after the first has ended.
    trace = Trace.of(
        Arrival(at, Workflow(f"w{at}", (Task.on(f"t{at}", "core", 2.0),))) for at in (0.0, 3.0)
    )
    run = run_online(OneCore(), trace, None, clock=PlanningClock(rate=math.inf))
    bounds = response_bounds(OneCore(), trace)
    assert run.summary["mean_response"] == bounds.fluid == bounds.critical_path == 2.0


def test_failures_do_not_enter_the_bounds():
    arrivals = Trace.of([Arrival(0.0, _workflow("x", [2, 4], [(0, 1)]))])
    failures = Trace.of([Failure(1.0, "fast"), Repair(9.0, "fast")])
    assert response_bounds(SlowAndFast(), arrivals.merged(failures)) == response_bounds(
        SlowAndFast(), arrivals
    )


def test_the_bounds_refuse_bad_input():
    trace = Trace.of([Arrival(0.0, _workflow("x", [2], []))])
    with pytest.raises(ModelError, match="throughput"):
        response_bounds(SlowAndFast(), trace, 0.0)
    with pytest.raises(ModelError, match="no arrival of the workflows"):
        response_bounds(SlowAndFast(), trace, workflows=["x", "z"])
    with pytest.raises(ModelError, match="at least one workflow"):
        response_bounds(SlowAndFast(), trace, workflows=[])


def test_the_throughput_of_the_two_nodes():
    trace = Trace.of([Arrival(0.0, _workflow("x", [2], []))])
    assert platform_throughput(online_problem(SlowAndFast(), trace)) == THROUGHPUT
