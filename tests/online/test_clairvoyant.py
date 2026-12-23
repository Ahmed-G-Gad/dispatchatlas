"""The clairvoyant reference: hand cases, and an independent check of every schedule."""

from __future__ import annotations

import math
import random
from typing import Any

import pytest

from dispatchatlas.core import Dependency, Mode, Resource, Task
from dispatchatlas.core.errors import ModelError
from dispatchatlas.core.solver import StopCriteria
from dispatchatlas.online import (
    AlternatingRenewal,
    Arrival,
    Exponential,
    Failure,
    OnlineResult,
    Repair,
    Trace,
    Workflow,
    availability_events,
    check_run,
    online_problem,
    run_online,
)
from dispatchatlas.online.clairvoyant import ClairvoyantSchedule, clairvoyant_heft
from dispatchatlas.solvers.rules import Heft
from tests.online.cases import (
    ThreeProcessors,
    TwoNodes,
    continuum_case,
    fork,
    fork_trace,
    topcuoglu_graph,
)

SLACK = 1e-6


def broken_rules(platform: Any, trace: Trace, schedule: ClairvoyantSchedule) -> list[str]:
    """Return the rules a schedule breaks, from the trace and the platform alone.

    It shares no code with the scheduler. Every quantity comes from the events of the trace.
    """
    issues: list[str] = []
    held: set[str] = set()
    nodes = {resource.id: resource for resource in platform.resources}
    arrivals = [event for event in trace.events if isinstance(event, Arrival)]
    placed = {row.task: row for row in schedule.tasks}
    expected = sorted(task.id for a in arrivals for task in a.workflow.tasks)
    if sorted(row.task for row in schedule.tasks) != expected:
        issues.append("the tasks are not placed exactly once each")
        return issues
    for arrival in arrivals:
        for task in arrival.workflow.tasks:
            row = placed[task.id]
            mode = task.modes[row.mode]
            if mode.demands:
                held.add(task.id)
            elif mode.duration > 0:
                issues.append(f"{task.id} works without a core")
            if row.node != mode.location or not set(mode.demands.items()) <= {(row.node, 1.0)}:
                issues.append(f"{task.id} does not hold one core of its node")
            if row.start < arrival.time + task.release - SLACK:
                issues.append(f"{task.id} starts before its workflow arrives")
            if abs(row.end - row.start - mode.duration) > SLACK:
                issues.append(f"{task.id} does not run for its duration")
        for dependency in arrival.workflow.dependencies:
            before, after = placed[dependency.before], placed[dependency.after]
            assert before.node is not None
            assert after.node is not None
            ready = before.end + dependency.lag
            if before.node != after.node and dependency.data > 0 and platform.network is not None:
                ends = {
                    nodes[before.node].tier or before.node,
                    nodes[after.node].tier or after.node,
                }
                (link,) = [x for x in platform.network.links if {x.a, x.b} == ends]
                ready += link.latency + dependency.data / link.bandwidth
            if after.start < ready - SLACK:
                issues.append(f"{after.task} starts before the data of {before.task} arrive")
        finish = max(placed[task.id].end for task in arrival.workflow.tasks)
        if abs(schedule.responses[arrival.workflow.id] - (finish - arrival.time)) > SLACK:
            issues.append(f"the response of {arrival.workflow.id} is wrong")
    for node, resource in nodes.items():
        rows = [row for row in schedule.tasks if row.node == node and row.task in held]
        # The most tasks run together just after one of them starts.
        for row in rows:
            together = sum(o.start <= row.start + SLACK and o.end > row.start + SLACK for o in rows)
            if together > resource.capacity:
                issues.append(f"{node} runs {together} tasks at {row.start}")
        since: float | None = None
        for event in [*trace.events, Repair(math.inf, node)]:
            if isinstance(event, Failure) and event.node == node:
                since = event.time
            elif isinstance(event, Repair) and event.node == node and since is not None:
                for row in rows:
                    if row.start < event.time - SLACK and row.end > since + SLACK:
                        issues.append(f"{row.task} runs on {node} while it is down")
                    if since <= row.start < event.time - SLACK:
                        issues.append(f"{row.task} starts on {node} while it is down")
                since = None
    return issues


def as_run(platform: Any, trace: Trace, schedule: ClairvoyantSchedule) -> OnlineResult:
    """Write the schedule as the record of a run, for the library's own check."""
    rows = [[r.task, r.mode, r.start, r.end, "finished"] for r in schedule.tasks]
    return OnlineResult(config={}, seed=0, trace=trace.digest, problem="", attempts=rows)


def test_equal_schedules_have_equal_hashes():
    first, again = (clairvoyant_heft(TwoNodes(), fork_trace()) for _ in range(2))
    assert first is not again
    assert first == again
    assert hash(first) == hash(again)


def _spans(schedule: ClairvoyantSchedule) -> dict[str, tuple[str | None, float, float]]:
    return {row.task: (row.node, row.start, row.end) for row in schedule.tasks}


def test_the_fork_with_its_outage_known():
    # Ranks a 6, b 3, c 3. a ends first on n1, [0, 2). b would end at 5 on either node, but n1 is
    # down from 3 to 10, so it runs on n2, [2, 5). c fits on n1 just before the failure, [2, 3).
    # The workflow ends at 5. The online runs of the same trace lose b and end at 11.
    schedule = clairvoyant_heft(TwoNodes(), fork_trace())
    assert _spans(schedule) == {"a": ("n1", 0.0, 2.0), "b": ("n2", 2.0, 5.0), "c": ("n1", 2.0, 3.0)}
    assert schedule.responses == {"w": 5.0}
    assert schedule.mean_response() == 5.0
    assert broken_rules(TwoNodes(), fork_trace(), schedule) == []


def test_a_task_waits_for_the_repair_when_no_gap_holds_it():
    # The task needs 3 s on n1. The gaps [0, 2) and [4, 6) are too short, and [8, 11) holds it.
    task = Task("a", (Mode(3.0, {"n1": 1.0}),))
    down = [(2.0, 4.0), (6.0, 8.0), (11.0, 12.0)]
    trace = Trace.of(
        [Arrival(0.0, Workflow("w", (task,)))]
        + [event for f, r in down for event in (Failure(f, "n1"), Repair(r, "n1"))]
    )
    schedule = clairvoyant_heft(TwoNodes(), trace)
    assert _spans(schedule) == {"a": ("n1", 8.0, 11.0)}


def test_a_task_without_duration_does_not_run_on_a_node_that_is_down():
    task = Task("a", (Mode(0.0, {"n1": 1.0}),))
    trace = Trace.of([Failure(0.0, "n1"), Repair(5.0, "n1"), Arrival(1.0, Workflow("w", (task,)))])
    schedule = clairvoyant_heft(TwoNodes(), trace)
    assert _spans(schedule) == {"a": ("n1", 5.0, 5.0)}
    assert schedule.responses == {"w": 4.0}


def test_a_node_that_is_never_repaired():
    either = Task("a", (Mode(2.0, {"n1": 1.0}), Mode(9.0, {"n2": 1.0})))
    trace = Trace.of([Arrival(0.0, Workflow("w", (either,))), Failure(1.0, "n1")])
    assert _spans(clairvoyant_heft(TwoNodes(), trace)) == {"a": ("n2", 0.0, 9.0)}
    only = Workflow("w", (Task("a", (Mode(2.0, {"n1": 1.0}),)),))
    with pytest.raises(ModelError, match="fits in no interval"):
        clairvoyant_heft(TwoNodes(), Trace.of([Arrival(0.0, only), Failure(1.0, "n1")]))


def test_a_known_arrival_makes_room_for_the_longer_workflow():
    # The long workflow arrives at 1 with the higher rank, so it is placed first, on n1 [1, 11).
    # The short one, which arrived at 0, takes the gap that is left on n1 or runs on n2.
    long = Workflow("long", (Task("l", (Mode(10.0, {"n1": 1.0}),)),))
    short = Workflow("short", (Task("s", (Mode(2.0, {"n1": 1.0}), Mode(5.0, {"n2": 1.0}))),))
    schedule = clairvoyant_heft(TwoNodes(), Trace.of([Arrival(0.0, short), Arrival(1.0, long)]))
    assert _spans(schedule) == {"l": ("n1", 1.0, 11.0), "s": ("n2", 0.0, 5.0)}
    assert list(schedule.responses) == ["short", "long"]


def test_one_arrival_without_outages_gives_the_published_heft_schedule():
    platform = ThreeProcessors()
    trace = Trace.of([Arrival(0.0, topcuoglu_graph())])
    schedule = clairvoyant_heft(platform, trace)
    heft = Heft().solve(online_problem(platform, trace), StopCriteria()).schedule
    assert heft is not None
    assert {r.task: (r.mode, r.start, r.end) for r in schedule.tasks} == {
        a.task: (a.mode, a.start, a.end) for a in heft.assignments
    }
    assert schedule.responses == {"sample": 80.0}


@pytest.mark.parametrize("seed", range(6))
def test_every_schedule_of_a_generated_trace_keeps_the_rules(seed: int):
    platform, trace = continuum_case(seed, load=1.2)
    schedule = clairvoyant_heft(platform, trace)
    assert broken_rules(platform, trace, schedule) == []
    problem = online_problem(platform, trace)
    assert check_run(problem, trace, as_run(platform, trace, schedule)) == ()
    assert schedule == clairvoyant_heft(platform, trace)


@pytest.mark.parametrize("seed", range(6))
def test_every_schedule_under_frequent_outages_keeps_the_rules(seed: int):
    # Short up times and pools of two cores, so that many tasks must skip several gaps.
    rng = random.Random(seed)
    nodes = tuple(Resource(f"n{n}", capacity=2.0) for n in range(3))
    platform = _Nodes(nodes)
    events = []
    for w in range(6):
        tasks = tuple(
            Task(f"w{w}/{t}", tuple(Mode(rng.uniform(0.0, 3.0), {n.id: 1.0}) for n in nodes))
            for t in range(5)
        )
        arcs = tuple(
            Dependency(f"w{w}/{a}", f"w{w}/{b}")
            for a in range(5)
            for b in range(a + 1, 5)
            if rng.random() < 0.3
        )
        events.append(Arrival(rng.uniform(0.0, 10.0), Workflow(f"w{w}", tasks, arcs)))
    model = AlternatingRenewal(Exponential(4.0), Exponential(2.0))
    outages = availability_events([n.id for n in nodes], model, seed=seed, horizon=40.0)
    trace = Trace.of(events).merged(outages)
    schedule = clairvoyant_heft(platform, trace)
    assert broken_rules(platform, trace, schedule) == []
    problem = online_problem(platform, trace)
    assert check_run(problem, trace, as_run(platform, trace, schedule)) == ()


class _Nodes:
    def __init__(self, resources: tuple[Resource, ...]) -> None:
        self.resources = resources
        self.network = None


def test_the_check_finds_a_broken_rule():
    trace = fork_trace()
    run = run_online(TwoNodes(), Trace.of([Arrival(0.0, fork())]), None)
    ends = {row[0]: row for row in run.attempts}
    schedule = clairvoyant_heft(TwoNodes(), trace)
    rows = tuple(
        type(r)(r.task, ends[r.task][1], ("n1", "n2")[ends[r.task][1]], *ends[r.task][2:4])
        for r in schedule.tasks
    )
    # A run made without the outage places a task across it.
    issues = broken_rules(TwoNodes(), trace, ClairvoyantSchedule(rows, schedule.responses))
    assert any("while it is down" in issue for issue in issues)


def test_the_mean_response_of_chosen_workflows():
    schedule = ClairvoyantSchedule((), {"x": 2.0, "y": 6.0})
    assert schedule.mean_response() == 4.0
    assert schedule.mean_response(["y"]) == 6.0
    with pytest.raises(ModelError, match="no workflows"):
        schedule.mean_response(["z"])
    with pytest.raises(ModelError, match="no workflow is chosen"):
        schedule.mean_response([])
