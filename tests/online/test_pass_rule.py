"""Which events open a pass: every event by default, and fewer under a pass rule."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import pytest

from dispatchatlas.core import Dependency, Mode, Network, Resource, Task
from dispatchatlas.core.errors import ModelError
from dispatchatlas.core.serialization import digest
from dispatchatlas.online import (
    AlternatingRenewal,
    Arrival,
    EventHeft,
    Exponential,
    Failure,
    OnlineEft,
    OnlineResult,
    Plan,
    PlanningClock,
    PlanningContext,
    Repair,
    Trace,
    Workflow,
    availability_events,
    check_run,
    online_problem,
    run_online,
)
from dispatchatlas.online.planners import RecordingPlanner
from dispatchatlas.online.runner import PassRule
from dispatchatlas.online.trace_analysis import failure_hits
from tests.online.cases import TwoNodes, continuum_case, fork_trace

FREE = PlanningClock(rate=math.inf)
SLOW = PlanningClock(rate=1.0)  # one placement per second: every charge is visible
QUIET = PassRule(quiet_repairs=["device"])


@dataclass(frozen=True)
class Tiers:
    """Two devices and two fog nodes of one core each, without a network."""

    resources: tuple[Resource, ...] = (
        Resource("d1", tier="device"),
        Resource("d2", tier="device"),
        Resource("f1", tier="fog"),
        Resource("f2", tier="fog"),
    )
    network: Network | None = None


def _task(name: str, **durations: float) -> Task:
    return Task(name, tuple(Mode(d, {node: 1.0}) for node, d in durations.items()))


def _one(*tasks: Task, arcs: tuple[tuple[str, str], ...] = (), at: float = 0.0) -> Arrival:
    return Arrival(at, Workflow(tasks[0].id, tasks, tuple(Dependency(a, b) for a, b in arcs)))


def _run(trace: Trace, planner: Any = None, clock: PlanningClock = FREE, **options: Any) -> Any:
    options.setdefault("pass_rule", QUIET)
    result = run_online(Tiers(), trace, planner or OnlineEft(), clock=clock, **options)
    assert check_run(online_problem(Tiers(), trace), trace, result) == ()
    return result


def _began(result: OnlineResult) -> list[float]:
    return [row["began"] for row in result.passes]


def _spans(result: OnlineResult) -> list[tuple[str, int, float, float, str]]:
    return [tuple(row) for row in result.attempts]


def _record(result: OnlineResult, *without: str) -> dict[str, Any]:
    """Return a run's record without the wall times and the library version."""
    document = result.to_dict()
    document["passes"] = [{k: v for k, v in p.items() if k != "wall"} for p in document["passes"]]
    document["config"] = {
        k: v for k, v in document["config"].items() if k not in {"library", *without}
    }
    return document


# ---------------------------------------------------------------- the default


@pytest.mark.parametrize(
    ("planner", "expected"),
    [
        (OnlineEft(), "5e946defdf92e9c72a0b43736d76b38ca2d8f91c837d4b99e7e4c62aa9efa0b5"),
        (EventHeft(), "f9abe3ccb62a606dde5245d65b7602ccb6bc68b6cae5f98904996c444fdd7334"),
        (None, "29ba92a11c2e16c9638996070594d74aa8c5919587b2c0263737e1047e3fdece"),
    ],
)
def test_a_run_without_a_rule_keeps_its_records(planner: Any, expected: str):
    # The digests pin the whole record of a run whose times are whole numbers of seconds.
    result = run_online(TwoNodes(), fork_trace(), planner, clock=SLOW, seed=3)
    assert digest(_record(result)) == expected
    assert "pass_rule" not in result.config


def test_a_rule_that_quiets_nothing_leaves_the_records_of_a_run_unchanged():
    # n1 runs a task when it fails, and its repair is not on a quiet tier.
    default = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW)
    ruled = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW, pass_rule=PassRule())
    assert _record(ruled, "pass_rule") == _record(default)
    assert ruled.config["pass_rule"] == {"quiet_repairs": []}


# ---------------------------------------------------------------- each event


def test_every_arrival_opens_a_pass():
    trace = Trace.of([_one(_task("a", d1=5)), _one(_task("b", d1=5), at=1.0)])
    assert _began(_run(trace)) == [0.0, 1.0]


def test_a_failure_of_a_node_that_runs_a_task_opens_a_pass():
    trace = Trace.of([_one(_task("a", d1=4, f1=9)), Failure(1.0, "d1"), Repair(2.0, "d1")])
    result = _run(trace)
    assert _began(result) == [0.0, 1.0]
    assert _spans(result) == [("a", 0, 0.0, 1.0, "lost"), ("a", 1, 1.0, 10.0, "finished")]


def test_a_failure_of_a_node_with_a_planned_task_opens_a_pass():
    # b waits for a and is planned on d2, [4, 6). d2 fails before b starts, and b moves to f1.
    chain = _one(_task("a", d1=4), _task("b", d2=2, f1=3), arcs=(("a", "b"),))
    result = _run(Trace.of([chain, Failure(1.0, "d2"), Repair(20.0, "d2")]))
    assert _began(result) == [0.0, 1.0]
    assert _spans(result) == [("a", 0, 0.0, 4.0, "finished"), ("b", 1, 4.0, 7.0, "finished")]


def test_a_failure_that_touches_no_running_or_planned_task_opens_no_pass():
    trace = Trace.of(
        [
            _one(_task("a", d1=4, d2=5), _task("b", d1=4, f1=9), arcs=(("a", "b"),)),
            Failure(1.0, "d2"),
            Failure(2.0, "f1"),
            Failure(9.0, "d1"),
        ]
    )
    result = _run(trace)
    assert _began(result) == [0.0]  # d1 fails after its last task has finished
    assert _spans(result) == [("a", 0, 0.0, 4.0, "finished"), ("b", 0, 4.0, 8.0, "finished")]
    assert [row[:3] for row in result.events[1:]] == [
        [1.0, "failure", "d2"],
        [2.0, "failure", "f1"],
        [9.0, "failure", "d1"],
    ]
    # Every event keeps its forecasts and its recovery.
    assert [(row["time"], row["recovery_time"]) for row in result.recovery[1:3]] == [
        (1.0, 0.0),
        (2.0, 0.0),
    ]


def test_a_repair_opens_a_pass_except_on_a_quiet_tier():
    trace = Trace.of(
        [
            _one(_task("a", f2=9)),
            Failure(1.0, "d1"),
            Failure(1.0, "f1"),
            Repair(2.0, "d1"),
            Repair(3.0, "f1"),
        ]
    )
    assert _began(_run(trace)) == [0.0, 3.0]
    assert _began(_run(trace, pass_rule=PassRule())) == [0.0, 2.0, 3.0]
    assert _began(_run(trace, pass_rule=PassRule({"device", "fog"}))) == [0.0]
    assert _began(_run(trace, pass_rule=None)) == [0.0, 1.0, 2.0, 3.0]


def test_events_of_one_instant_open_one_pass_when_one_of_them_does():
    # The repair of d1 alone is quiet. With an arrival at its instant the pass may use d1.
    trace = Trace.of(
        [
            Failure(0.0, "d1"),
            Repair(2.0, "d1"),
            _one(_task("a", d1=1, f1=5), at=2.0),
        ]
    )
    result = _run(trace)
    assert _began(result) == [2.0]
    assert _spans(result) == [("a", 0, 2.0, 3.0, "finished")]


# ---------------------------------------------------------------- the nodes between passes


def test_a_repaired_node_joins_at_the_next_pass():
    # d1 is back at 1. The task planned on f1 at 0 stays there, and the task that arrives at 3 is
    # the first that may use d1.
    trace = Trace.of(
        [
            Failure(0.0, "d1"),
            _one(_task("a", f1=2), _task("b", d1=1, f1=4), arcs=(("a", "b"),)),
            Repair(1.0, "d1"),
            _one(_task("c", d1=1, f1=9), at=3.0),
        ]
    )
    result = _run(trace)
    assert _began(result) == [0.0, 3.0]
    assert _spans(result) == [
        ("a", 0, 0.0, 2.0, "finished"),
        ("b", 1, 2.0, 6.0, "finished"),
        ("c", 0, 3.0, 4.0, "finished"),
    ]


def test_an_answer_does_not_use_a_repaired_node_before_the_next_pass():
    # One placement per second. a is answered in [0, 1) and runs in [1, 2). b falls due at 2, after
    # the repair of d1 at 1.5, while the pass of the arrival still runs.
    chain = _one(_task("a", f2=1), _task("b", d1=1, f1=4, f2=5), arcs=(("a", "b"),))
    trace = Trace.of([Failure(0.0, "d1"), chain, Repair(1.5, "d1")])
    result = _run(trace, clock=SLOW)
    assert _began(result) == [0.0]
    # It is ranked over f1 and f2 alone: 2 placements, [2, 4), then f1.
    assert result.answers[1] == ["b", 2.0, 2.0, 4.0, 1, 4.0, 2]
    # By default the repair opens a pass, and the answer ranks all three nodes.
    default = _run(trace, clock=SLOW, pass_rule=None)
    assert _began(default) == [0.0, 1.5]
    assert default.answers[1] == ["b", 2.0, 2.0, 5.0, 0, 5.0, 3]


def test_an_answer_in_progress_drops_a_node_that_fails_and_is_repaired_quietly():
    # One placement per second. a is ranked over the three nodes in [0, 3). d1, the fastest, fails
    # at 1 and is repaired at 2, both quietly, so it takes no task before the next pass and the
    # answer at 3 takes f1. The answer keeps the charge of the three nodes that it ranked.
    trace = Trace.of([_one(_task("a", d1=1, f1=50, f2=60)), Failure(1.0, "d1"), Repair(2.0, "d1")])
    result = _run(trace, clock=SLOW)
    assert _began(result) == [0.0]
    assert result.answers == [["a", 0.0, 0.0, 3.0, 1, 3.0, 3]]


def test_an_answer_in_progress_uses_a_quietly_repaired_node_that_alone_can_run_the_task():
    # d1 is repaired quietly at 1.2, and f1 fails for good at 1.5. d1 alone is left at the answer.
    trace = Trace.of(
        [_one(_task("a", d1=1, f1=50)), Failure(1.0, "d1"), Repair(1.2, "d1"), Failure(1.5, "f1")]
    )
    result = _run(trace, clock=SLOW)
    assert _began(result) == [0.0]
    assert result.answers == [["a", 0.0, 0.0, 2.0, 0, 2.0, 2]]


def test_a_task_that_only_a_repaired_node_can_run_does_not_wait_for_a_pass():
    # a is lost at 1, when d1 fails, and no other node can run it. No event follows the repair.
    chain = _one(_task("a", d1=4), _task("b", d1=1, d2=1), arcs=(("a", "b"),))
    trace = Trace.of([chain, Failure(1.0, "d1"), Repair(5.0, "d1")])
    result = _run(trace)
    assert _began(result) == [0.0, 1.0]
    assert _spans(result)[:2] == [("a", 0, 0.0, 1.0, "lost"), ("a", 0, 5.0, 9.0, "finished")]
    assert result.summary["unfinished_tasks"] == 0


def test_a_quiet_failure_withdraws_an_answer_on_the_node():
    # One placement per second. a runs in [5, 6), and b, due at 6, is answered in [6, 8): it
    # reserves f1 from 26, twenty seconds after a. f1 fails at 9 without a running or a planned
    # task. b is answered again in [9, 10), on d2 alone, and this second delays the pass of the
    # arrival, 14 placements, from 14 to 15.
    tasks = (
        _task("a", f2=1),
        _task("b", f1=2, d2=3),
        _task("z", d1=50, f1=90, f2=90, d2=90),
    )
    arrival = Arrival(0.0, Workflow("w", tasks, (Dependency("a", "b", lag=20.0),)))
    result = _run(Trace.of([arrival, Failure(9.0, "f1")]), clock=SLOW)
    assert [(row["began"], row["ended"], row["outcome"]) for row in result.passes] == [
        (0.0, 15.0, "adopted")
    ]
    assert [row[1:] for row in result.answers if row[0] == "b"] == [
        [6.0, 6.0, 8.0, 0, 26.0, 2],
        [6.0, 9.0, 10.0, 1, 26.0, 1],
    ]
    assert ("b", 1, 26.0, 29.0, "finished") in _spans(result)


def test_a_pass_in_progress_outlives_a_quiet_failure_and_avoids_the_node():
    # One placement per second. The pass of the arrival at 0 plans c (after a and b) on d2, the
    # node that ends it first, and is adopted at 6. d2 fails at 3, idle and with no plan current,
    # so no pass opens. At the adoption c takes f1, and d2 stays empty until its repair at 40.
    arrival = _one(
        _task("a", d1=30),
        _task("b", f2=30),
        _task("c", d2=1, f1=2),
        arcs=(("a", "c"), ("b", "c")),
    )
    trace = Trace.of([arrival, Failure(3.0, "d2"), Repair(40.0, "d2")])
    planner = RecordingPlanner(OnlineEft())
    result = _run(trace, planner, clock=SLOW)
    assert [(row["began"], row["outcome"]) for row in result.passes] == [(0.0, "adopted")]
    assert planner.plans[0] is not None
    assert planner.plans[0].mode_of()[2] == 0  # the plan names d2
    assert _spans(result)[-1][:2] == ("c", 1)  # and c runs on f1
    assert result.summary["unfinished_tasks"] == 0


def test_the_count_of_hits_reads_the_plan_as_the_planner_returned_it():
    # The plan names d2 for c, and the adoption moves c to f1, because d2 is down then. d2 is back
    # from 10 to 15 and fails without a task, so no pass opens. f1 fails at 20 with c reserved on
    # it, and a pass opens. The count follows the plan: d2 is hit at 15 and f1 is not at 20.
    arrival = _one(
        _task("a", d1=30),
        _task("b", f2=30),
        _task("c", d2=1, f1=2),
        arcs=(("a", "c"), ("b", "c")),
    )
    trace = Trace.of(
        [
            arrival,
            Failure(3.0, "d2"),
            Repair(10.0, "d2"),
            Failure(15.0, "d2"),
            Repair(16.0, "d2"),
            Failure(20.0, "f1"),
        ]
    )
    planner = RecordingPlanner(OnlineEft())
    result = _run(trace, planner, clock=SLOW)
    assert _began(result) == [0.0, 20.0]
    tier = {r.id: r.endpoint for r in Tiers().resources}
    problem = online_problem(Tiers(), trace)
    rows = failure_hits(result, planner.plans, trace, problem, tier)
    assert (rows["device"]["failures"], rows["device"]["hit_planned"]) == (2, 1)
    assert (rows["fog"]["failures"], rows["fog"]["hit_planned"]) == (1, 0)


def test_a_planned_task_that_no_node_can_run_any_more_waits_with_its_successors():
    # The pass plans c on d2 and e after it. d2, the only node of c, fails before the adoption and
    # is repaired quietly at 40. c then runs on it at once, and e follows.
    arrival = _one(
        _task("a", d1=30),
        _task("c", d2=1),
        _task("e", f1=2, f2=3),
        arcs=(("a", "c"), ("c", "e")),
    )
    trace = Trace.of([arrival, Failure(2.0, "d2"), Repair(40.0, "d2")])
    result = _run(trace, clock=SLOW)
    assert _began(result) == [0.0]
    assert [row[0] for row in result.attempts] == ["a", "c", "e"]
    assert result.attempts[1][2] >= 40.0
    assert result.summary["unfinished_tasks"] == 0


class _Slowest:
    """Plans every task on its last allowed mode, after the greedy plan's cost."""

    name = "slowest"

    def describe(self) -> dict[str, Any]:
        return {"planner": self.name}

    def plan(self, context: PlanningContext) -> Plan:
        context.charge(4)
        return Plan(context.tasks, tuple(context.allowed(t)[-1] for t in context.tasks))


def test_an_answer_to_a_task_outside_the_plan_survives_the_adoption():
    # The pass that begins at 1 cannot plan x, whose only node d1 is down. d1 is repaired quietly
    # at 2. y ends at 4, and x is answered in [4, 5) for 24, twenty seconds after y. The pass is
    # adopted at 8 without x, and the answer still holds.
    tasks = (_task("x", d1=3), _task("y", f1=1, f2=8))
    arrival = Arrival(1.0, Workflow("w", tasks, (Dependency("y", "x", lag=20.0),)))
    trace = Trace.of([Failure(0.0, "d1"), arrival, Repair(2.0, "d1")])
    planner = RecordingPlanner(_Slowest())
    result = _run(trace, planner, clock=SLOW)
    assert [(row["began"], row["ended"], row["outcome"]) for row in result.passes] == [
        (1.0, 8.0, "adopted")
    ]
    assert planner.plans[0] is not None
    assert planner.plans[0].order == (1,)
    assert _spans(result) == [("y", 0, 3.0, 4.0, "finished"), ("x", 0, 24.0, 27.0, "finished")]


# ---------------------------------------------------------------- the whole rule


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("clock", [FREE, PlanningClock(rate=50.0), SLOW], ids=["free", "50", "1"])
def test_the_passes_begin_exactly_at_the_events_of_the_rule(seed: int, clock: PlanningClock):
    trace = _random_trace(seed)
    planner = RecordingPlanner(EventHeft())
    result = _run(trace, planner, clock=clock)
    assert result.summary["unfinished_tasks"] == 0  # no task waits for an event that never comes
    tier = {r.id: r.tier or r.id for r in Tiers().resources}
    problem = online_problem(Tiers(), trace)
    expected = {event.time for event in trace.events if isinstance(event, Arrival)}
    for event in trace.events:
        if isinstance(event, Repair) and tier[event.node] != "device":
            expected.add(event.time)
        elif isinstance(event, Failure):
            alone = Trace.of([Failure(event.time, event.node)])
            hits = failure_hits(result, planner.plans, alone, problem, tier)
            if hits[tier[event.node]]["hit"]:
                expected.add(event.time)
    if clock is FREE:  # else an adoption may have moved a planned task to another node
        assert _began(result) == sorted(expected)
    assert set(_began(result)) >= {a.time for a in trace.arrivals}
    assert len(result.passes) < len({event.time for event in trace.events})


def _random_trace(seed: int) -> Trace:
    """Workflows whose tasks run on one to four of the nodes, under frequent outages."""
    rng = random.Random(seed)
    nodes = [r.id for r in Tiers().resources]
    events = []
    for w in range(8):
        tasks = tuple(
            _task(
                f"w{w}-{t}",
                **{n: rng.uniform(0.2, 4.0) for n in rng.sample(nodes, rng.randint(1, 4))},
            )
            for t in range(4)
        )
        arcs = tuple((f"w{w}-{a}", f"w{w}-{b}") for a in range(4) for b in range(a + 1, 4))
        kept = tuple(arc for arc in arcs if rng.random() < 0.4)
        events.append(_one(*tasks, arcs=kept, at=rng.uniform(0.0, 40.0)))
    model = AlternatingRenewal(Exponential(8.0), Exponential(3.0))
    return Trace.of(events).merged(availability_events(nodes, model, seed=seed, horizon=60.0))


def test_a_run_with_a_rule_is_deterministic_and_round_trips():
    platform, trace = continuum_case(2)
    rule = PassRule(quiet_repairs=("edge",))
    first, second = (
        run_online(platform, trace, OnlineEft(), clock=PlanningClock(rate=100.0), pass_rule=rule)
        for _ in range(2)
    )
    assert _record(first) == _record(second)
    assert first.config["pass_rule"] == {"quiet_repairs": ["edge"]}
    assert OnlineResult.from_dict(first.to_dict()) == first
    assert check_run(online_problem(platform, trace), trace, first) == ()


def test_a_rule_changes_nothing_without_a_planner():
    platform, trace = continuum_case(1)
    default = run_online(platform, trace, None)
    ruled = run_online(platform, trace, None, pass_rule=PassRule({"fog", "edge"}))
    assert _record(ruled, "pass_rule") == _record(default)


def test_a_rule_is_checked():
    assert PassRule(["b", "a", "b"]).to_dict() == {"quiet_repairs": ["a", "b"]}
    assert PassRule({"a"}) == PassRule(("a",))
    for wrong in ("device", [1], None):
        with pytest.raises(ModelError, match="collection of tier names"):
            PassRule(wrong)  # type: ignore[arg-type]
    trace = Trace.of([_one(_task("a", d1=1))])
    with pytest.raises(ModelError, match="tiers that no node has"):
        _run(trace, pass_rule=PassRule({"devices"}))
