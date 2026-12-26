"""The measures of a trace from one run: hand cases, and counts on a generated case."""

from __future__ import annotations

import math
from typing import Any

import pytest

from dispatchatlas.benchmarks.continuum import three_tier_platform
from dispatchatlas.core import Dependency, Link, Mode, Network, Problem, Resource, Task
from dispatchatlas.core.errors import ModelError, SerializationError
from dispatchatlas.online import (
    Arrival,
    Budget,
    EventHeft,
    Failure,
    OnlineEft,
    OnlineResult,
    PassRule,
    PlanningClock,
    Repair,
    Trace,
    Workflow,
    online_problem,
    run_online,
)
from dispatchatlas.online.planners import RecordingPlanner
from dispatchatlas.online.trace_analysis import (
    decision_points,
    event_mix,
    failure_hits,
    failures_and_down_time,
    realised_ccr,
    search_per_pass,
    start_shares,
    utilisation,
    work_shares,
)
from tests.online.cases import TwoNodes, continuum_case, fork_trace

CLOCK = PlanningClock(rate=1e5)
FREE = PlanningClock(rate=math.inf)
TIERS = {"n1": "fog", "n2": "cloud"}
NO_HIT = {
    "failures": 0,
    "hit": 0,
    "hit_running": 0,
    "hit_planned": 0,
    "injected": 0,
    "injected_hit": 0,
}


def _either_node() -> Task:
    return Task("a", (Mode(2.0, {"n1": 1.0}), Mode(4.0, {"n2": 1.0})))


def _starts_down() -> Trace:
    """n1 is down from the start until 3, a arrives at 1, and n2 fails at 2 until 2.5."""
    return Trace.of(
        [
            Failure(0.0, "n1"),
            Repair(3.0, "n1"),
            Arrival(1.0, Workflow("w", (_either_node(),))),
            Failure(2.0, "n2"),
            Repair(2.5, "n2"),
        ]
    )


def _generated(seed: int = 3) -> tuple[Any, Trace, dict[str, str]]:
    platform, trace = continuum_case(seed, load=0.8)
    return platform, trace, {r.id: r.endpoint for r in platform.resources}


# ---------------------------------------------------------------- outages


def test_failures_and_down_time_by_hand():
    # n1 is down in [0, 3), its state at the start. n2 is down in [2, 4) and from 9 on.
    trace = Trace.of(
        [
            Failure(0.0, "n1"),
            Repair(3.0, "n1"),
            Failure(2.0, "n2"),
            Repair(4.0, "n2"),
            Failure(9.0, "n2"),
        ]
    )
    rows = failures_and_down_time(trace, TIERS, horizon=5.0, end=10.0)
    assert rows == {
        "cloud": {"failures_in_horizon": 1.0, "failures": 2.0, "down_seconds": 3.0},
        "fog": {"failures_in_horizon": 0.0, "failures": 0.0, "down_seconds": 3.0},
    }
    # The end cuts an outage short and leaves out the failures after it.
    assert failures_and_down_time(trace, TIERS, horizon=5.0, end=3.5)["cloud"] == {
        "failures_in_horizon": 1.0,
        "failures": 1.0,
        "down_seconds": 1.5,
    }
    # A tier without a failure keeps a row of zeros.
    calm = failures_and_down_time(Trace(()), TIERS, horizon=5.0, end=10.0)
    assert calm["fog"] == dict.fromkeys(("failures_in_horizon", "failures", "down_seconds"), 0.0)


# ---------------------------------------------------------------- decision points


def test_the_window_is_the_gain_times_the_mean_past_gap():
    platform, trace, _ = _generated()
    result = run_online(platform, trace, OnlineEft(), clock=CLOCK)
    points = decision_points(result, 0.5)
    assert points[0]["window"] == 0.0
    times = sorted({row["began"] for row in result.passes})
    third = next(p for p in points if p["time"] == times[2])
    assert third["window"] == pytest.approx(0.5 * (times[2] - times[0]) / 2)
    assert all(p["placements"] >= p["tasks"] for p in points)  # at least one node per task
    doubled = decision_points(result, 1.0)
    assert [p["window"] for p in doubled] == pytest.approx([2 * p["window"] for p in points])


def test_the_pass_of_nodes_that_start_down_is_no_decision_point():
    result = run_online(TwoNodes(), _starts_down(), OnlineEft(), clock=CLOCK)
    assert [row["began"] for row in result.passes] == [0.0, 1.0, 2.0, 2.5, 3.0]
    points = decision_points(result, 0.5)
    assert [p["time"] for p in points] == [1.0, 2.0, 2.5, 3.0]
    assert [p["window"] for p in points] == pytest.approx([0.0, 0.5, 0.375, 1 / 3])


@pytest.mark.parametrize("gain", [-0.1, math.inf, math.nan])
def test_a_bad_gain_is_refused(gain: float):
    result = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=CLOCK)
    with pytest.raises(ModelError, match="gain"):
        decision_points(result, gain)


@pytest.mark.parametrize("name", ["began", "tasks", "placements"])
def test_a_decision_point_needs_the_fields_of_its_pass(name: str):
    row = {"began": 1.0, "tasks": 2, "placements": 3}
    del row[name]
    whole = {"began": 0.0, "tasks": 1, "placements": 1}
    with pytest.raises(SerializationError, match=f"pass 1 has no field '{name}'"):
        decision_points(_record(passes=[whole, row]), 0.5)


def test_the_search_that_fits_in_the_windows_by_hand():
    points = [
        {"time": 0.0, "tasks": 10, "placements": 100, "window": 0.0},
        {"time": 1.0, "tasks": 10, "placements": 100, "window": 0.01},
        {"time": 2.0, "tasks": 20, "placements": 400, "window": 0.02},
        {"time": 3.0, "tasks": 0, "placements": 0, "window": 0.02},
    ]
    row = search_per_pass(points, (1.0e4, 1.0e6))
    assert (row["decision_points"], row["with_window"]) == (4, 2)
    assert (row["tasks_median"], row["placements_median"]) == (15, 250)
    assert row["window_median"] == pytest.approx(0.015)
    assert list(row["per_rate"]) == ["10000", "1e+06"]
    # The windows hold 1.0 and 0.5 greedy plans, and 10 and 10 evaluations with assigned nodes.
    slow, fast = row["per_rate"]["10000"], row["per_rate"]["1e+06"]
    assert slow == pytest.approx({"greedy_plans_median": 0.75, "assigned_evaluations_median": 10.0})
    assert fast == pytest.approx(
        {"greedy_plans_median": 75.0, "assigned_evaluations_median": 1000.0}
    )


@pytest.mark.parametrize("rate", [0.0, -1.0, math.inf, math.nan])
def test_a_placement_rate_is_positive_and_finite(rate: float):
    with pytest.raises(ModelError, match="placement rate"):
        search_per_pass([], (1.0, rate))


def test_no_window_leaves_the_medians_out():
    points = [{"time": 0.0, "tasks": 10, "placements": 100, "window": 0.0}]
    row = search_per_pass(points, (10.0,))
    assert row == {
        "decision_points": 1,
        "with_window": 0,
        "per_rate": {"10": {"greedy_plans_median": 0.0, "assigned_evaluations_median": 0.0}},
    }


# ---------------------------------------------------------------- starts


def test_the_shares_of_the_starts_by_hand():
    # Decision points at 0, 4 and 8 with a gain of 0.5 have windows 0, 2 and 2.
    result = _record(
        passes=[{"began": t, "tasks": 1, "placements": 1} for t in (0.0, 4.0, 8.0)],
        attempts=[[f"t{n}", 0, t, t + 1, "finished"] for n, t in enumerate((0.0, 5.0, 6.0, 9.0))],
    )
    points = decision_points(result, 0.5)
    assert [p["window"] for p in points] == [0.0, 2.0, 2.0]
    # The starts at 5 and 9 lie within the window, and the one at 6 is on its edge.
    assert start_shares(result, points) == {
        "starts": 4,
        "within_window_share": 0.5,
        "left_for_a_plan": 0.5,
    }


def test_a_run_without_starts_has_zero_shares():
    assert start_shares(_record(), []) == {
        "starts": 0,
        "within_window_share": 0.0,
        "left_for_a_plan": 1.0,
    }


def _record(**rows: Any) -> OnlineResult:
    return OnlineResult(config={}, seed=0, trace="", problem="", **rows)


# ---------------------------------------------------------------- hits


def test_a_failure_hits_the_task_running_on_its_node():
    # a runs on n1 from 0 and would end at 2. n1 fails at 1 and hits it. n2 also fails at 1, and
    # nothing runs or is planned there.
    trace = Trace.of(
        [
            Arrival(0.0, Workflow("w", (_either_node(),))),
            Failure(1.0, "n1"),
            Repair(5.0, "n1"),
            Failure(1.0, "n2"),
            Repair(6.0, "n2"),
        ]
    )
    planner = RecordingPlanner(OnlineEft())
    result = run_online(TwoNodes(), trace, planner, clock=CLOCK)
    injected: list[dict[str, Any]] = [{"node": "n1", "time": 1.0}, {"node": None, "time": 1.0}]
    problem = online_problem(TwoNodes(), trace)
    rows = failure_hits(result, planner.plans, trace, problem, TIERS, injected)
    assert rows["fog"] == {
        "failures": 1,
        "hit": 1,
        "hit_running": 1,
        "hit_planned": 0,
        "injected": 1,
        "injected_hit": 1,
    }
    assert rows["cloud"] == {**NO_HIT, "failures": 1}


@pytest.mark.parametrize("clock", [CLOCK, FREE], ids=["counted", "free"])
def test_a_failure_hits_a_task_that_the_current_plan_places_on_its_node(clock: PlanningClock):
    # a runs on n2 in [0, 5) and b follows on n1, its only node. n1 fails at 1, idle and planned.
    # The pass of the failure has no task to plan and is adopted at once. It is not the plan that
    # the failure hits.
    tasks = (Task("a", (Mode(5.0, {"n2": 1.0}),)), Task("b", (Mode(1.0, {"n1": 1.0}),)))
    trace = Trace.of(
        [
            Arrival(0.0, Workflow("w", tasks, (Dependency("a", "b"),))),
            Failure(1.0, "n1"),
            Repair(2.0, "n1"),
        ]
    )
    planner = RecordingPlanner(OnlineEft())
    result = run_online(TwoNodes(), trace, planner, clock=clock)
    problem = online_problem(TwoNodes(), trace)
    rows = failure_hits(result, planner.plans, trace, problem, TIERS)
    assert rows["fog"] == {**NO_HIT, "failures": 1, "hit": 1, "hit_planned": 1}
    assert rows["cloud"] == NO_HIT


@pytest.mark.parametrize("clock", [CLOCK, FREE], ids=["counted", "free"])
def test_a_planned_task_that_starts_elsewhere_at_the_failure_is_hit(clock: PlanningClock):
    # a runs on n2 in [0, 2), and the plan places b on n1 from 2 on. n1 fails at 2. With free
    # planning the pass of the failure starts b on n2 at that instant, and the plan that the
    # failure hits still held b on n1.
    tasks = (
        Task("a", (Mode(2.0, {"n2": 1.0}),)),
        Task("b", (Mode(1.0, {"n1": 1.0}), Mode(3.0, {"n2": 1.0}))),
    )
    trace = Trace.of(
        [Arrival(0.0, Workflow("w", tasks, (Dependency("a", "b"),))), Failure(2.0, "n1")]
    )
    planner = RecordingPlanner(OnlineEft())
    result = run_online(TwoNodes(), trace, planner, clock=clock)
    assert planner.plans[0] is not None
    assert planner.plans[0].mode_of()[1] == 0
    assert result.attempts[-1][:2] == ["b", 1]
    rows = failure_hits(result, planner.plans, trace, online_problem(TwoNodes(), trace), TIERS)
    assert rows["fog"] == {**NO_HIT, "failures": 1, "hit": 1, "hit_planned": 1}


def test_a_plan_adopted_after_the_failure_does_not_count():
    # One placement per second. The pass of the arrival takes longer than the failure waits, so no
    # plan is current at 1, and the pass is interrupted.
    trace = Trace.of([Arrival(0.0, Workflow("w", (_either_node(),))), Failure(1.0, "n1")])
    planner = RecordingPlanner(OnlineEft())
    result = run_online(TwoNodes(), trace, planner, clock=PlanningClock(rate=1.0))
    assert result.passes[0]["outcome"] == "interrupted"
    assert planner.plans[0] is not None
    rows = failure_hits(result, planner.plans, trace, online_problem(TwoNodes(), trace), TIERS)
    assert rows["fog"] == {**NO_HIT, "failures": 1}


def test_a_node_that_starts_down_is_no_failure():
    trace = _starts_down()
    planner = RecordingPlanner(OnlineEft())
    result = run_online(TwoNodes(), trace, planner, clock=CLOCK)
    rows = failure_hits(result, planner.plans, trace, online_problem(TwoNodes(), trace), TIERS)
    assert rows["fog"] == NO_HIT
    assert rows["cloud"] == {**NO_HIT, "failures": 1, "hit": 1, "hit_running": 1}
    assert failures_and_down_time(trace, TIERS, 10.0, result.summary["end"]) == {
        "fog": {"failures_in_horizon": 0.0, "failures": 0.0, "down_seconds": 3.0},
        "cloud": {"failures_in_horizon": 1.0, "failures": 1.0, "down_seconds": 0.5},
    }


def test_a_node_without_a_tier_is_refused_by_its_name():
    trace = _starts_down()
    result = run_online(TwoNodes(), trace, OnlineEft(), clock=CLOCK)
    problem = online_problem(TwoNodes(), trace)
    plans = [None] * len(result.passes)
    with pytest.raises(ModelError, match=r"no tier is given for the nodes \['n2'\]"):
        failures_and_down_time(trace, {"n1": "fog"}, horizon=5.0, end=5.0)
    with pytest.raises(ModelError, match=r"no tier is given for the nodes \['n1', 'n2'\]"):
        failure_hits(result, plans, trace, problem, {"n3": "fog"})


@pytest.mark.parametrize("name", ["began", "ended", "outcome"])
def test_the_hits_need_the_fields_of_the_passes(name: str):
    trace = _starts_down()
    planner = RecordingPlanner(OnlineEft())
    result = run_online(TwoNodes(), trace, planner, clock=CLOCK)
    for row in result.passes:
        del row[name]
    problem = online_problem(TwoNodes(), trace)
    with pytest.raises(SerializationError, match=f"has no field '{name}'"):
        failure_hits(result, planner.plans, trace, problem, TIERS)


def test_the_plans_must_match_the_passes():
    result = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=CLOCK)
    with pytest.raises(ModelError, match="0 plans for"):
        failure_hits(result, [], fork_trace(), online_problem(TwoNodes(), fork_trace()), TIERS)


@pytest.mark.parametrize("seed", range(4))
def test_the_counts_of_a_generated_trace_agree(seed: int):
    platform, trace, tiers = _generated(seed)
    failures = [e for e in trace.events if isinstance(e, Failure)]
    injected = [{"node": e.node, "time": e.time} for e in failures[::3]]
    planner = RecordingPlanner(OnlineEft())
    result = run_online(platform, trace, planner, clock=CLOCK)
    problem = online_problem(platform, trace)
    rows = failure_hits(result, planner.plans, trace, problem, tiers, injected)
    assert sum(row["failures"] for row in rows.values()) == len(failures) > 0
    assert sum(row["injected"] for row in rows.values()) == len(injected)
    for row in rows.values():
        assert row["hit"] <= row["failures"]
        assert max(row["hit_running"], row["hit_planned"]) <= row["hit"]
        assert row["injected_hit"] <= row["injected"]
    # A failure hits a running task exactly when it ends an attempt on its node.
    index = problem.task_index
    lost = {
        (node, row[3])
        for row in result.attempts
        if row[4] == "lost"
        for node in problem.tasks[index[row[0]]].modes[row[1]].demands
    }
    assert sum(row["hit_running"] for row in rows.values()) == len(lost)
    end = float(result.summary["end"])
    down = failures_and_down_time(trace, tiers, horizon=end, end=end)
    assert sum(row["failures"] for row in down.values()) == sum(e.time <= end for e in failures)


# ---------------------------------------------------------------- the event mix


def _mix(**counts: tuple[int, int]) -> dict[str, dict[str, int]]:
    """The event mix of the tiers cloud and fog, zero but for ``counts``, named ``fog_failure``."""
    kinds = ("arrival", "cloud failure", "cloud repair", "fog failure", "fog repair")
    given = {name.replace("_", " "): pair for name, pair in counts.items()}
    assert set(given) <= set(kinds)
    return {
        kind: dict(zip(("events", "opening_a_pass"), given.get(kind, (0, 0)), strict=True))
        for kind in kinds
    }


def test_the_event_mix_by_hand():
    # a runs on n1 in [0, 2). n2 is idle and holds no planned task when it fails at 1, and repairs
    # of the cloud are quiet, so neither event of n2 opens a pass. n1 fails at 1.5 under a, which
    # moves to n2, and its repair at 3 opens a pass. The arrival at 9 comes after the count ends.
    late = Workflow("late", (Task("z", (Mode(1.0, {"n1": 1.0}),)),))
    trace = Trace.of(
        [
            Arrival(0.0, Workflow("w", (_either_node(),))),
            Failure(1.0, "n2"),
            Repair(1.25, "n2"),
            Failure(1.5, "n1"),
            Repair(3.0, "n1"),
            Arrival(9.0, late),
        ]
    )
    rule = PassRule(quiet_repairs={"n2"})
    result = run_online(TwoNodes(), trace, OnlineEft(), clock=FREE, pass_rule=rule)
    assert [row["began"] for row in result.passes] == [0.0, 1.5, 3.0, 9.0]
    until_eight = _mix(
        arrival=(1, 1),
        cloud_failure=(1, 0),
        cloud_repair=(1, 0),
        fog_failure=(1, 1),
        fog_repair=(1, 1),
    )
    assert event_mix(result, trace, TIERS, 8.0) == until_eight
    # An event at the end counts, and one just after it does not.
    assert event_mix(result, trace, TIERS, 9.0)["arrival"] == {"events": 2, "opening_a_pass": 2}
    assert event_mix(result, trace, TIERS, 1.0) == _mix(arrival=(1, 1), cloud_failure=(1, 0))
    # Without the rule every event opens a pass, and without a planner there is none.
    every = event_mix(run_online(TwoNodes(), trace, OnlineEft(), clock=FREE), trace, TIERS, 8.0)
    assert all(row["opening_a_pass"] == row["events"] == 1 for row in every.values())
    alone = event_mix(run_online(TwoNodes(), trace, None, clock=FREE), trace, TIERS, 8.0)
    assert all((row["events"], row["opening_a_pass"]) == (1, 0) for row in alone.values())


def test_an_outage_that_holds_at_the_start_is_no_event_of_the_mix():
    trace = _starts_down()
    result = run_online(TwoNodes(), trace, OnlineEft(), clock=FREE)
    # The pass at time zero answers the outage of n1 alone. The repair that ends it counts.
    assert result.passes[0]["began"] == 0.0
    assert event_mix(result, trace, TIERS, math.inf) == _mix(
        arrival=(1, 1), cloud_failure=(1, 1), cloud_repair=(1, 1), fog_repair=(1, 1)
    )


def test_a_quiet_event_counts_with_the_pass_of_its_instant():
    # n2 is idle at its failure at 1, which alone opens no pass. The arrival at 1 opens one.
    other = Workflow("v", (Task("b", (Mode(1.0, {"n1": 1.0}),)),))
    trace = Trace.of(
        [Arrival(0.0, Workflow("w", (_either_node(),))), Failure(1.0, "n2"), Arrival(1.0, other)]
    )
    result = run_online(TwoNodes(), trace, OnlineEft(), clock=FREE, pass_rule=PassRule())
    assert [row["began"] for row in result.passes] == [0.0, 1.0]
    assert event_mix(result, trace, TIERS, 5.0) == _mix(arrival=(2, 2), cloud_failure=(1, 1))


def _on_n1(name: str, seconds: float) -> Workflow:
    return Workflow(name, (Task(f"{name}/a", (Mode(seconds, {"n1": 1.0}),)),))


def test_a_pass_stamped_just_before_its_event_counts():
    # The task ends at 0.1 + 0.7, which is less than 1e-9 before 0.8, and the runner applies the
    # arrival at 0.8 in that same step.
    trace = Trace.of([Arrival(0.1, _on_n1("v", 0.7)), Arrival(0.8, _on_n1("w", 1.0))])
    result = run_online(TwoNodes(), trace, OnlineEft(), clock=FREE)
    assert 0.0 < 0.8 - result.passes[1]["began"] < 1e-9
    assert event_mix(result, trace, TIERS, 5.0) == _mix(arrival=(2, 2))


def test_an_event_of_the_last_step_counts_at_the_end_of_the_run():
    # The run ends with its task at 0.1 + 0.7, less than 1e-9 before 0.8. The runner applies the
    # failure at 0.8 in that last step, and the failure opens a pass.
    trace = Trace.of([Arrival(0.1, _on_n1("v", 0.7)), Failure(0.8, "n2")])
    result = run_online(TwoNodes(), trace, OnlineEft(), clock=FREE)
    end = result.summary["end"]
    assert 0.0 < 0.8 - end < 1e-9
    assert [row["began"] for row in result.passes] == [0.1, end]
    assert event_mix(result, trace, TIERS, end) == _mix(arrival=(1, 1), cloud_failure=(1, 1))
    # A count that stops more than 1e-9 before the failure leaves it out.
    assert event_mix(result, trace, TIERS, 0.8 - 2e-9) == _mix(arrival=(1, 1))


@pytest.mark.parametrize("seed", range(4))
def test_the_event_mix_of_a_generated_trace_agrees(seed: int):
    platform, trace, tiers = _generated(seed)
    result = run_online(platform, trace, OnlineEft(), clock=CLOCK)
    end = float(result.summary["end"])
    mix = event_mix(result, trace, tiers, end)
    assert mix["arrival"]["events"] == len(trace.arrivals)
    down = failures_and_down_time(trace, tiers, horizon=end, end=end)
    for tier in sorted(set(tiers.values())):
        assert mix[f"{tier} failure"]["events"] == down[tier]["failures"]
        repairs = [e for e in trace.events if isinstance(e, Repair) and tiers[e.node] == tier]
        assert mix[f"{tier} repair"]["events"] == sum(e.time <= end for e in repairs)
    assert all(row["opening_a_pass"] == row["events"] for row in mix.values())


def test_the_event_mix_needs_the_tiers_and_the_times_of_the_passes():
    trace = _starts_down()
    result = run_online(TwoNodes(), trace, OnlineEft(), clock=FREE)
    with pytest.raises(ModelError, match=r"no tier is given for the nodes \['n2'\]"):
        event_mix(result, trace, {"n1": "fog"}, 5.0)
    del result.passes[1]["began"]
    with pytest.raises(SerializationError, match="pass 1 has no field 'began'"):
        event_mix(result, trace, TIERS, 5.0)


# ---------------------------------------------------------------- the realised CCR


class _Linked:
    """A fog and a cloud node of two cores each, and a link of 10 units per second and 0.5 s."""

    resources = (
        Resource("f", capacity=2.0, tier="fog", metadata={"speed": 2.0}),
        Resource("c", capacity=2.0, tier="cloud", metadata={"speed": 5.0}),
    )
    network = Network((Link("fog", "cloud", bandwidth=10.0, latency=0.5),))


def _on(name: str, fog: float, cloud: float, cores: float = 1.0) -> Task:
    return Task(name, (Mode(fog, {"f": cores}, location="f"), Mode(cloud, {"c": cores}, "c")))


def _chain() -> Workflow:
    """a on the fog, b and c on the cloud, each edge with 40 units of data."""
    tasks = (_on("a", 2.0, 90.0), _on("b", 90.0, 1.0), _on("c", 90.0, 3.0))
    edges = (Dependency("a", "b", data=40.0), Dependency("b", "c", data=40.0))
    return Workflow("w", tasks, edges)


def test_the_realised_ccr_by_hand():
    trace = Trace.of([Arrival(0.0, _chain())])
    result = run_online(_Linked(), trace, EventHeft(), clock=FREE)
    assert [row[:2] for row in result.attempts] == [["a", 0], ["b", 1], ["c", 1]]
    # a to b takes 0.5 s and 40 / 10 s, and b to c stays on one node. The tasks take 2, 1 and 3 s.
    parts = realised_ccr(result, online_problem(_Linked(), trace))
    assert parts == {
        "ccr": pytest.approx((4.5 + 0.0) / 2 / 2.0),
        "data": pytest.approx((4.0 + 0.0) / 2 / 2.0),
        "latency": pytest.approx((0.5 + 0.0) / 2 / 2.0),
    }


def test_the_parts_give_the_ratio_at_another_data_volume():
    # On the same placement, five times the data takes 20.5 s from a to b.
    trace = Trace.of([Arrival(0.0, _chain())])
    problem = online_problem(_Linked(), trace)
    result = run_online(_Linked(), trace, EventHeft(), clock=FREE)
    parts = realised_ccr(result, problem)
    more = Problem(
        id="more",
        tasks=problem.tasks,
        resources=problem.resources,
        dependencies=tuple(Dependency(d.before, d.after, data=200.0) for d in problem.dependencies),
        network=problem.network,
    )
    assert realised_ccr(result, more)["ccr"] == pytest.approx(20.5 / 2 / 2.0)
    assert parts["latency"] + 5.0 * parts["data"] == pytest.approx(20.5 / 2 / 2.0)


def test_a_task_that_runs_again_counts_once_on_the_node_where_it_finishes():
    # a runs on the fog, and b starts there at 2. The fog node fails at 3 under b, which runs again
    # on the cloud, so a's data crosses the link: 0.5 s and 20 / 10 s.
    tasks = (_on("a", 2.0, 90.0), _on("b", 4.0, 8.0))
    trace = Trace.of(
        [
            Arrival(0.0, Workflow("w", tasks, (Dependency("a", "b", data=20.0),))),
            Failure(3.0, "f"),
        ]
    )
    result = run_online(_Linked(), trace, EventHeft(), clock=FREE)
    assert [(row[0], row[1], row[4]) for row in result.attempts] == [
        ("a", 0, "finished"),
        ("b", 0, "lost"),
        ("b", 1, "finished"),
    ]
    parts = realised_ccr(result, online_problem(_Linked(), trace))
    assert parts["ccr"] == pytest.approx(2.5 / ((2.0 + 8.0) / 2))
    assert parts["latency"] == pytest.approx(0.5 / 5.0)


def test_a_task_that_never_finishes_leaves_the_ratio_with_its_dependencies():
    # c runs on the cloud from 7.5 on. The cloud node fails at 8 and stays down, and the fog cannot
    # run c, so c never finishes. What is left is a to b.
    chain = _chain()
    cloud_only = Task("c", (Mode(3.0, {"c": 1.0}, location="c"),))
    workflow = Workflow("w", (*chain.tasks[:2], cloud_only), chain.dependencies)
    trace = Trace.of([Arrival(0.0, workflow), Failure(8.0, "c")])
    result = run_online(_Linked(), trace, EventHeft(), clock=FREE)
    assert [(row[0], row[4]) for row in result.attempts] == [
        ("a", "finished"),
        ("b", "finished"),
        ("c", "lost"),
    ]
    parts = realised_ccr(result, online_problem(_Linked(), trace))
    assert parts["ccr"] == pytest.approx(4.5 / 1.5)
    nothing = _record(attempts=[["a", 0, 0.0, 1.0, "lost"]])
    with pytest.raises(ModelError, match="no task of the run finishes"):
        realised_ccr(nothing, online_problem(_Linked(), trace))


def _fog_to_cloud(fog: float, cloud: float, data: float) -> dict[str, float]:
    """The parts for one task on the fog, one on the cloud, and an edge from the first."""
    tasks = (
        Task("a", (Mode(fog, {"f": 1.0}, location="f"),)),
        Task("b", (Mode(cloud, {"c": 1.0}, location="c"),)),
    )
    trace = Trace.of([Arrival(0.0, Workflow("w", tasks, (Dependency("a", "b", data=data),)))])
    result = run_online(_Linked(), trace, OnlineEft(), clock=FREE)
    return realised_ccr(result, online_problem(_Linked(), trace))


def test_a_task_of_no_duration_is_left_out_of_the_mean_duration():
    # The transfer takes 0.5 s and 20 / 10 s. The mean duration is that of b alone, 4 s.
    assert _fog_to_cloud(0.0, 4.0, data=20.0) == {
        "ccr": pytest.approx(2.5 / 4.0),
        "data": pytest.approx(2.0 / 4.0),
        "latency": pytest.approx(0.5 / 4.0),
    }


def test_the_ratio_is_zero_without_communication_or_durations():
    nothing = {"ccr": 0.0, "data": 0.0, "latency": 0.0}
    result = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=FREE)
    assert realised_ccr(result, online_problem(TwoNodes(), fork_trace())) == nothing  # no network
    assert _fog_to_cloud(2.0, 4.0, data=0.0) == nothing
    assert _fog_to_cloud(0.0, 0.0, data=20.0) == nothing


# ---------------------------------------------------------------- utilisation


def test_the_utilisation_by_hand():
    # n1 has speed 1 and n2 speed 3, so the platform completes 4 per second. a runs 2 s on n1 and
    # b, which arrives at 4, runs 1 s on n2: work 2 + 3 = 5 over 4 s of arrivals and 5 s of run.
    trace = Trace.of(
        [
            Arrival(0.0, Workflow("v", (Task("a", (Mode(2.0, {"n1": 1.0}),)),))),
            Arrival(4.0, Workflow("w", (Task("b", (Mode(1.0, {"n2": 1.0}),)),))),
        ]
    )
    result = run_online(TwoNodes(), trace, None, clock=FREE)
    row = utilisation(TwoNodes(), trace, result, {"n2": 3.0}, load=0.5)
    assert row["nominal"] == pytest.approx(0.5 * 3 * 2 / 4)
    assert row["offered"] == pytest.approx(5 / (4 * 4))
    assert row["served"] == pytest.approx(5 / (4 * 5))


def test_the_utilisation_counts_every_core_that_a_task_holds():
    # a holds two fog cores of speed 2 for 2 s, 8 units of work. The two nodes complete 14 per s.
    trace = Trace.of([Arrival(0.0, Workflow("w", (_on("a", 2.0, 90.0, cores=2.0),)))])
    result = run_online(_Linked(), trace, None, clock=FREE)
    row = utilisation(_Linked(), trace, result, {"fog": 2.0, "cloud": 5.0}, load=0.5)
    assert row["served"] == pytest.approx(8.0 / (14.0 * 2.0))


def test_lost_work_and_an_empty_span_in_the_utilisation():
    # The fork loses b at 3 on n1. Its three finished tasks hold 2 + 3 + 1 seconds of a core.
    result = run_online(TwoNodes(), fork_trace(), None, clock=FREE)
    assert any(row[4] == "lost" for row in result.attempts)
    row = utilisation(TwoNodes(), fork_trace(), result, {}, load=0.5)
    finished = sum(r[3] - r[2] for r in result.attempts if r[4] == "finished")
    assert row["nominal"] == 0.5
    assert row["offered"] is None  # one arrival spans no time
    assert row["served"] == pytest.approx(finished / (2 * result.summary["end"]))


# ---------------------------------------------------------------- the work of the tiers


def test_the_work_shares_by_hand():
    # a holds one fog core for 2 s, and b and c one cloud core for 1 s and 3 s.
    trace = Trace.of([Arrival(0.0, _chain())])
    problem = online_problem(_Linked(), trace)
    result = run_online(_Linked(), trace, EventHeft(), clock=FREE)
    # The platform records speed 2 for the fog and 5 for the cloud.
    assert work_shares(result, problem) == {
        "cloud": pytest.approx(4 * 5 / 24),
        "fog": pytest.approx(2 * 2 / 24),
    }
    # The speeds of the caller replace them, and a tier without an entry has speed 1.
    assert work_shares(result, problem, {"cloud": 4.0}) == {
        "cloud": pytest.approx(16 / 18),
        "fog": pytest.approx(2 / 18),
    }


def test_the_work_counts_every_core_and_no_lost_attempt():
    # a holds two fog cores for 2 s. b starts on the fog at 2, is lost at 3 and takes 8 s of one
    # cloud core.
    tasks = (_on("a", 2.0, 90.0, cores=2.0), _on("b", 4.0, 8.0))
    trace = Trace.of(
        [Arrival(0.0, Workflow("w", tasks, (Dependency("a", "b"),))), Failure(3.0, "f")]
    )
    result = run_online(_Linked(), trace, EventHeft(), clock=FREE)
    assert [row[4] for row in result.attempts] == ["finished", "lost", "finished"]
    shares = work_shares(result, online_problem(_Linked(), trace), {})
    assert shares == {"cloud": pytest.approx(8 / 12), "fog": pytest.approx(4 / 12)}


def test_a_run_without_finished_work_has_zero_shares():
    problem = online_problem(_Linked(), Trace.of([Arrival(0.0, _chain())]))
    assert work_shares(_record(), problem) == {"cloud": 0.0, "fog": 0.0}


@pytest.mark.parametrize("speed", [0.0, -1.0, math.inf, math.nan, True])
def test_a_speed_is_positive_and_finite(speed: float):
    problem = online_problem(_Linked(), Trace.of([Arrival(0.0, _chain())]))
    with pytest.raises(ModelError, match="the speed of a fog core must be"):
        work_shares(_record(), problem, {"fog": speed})


def test_a_speed_for_a_tier_that_no_node_has_is_refused():
    trace = Trace.of([Arrival(0.0, _chain())])
    problem = online_problem(_Linked(), trace)
    result = run_online(_Linked(), trace, EventHeft(), clock=FREE)
    with pytest.raises(ModelError, match=r"tiers that no node has: \['Cloud', 'edge'\]"):
        work_shares(result, problem, {"edge": 2.0, "fog": 2.0, "Cloud": 5.0})


@pytest.mark.parametrize("speed", [0.0, "fast"])
def test_a_speed_that_a_node_records_is_a_positive_number(speed: float | str):
    node = Resource("f", tier="fog", metadata={"speed": speed})
    problem = Problem("p", (Task("a", (Mode(1.0, {"f": 1.0}),)),), (node,))
    with pytest.raises(ModelError, match="the speed of node 'f' must be"):
        work_shares(_record(), problem)
    assert work_shares(_record(), problem, {"fog": 2.0}) == {"fog": 0.0}


@pytest.mark.parametrize("seed", range(3))
def test_the_work_shares_and_the_utilisation_count_the_same_work(seed: int):
    # With speed 1 on one tier and a tiny speed elsewhere, the served work is that of the tier.
    platform, trace, tiers = _generated(seed)
    result = run_online(platform, trace, OnlineEft(), clock=CLOCK)
    problem = online_problem(platform, trace)
    shares = work_shares(result, problem, {})
    assert sum(shares.values()) == pytest.approx(1.0)
    names = sorted(set(tiers.values()))
    assert sorted(shares) == names
    work = {
        tier: utilisation(
            platform, trace, result, {n: 1.0 if n == tier else 1e-12 for n in names}, load=1.0
        )["served"]
        for tier in names
    }
    cores = {tier: sum(r.capacity for r in platform.resources if r.tier == tier) for tier in names}
    done = {tier: (served or 0.0) * cores[tier] for tier, served in work.items()}
    for tier in names:
        assert shares[tier] == pytest.approx(done[tier] / sum(done.values()), abs=1e-9)


def test_the_speeds_of_a_three_tier_platform_are_read_from_its_nodes():
    platform = three_tier_platform(devices=1, edge=1, fog=1, cloud=1)
    nodes = [platform.resource(name) for name in ("device-0", "edge-0", "cloud-0")]
    tasks = tuple(
        Task(name, platform.modes(6.0, [node]))
        for name, node in zip(("a", "b", "c"), nodes, strict=True)
    )
    trace = Trace.of([Arrival(0.0, Workflow("w", tasks))])
    result = run_online(platform, trace, None, clock=FREE)
    # Every task has 6 units of work, whatever the speed of its node.
    assert work_shares(result, online_problem(platform, trace)) == {
        "cloud": pytest.approx(1 / 3),
        "device": pytest.approx(1 / 3),
        "edge": pytest.approx(1 / 3),
        "fog": 0.0,
    }


# ---------------------------------------------------------------- the recording planner


def test_the_recording_planner_changes_nothing_and_keeps_every_plan():
    platform, trace, _ = _generated()
    for inner in (OnlineEft(), EventHeft()):
        planner = RecordingPlanner(inner)
        plain = run_online(platform, trace, inner, clock=CLOCK, seed=1)
        recorded = run_online(platform, trace, planner, clock=CLOCK, seed=1)
        assert planner.name == inner.name
        assert planner.describe() == inner.describe()
        assert recorded.config == plain.config
        assert recorded.attempts == plain.attempts
        assert len(planner.plans) == len(plain.passes)


def test_the_recording_planner_keeps_a_gap_for_a_pass_without_a_plan():
    # The budget of one placement ends every pass that has a task to plan.
    planner = RecordingPlanner(OnlineEft())
    result = run_online(TwoNodes(), fork_trace(), planner, clock=CLOCK, budget=Budget(placements=1))
    assert len(planner.plans) == len(result.passes)
    assert planner.plans[0] is None
    assert result.passes[0]["outcome"] != "adopted"
