"""The measures of a trace from one run: hand cases, and counts on a generated case."""

from __future__ import annotations

import math
from typing import Any

import pytest

from dispatchatlas.core import Dependency, Mode, Task
from dispatchatlas.core.errors import ModelError, SerializationError
from dispatchatlas.online import (
    Arrival,
    Budget,
    EventHeft,
    Failure,
    OnlineEft,
    OnlineResult,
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
    failure_hits,
    failures_and_down_time,
    search_per_pass,
    start_shares,
    utilisation,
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
    # The windows hold 1.0 and 0.5 greedy plans, and 10 and 10 evaluations with named nodes.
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
    # plan is current at 1, and the pass is overtaken.
    trace = Trace.of([Arrival(0.0, Workflow("w", (_either_node(),))), Failure(1.0, "n1")])
    planner = RecordingPlanner(OnlineEft())
    result = run_online(TwoNodes(), trace, planner, clock=PlanningClock(rate=1.0))
    assert result.passes[0]["outcome"] == "overtaken"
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


def test_lost_work_and_an_empty_span_in_the_utilisation():
    # The fork loses b at 3 on n1. Its three finished tasks hold 2 + 3 + 1 seconds of a core.
    result = run_online(TwoNodes(), fork_trace(), None, clock=FREE)
    assert any(row[4] == "lost" for row in result.attempts)
    row = utilisation(TwoNodes(), fork_trace(), result, {}, load=0.5)
    finished = sum(r[3] - r[2] for r in result.attempts if r[4] == "finished")
    assert row["nominal"] == 0.5
    assert row["offered"] is None  # one arrival spans no time
    assert row["served"] == pytest.approx(finished / (2 * result.summary["end"]))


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
