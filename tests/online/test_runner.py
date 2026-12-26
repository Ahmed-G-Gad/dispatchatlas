"""The online loop: hand-checked runs, commitment, failures, the greedy property, and the clock."""

from __future__ import annotations

import math
from typing import Any

import pytest

from dispatchatlas.core import Mode, Task
from dispatchatlas.core.errors import ConfigError, ModelError
from dispatchatlas.core.seeds import derive_seed
from dispatchatlas.core.solver import StopCriteria
from dispatchatlas.online import (
    Arrival,
    Budget,
    EventHeft,
    Failure,
    OnlineEft,
    PassOutcome,
    Plan,
    PlanningClock,
    PlanningContext,
    TaskStatus,
    Trace,
    WarmRestart,
    Workflow,
    check_run,
    online_problem,
    run_online,
)
from dispatchatlas.solvers.rules import Heft
from tests.online.cases import (
    ThreeProcessors,
    TwoNodes,
    continuum_case,
    fork,
    fork_trace,
    topcuoglu_graph,
)

FREE = PlanningClock(rate=math.inf)
SLOW = PlanningClock(rate=1.0)  # one placement per second: every charge is visible


def _attempts(result: Any) -> list[tuple[str, int, float, float, str]]:
    return [tuple(row) for row in result.attempts]


def test_the_fork_under_free_planning():
    # a goes to n1 (finishes at 2, not 4). At 2, b and c fall due, b first by
    # index: n1 and n2 both finish it at 5, the lower mode wins, n1 [2, 5). c then
    # finishes at 6 on n1, 7 on n2: n1 [5, 6). n1 fails at 3: b is lost after 1
    # second and c's plan on n1 is withdrawn. Rescheduled at 3 on n2 alone, in due
    # order: c (due since 2) [3, 8), then b (due since 3) [8, 11). By the repair at
    # 10 both have started. The workflow finishes at 11.
    for planner in (None, OnlineEft()):
        result = run_online(TwoNodes(), fork_trace(), planner, clock=FREE)
        assert _attempts(result) == [
            ("a", 0, 0.0, 2.0, "finished"),
            ("b", 0, 2.0, 3.0, "lost"),
            ("c", 1, 3.0, 8.0, "finished"),
            ("b", 1, 8.0, 11.0, "finished"),
        ]
        assert result.workflows == [["w", 0.0, 11.0, 11.0]]
        assert result.summary["lost_work"] == 1.0
        assert result.summary["lost_attempts"] == 1
        assert check_run(online_problem(TwoNodes(), fork_trace()), fork_trace(), result) == ()


def test_the_summary_holds_the_mean_and_the_largest_response():
    trace = Trace.of(
        Arrival(at, Workflow(name, (Task(name, (Mode(seconds, {"n1": 1.0}),)),)))
        for name, at, seconds in (("v", 0.0, 2.0), ("w", 3.0, 4.0))
    )
    summary = run_online(TwoNodes(), trace, None, clock=FREE).summary
    assert (summary["mean_response"], summary["max_response"]) == (3.0, 4.0)


def test_the_fork_with_one_placement_per_second_under_online_eft():
    # Pass 0 begins at 0 and costs 6 placements (2 modes x 3 tasks), 6 seconds.
    # Answering comes first: a is ranked from 0 to 2 (2 placements) and starts
    # on n1 at 2. n1 fails at 3, losing a after 1 second and interrupting pass 0.
    # Pass 1 begins at 3 and costs 3 (n2 only). a is answered first, from 3 to 4,
    # and starts on n2 at 4 [4, 8). Pass 1 resumes at 4 and is adopted at 7: its
    # plan, made at 3, puts b then c on n2, placed after a: b [8, 11), c [11, 16).
    # The repair at 10 withdraws c's plan. Pass 2 begins at 10 and costs 2, and c is
    # answered from 10 to 12 on n1, which finishes it at 13, not 17 on n2. Pass 2
    # is adopted at 14 with nothing left to place.
    result = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW)
    assert _attempts(result) == [
        ("a", 0, 2.0, 3.0, "lost"),
        ("a", 1, 4.0, 8.0, "finished"),
        ("b", 1, 8.0, 11.0, "finished"),
        ("c", 0, 12.0, 13.0, "finished"),
    ]
    summary = [
        (p["index"], p["began"], p["ended"], p["outcome"], p["placements"], p["charged"])
        for p in result.passes
    ]
    assert summary == [
        (0, 0.0, 3.0, "interrupted", 6, 6.0),
        (1, 3.0, 7.0, "adopted", 3, 3.0),
        (2, 10.0, 14.0, "adopted", 2, 2.0),
    ]
    assert [row[0] for row in result.answers] == ["a", "a", "c"]
    assert [(row[2], row[3], row[6]) for row in result.answers] == [
        (0.0, 2.0, 2),
        (3.0, 4.0, 1),
        (10.0, 12.0, 2),
    ]
    assert result.workflows == [["w", 0.0, 13.0, 13.0]]
    assert result.summary["charged"] == 6 + 3 + 2 + 2 + 1 + 2
    assert result.summary["end"] == 14.0


def test_the_fork_with_one_placement_per_second_under_the_dispatcher():
    # Without a planner every task is answered when it falls due, and an answer is
    # never revised unless its node fails. a: ranked 0-2, n1 at 2, lost at 3,
    # ranked again 3-4 on n2 alone, [4, 8). At 8, b and c fall due with n1 down:
    # b ranked 8-9, n2 [9, 12). c ranked 9-10 over n2 only, which it was charged
    # for, so the repair at 10 does not help it: n2 [12, 17).
    result = run_online(TwoNodes(), fork_trace(), None, clock=SLOW)
    assert _attempts(result) == [
        ("a", 0, 2.0, 3.0, "lost"),
        ("a", 1, 4.0, 8.0, "finished"),
        ("b", 1, 9.0, 12.0, "finished"),
        ("c", 1, 12.0, 17.0, "finished"),
    ]
    assert result.passes == []
    assert result.workflows == [["w", 0.0, 17.0, 17.0]]


def test_recovery_of_the_fork_after_its_failure_and_its_repair():
    # Forecasts of the workflow's response under online EFT at one placement per
    # second. Just after the arrival: a n1 [0, 2), b n1 [2, 5), c n1 [5, 6): 6
    # (forecasts use the dispatch rule at once). Just before the failure at 3: a
    # runs [2, 4) on n1, then b n1 [4, 7) and c n1 [7, 8): 8. Just after: a
    # restarts on n2 alone, a [3, 7), b [7, 10), c [10, 15): 15. At the adoption
    # at 7: b [8, 11), c [11, 16): 16. It is 16 again just before the repair, 11 just
    # after it (c on n1 [10, 11)), and at the adoption at 14 the workflow has
    # finished, at 13. The failure's cohort never returns within 5% of 8: it is
    # censored at the end of the run, 14, after 11 seconds, with a degradation of
    # (15-8)*4 + (16-8)*3 + (11-8)*4 = 64. The repair's cohort is at 11 against 16
    # at once: recovered after 0 seconds.
    result = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW, tolerance=0.05)
    assert [(row[0], row[1], row[2]) for row in result.forecasts] == [
        (0.0, "post", 6.0),
        (3.0, "pre", 8.0),
        (3.0, "post", 15.0),
        (7.0, "adopt", 16.0),
        (10.0, "pre", 16.0),
        (10.0, "post", 11.0),
        (14.0, "adopt", 13.0),
    ]
    arrival, failure, repair = result.recovery
    assert arrival["cohort"] == 0
    assert arrival["recovered"] is None
    assert failure["before"] == 8.0
    assert failure["after"] == 15.0
    assert failure["recovered"] is False
    assert failure["recovery_time"] == 11.0
    assert failure["degradation"] == 64.0
    assert repair["recovered"] is True
    assert repair["recovery_time"] == 0.0
    assert repair["degradation"] == 0.0


@pytest.mark.parametrize("seed", range(4))
def test_online_eft_commits_where_the_dispatcher_does_under_free_planning(seed):
    platform, trace = continuum_case(seed, failures=False)
    alone = run_online(platform, trace, None, clock=FREE)
    greedy = run_online(platform, trace, OnlineEft(), clock=FREE)
    assert greedy.attempts == alone.attempts
    assert greedy.workflows == alone.workflows


@pytest.mark.parametrize("clock", [FREE, PlanningClock(rate=2000.0)])
@pytest.mark.parametrize("seed", range(3))
def test_a_planner_that_seeds_and_never_searches_commits_where_greedy_does(seed, clock):
    platform, trace = continuum_case(seed)
    greedy = run_online(platform, trace, OnlineEft(), clock=clock, seed=seed)
    seeded = run_online(
        platform,
        trace,
        WarmRestart("tabu-search", evaluations=0, reuse=False),
        clock=clock,
        seed=seed,
    )
    assert seeded.attempts == greedy.attempts
    assert [p["placements"] for p in seeded.passes] == [p["placements"] for p in greedy.passes]
    assert seeded.forecasts == greedy.forecasts


def _as_planned(platform: Any, trace: Trace) -> list[tuple[str, int, float, float, str]]:
    """The attempts of a run that executes HEFT's static schedule of the trace's problem."""
    schedule = Heft().solve(online_problem(platform, trace), StopCriteria()).schedule
    assert schedule is not None
    rows = [(a.task, a.mode, a.start, a.end, "finished") for a in schedule.assignments]
    return sorted(rows, key=lambda row: row[0])


@pytest.mark.parametrize("arrival", [0.0, 5.0])
def test_event_heft_commits_the_published_schedule_on_one_arrival(arrival):
    trace = Trace.of([Arrival(arrival, topcuoglu_graph())])
    result = run_online(ThreeProcessors(), trace, EventHeft(), clock=FREE)
    assert sorted(_attempts(result), key=lambda r: r[0]) == _as_planned(ThreeProcessors(), trace)
    assert result.workflows == [["sample", arrival, arrival + 80.0, 80.0]]
    assert result.config["planner"] == {"planner": "event-heft"}


@pytest.mark.parametrize("seed", range(4))
def test_event_heft_commits_where_heft_plans_on_one_arrival(seed):
    platform, trace = continuum_case(seed, applications=1, failures=False)
    result = run_online(platform, trace, EventHeft(), clock=FREE)
    assert sorted(_attempts(result), key=lambda r: r[0]) == _as_planned(platform, trace)


def test_event_heft_ranks_lost_work_again_by_rank_and_not_by_due_time():
    # Up to the failure at 3 the run is the greedy one: a on n1 [0, 2), b on n1
    # from 2. At 3 both b, lost, and c wait for n2. Their ranks tie at 3, so b
    # goes first by index: b [3, 6), c [6, 11). Online EFT takes c first, due
    # since 2.
    result = run_online(TwoNodes(), fork_trace(), EventHeft(), clock=FREE)
    assert _attempts(result) == [
        ("a", 0, 0.0, 2.0, "finished"),
        ("b", 0, 2.0, 3.0, "lost"),
        ("b", 1, 3.0, 6.0, "finished"),
        ("c", 1, 6.0, 11.0, "finished"),
    ]


@pytest.mark.parametrize("seed", range(3))
def test_event_heft_costs_what_the_greedy_plan_costs_and_runs_are_feasible(seed):
    platform, trace = continuum_case(seed, applications=8)
    result = run_online(platform, trace, EventHeft(), clock=PlanningClock(rate=2000.0))
    assert check_run(online_problem(platform, trace), trace, result) == ()
    assert result.summary["unfinished_tasks"] == 0

    class Costed:
        name = "costed"

        def describe(self) -> dict[str, Any]:
            return {"planner": self.name}

        def plan(self, context: PlanningContext) -> Plan | None:
            plan = EventHeft().plan(context)
            assert context.placements == context.seed_cost
            return plan

    run_online(platform, trace, Costed(), clock=PlanningClock(rate=2000.0))


def test_event_heft_overruns_a_budget_it_cannot_pay():
    result = run_online(
        TwoNodes(), fork_trace(), EventHeft(), clock=FREE, budget=Budget(placements=2)
    )
    assert result.passes[0]["outcome"] == PassOutcome.OVERRUN


class _Recording:
    """Online EFT that keeps what each pass saw as committed, and a searching planner."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.seen: list[dict[int, tuple[int, float, float]]] = []
        self.name = "recording"

    def describe(self) -> dict[str, Any]:
        return {"planner": self.name}

    def plan(self, context: PlanningContext) -> Plan | None:
        self.seen.append({t: (a.mode, a.start, a.end) for t, a in context.state.committed.items()})
        for task in context.tasks:
            assert not context.state.status[task].committed
        plan: Plan | None = self.inner.plan(context)
        return plan


@pytest.mark.parametrize("seed", range(3))
def test_no_committed_reservation_moves_and_every_execution_is_feasible(seed):
    platform, trace = continuum_case(seed, applications=8)
    problem = online_problem(platform, trace)
    planner = _Recording(WarmRestart("tabu-search", reuse=True))
    result = run_online(
        platform, trace, planner, clock=PlanningClock(rate=5e4), budget=Budget(placements=3000)
    )
    assert check_run(problem, trace, result) == ()
    assert result.summary["unfinished_tasks"] == 0
    starts = {}
    for task_id, mode, start, end, outcome in result.attempts:
        starts[(problem.task_index[task_id], start)] = (mode, end, outcome)
    for seen in planner.seen:
        for task, (mode, start, end) in seen.items():
            final_mode, final_end, outcome = starts[(task, start)]
            assert final_mode == mode
            assert final_end == end or (outcome == "lost" and final_end <= end)


def test_a_failure_loses_running_work_and_the_node_takes_nothing_until_repaired():
    platform, trace = continuum_case(11, applications=10)
    result = run_online(platform, trace, OnlineEft(), clock=PlanningClock(rate=1e4))
    problem = online_problem(platform, trace)
    assert check_run(problem, trace, result) == ()
    lost = [row for row in result.attempts if row[4] == "lost"]
    assert lost, "the case must lose some work"
    assert result.summary["lost_work"] == pytest.approx(sum(r[3] - r[2] for r in lost))
    for task_id, *_ in lost:
        finished = [r for r in result.attempts if r[0] == task_id and r[4] == "finished"]
        assert len(finished) == 1


def test_the_counted_clock_reproduces_a_run_exactly():
    platform, trace = continuum_case(2)
    planner = WarmRestart("simulated-annealing")
    kwargs: dict[str, Any] = {
        "clock": PlanningClock(rate=3e4),
        "budget": Budget(placements=600),
        "seed": 7,
    }
    first = run_online(platform, trace, planner, **kwargs)
    second = run_online(platform, trace, planner, **kwargs)
    third = run_online(platform, trace, planner, **{**kwargs, "seed": 8})
    for result in (first, second, third):
        for row in result.passes:
            row["wall"] = 0.0
    assert first == second
    assert third.attempts != first.attempts or third.passes != first.passes


class _Contexts:
    """Online EFT that keeps the context of every pass."""

    name = "contexts"

    def __init__(self) -> None:
        self.kept: list[PlanningContext] = []

    def describe(self) -> dict[str, Any]:
        return {"planner": self.name}

    def plan(self, context: PlanningContext) -> Plan | None:
        self.kept.append(context)
        return context.seed_plan()[0]


def test_every_pass_draws_from_its_own_seed():
    planner = _Contexts()
    run_online(TwoNodes(), fork_trace(), planner, clock=FREE, seed=7)
    assert [context.seed for context in planner.kept] == [
        derive_seed(7, "online-pass", k) for k in range(3)
    ]


def test_a_pass_that_exceeds_its_budget_is_discarded():
    result = run_online(
        TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW, budget=Budget(placements=2)
    )
    # Pass 0 needs 6 placements and would hold the scheduler for the 2 it is
    # allowed, from 2 to 4 after answering a, but the failure at 3 interrupts it.
    # Pass 1 needs 3: it holds the scheduler from 4, after answering a again,
    # to 6, and adopts nothing. Pass 2 needs 2 and is adopted.
    outcomes = [(p["outcome"], p["charged"], p["ended"]) for p in result.passes]
    assert outcomes == [("interrupted", 2.0, 3.0), ("overrun", 2.0, 6.0), ("adopted", 2.0, 12.0)]
    # Pass 0 exceeded its budget too, and its row says so beside its outcome.
    assert [p["over_budget"] for p in result.passes] == [True, True, False]
    assert result.summary["over_budget"] == 2
    assert result.summary["overrun"] == 1
    # A seconds budget: the work-based clock stops each pass at the 2 placements
    # its 2 seconds buy, the charge is the budget's seconds, and pass 0 stays
    # marked as over budget when the failure interrupts it.
    seconds = run_online(
        TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW, budget=Budget(seconds=2.0)
    )
    rows = [(p["outcome"], p["charged"], p["over_budget"]) for p in seconds.passes]
    assert rows == [("interrupted", 2.0, True), ("overrun", 2.0, True), ("adopted", 2.0, False)]
    assert seconds.summary["over_budget"] == 2
    assert seconds.summary["overrun"] == 1
    measured = run_online(
        TwoNodes(),
        fork_trace(),
        OnlineEft(),
        clock=PlanningClock("measured", rate=1.0),
        budget=Budget(seconds=0.0),
    )
    assert {p["outcome"] for p in measured.passes} <= {"overrun", "adopted"}
    # A zero-second budget overruns every pass that measures any time at all.
    assert any(row["over_budget"] for row in measured.passes)
    assert measured.summary["over_budget"] == sum(row["over_budget"] for row in measured.passes)
    for row in measured.passes:
        assert row["over_budget"] is (row["outcome"] == "overrun")
        if row["over_budget"]:
            # Charged the budget's seconds, its measured wall kept beside them.
            assert row["charged"] == 0.0
            assert row["wall"] > row["charged"]
    assert check_run(online_problem(TwoNodes(), fork_trace()), fork_trace(), measured) == ()


def test_the_residual_problem_by_hand():
    # a ran on n1 in [0, 2) and b runs there in [2, 5). At 3 n2 fails, and c is left, on n1 alone.
    planner = _Contexts()
    trace = Trace.of([Arrival(0.0, fork()), Failure(3.0, "n2")])
    run_online(TwoNodes(), trace, planner, clock=FREE)
    residual = planner.kept[1].residual()
    rows = {
        task.id: (task.release, task.deadline, [(m.duration, dict(m.demands)) for m in task.modes])
        for task in residual.problem.tasks
    }
    assert rows == {
        "a": (2.0, None, [(0.0, {})]),
        "b": (3.0, 5.0, [(2.0, {"n1": 1.0})]),
        "c": (3.0, None, [(1.0, {"n1": 1.0})]),
    }
    assert [(d.before, d.after) for d in residual.problem.dependencies] == [("a", "c")]
    assert residual.planned == {2}
    without = planner.kept[1].residual(deadlines=False)
    assert all(task.deadline is None for task in without.problem.tasks)


def test_an_invalid_plan_is_refused():
    class Bad:
        name = "bad"

        def describe(self) -> dict[str, Any]:
            return {"planner": self.name}

        def plan(self, context: PlanningContext) -> Plan | None:
            return Plan(context.tasks[:1], (0,))

    with pytest.raises(ModelError, match="exactly the tasks"):
        run_online(TwoNodes(), fork_trace(), Bad(), clock=FREE)


def test_a_declined_pass_leaves_the_tasks_to_the_dispatcher():
    class Nothing:
        name = "nothing"

        def describe(self) -> dict[str, Any]:
            return {"planner": self.name}

        def plan(self, context: PlanningContext) -> Plan | None:
            return None

    result = run_online(TwoNodes(), fork_trace(), Nothing(), clock=SLOW)
    alone = run_online(TwoNodes(), fork_trace(), None, clock=SLOW)
    assert {p["outcome"] for p in result.passes} == {PassOutcome.DECLINED.value}
    assert result.attempts == alone.attempts


def test_the_state_a_planner_sees_matches_the_rules():
    seen: list[tuple[float, tuple[TaskStatus, ...], frozenset[str], tuple[int, ...]]] = []

    class Look:
        name = "look"

        def describe(self) -> dict[str, Any]:
            return {"planner": self.name}

        def plan(self, context: PlanningContext) -> Plan | None:
            state = context.state
            seen.append((state.now, state.status, state.down, context.tasks))
            return context.seed_plan()[0]

    run_online(TwoNodes(), fork_trace(), Look(), clock=FREE)
    ready, released, running, finished = (
        TaskStatus.READY,
        TaskStatus.RELEASED,
        TaskStatus.RUNNING,
        TaskStatus.FINISHED,
    )
    assert seen == [
        (0.0, (ready, released, released), frozenset(), (0, 1, 2)),
        (3.0, (finished, ready, ready), frozenset({"n1"}), (1, 2)),
        (10.0, (finished, running, finished), frozenset(), ()),
    ]


@pytest.mark.parametrize(
    ("node", "expected"),
    [
        ("n2", Plan((2, 3), (0, -1))),  # b runs on n1, c keeps n1, and d is new
        ("n1", Plan((1, 2, 3), (-1, -1, -1))),  # b is lost, and b and c had n1
    ],
)
def test_the_previous_plan_keeps_the_nodes_that_are_up(node: str, expected: Plan):
    # The plan at 0 puts a, b and c on n1. At 2.5, a has finished, b runs, and d arrives.
    late = Workflow("v", (Task("d", (Mode(1.0, {"n1": 1.0}), Mode(1.0, {"n2": 1.0}))),))
    trace = Trace.of([Arrival(0.0, fork()), Failure(2.5, node), Arrival(2.5, late)])
    planner = _Contexts()
    run_online(TwoNodes(), trace, planner, clock=FREE)
    assert planner.kept[0].previous is None
    assert planner.kept[1].previous == expected


def test_a_trace_naming_an_unknown_node_is_refused():
    trace = Trace.of([Arrival(0.0, fork()), Failure(1.0, "n9")])
    with pytest.raises(ModelError, match="unknown nodes"):
        run_online(TwoNodes(), trace, None)


@pytest.mark.parametrize(
    ("clock", "budget", "evaluations"),
    [
        (SLOW, Budget(), None),
        (FREE, Budget(seconds=5.0), None),
        (PlanningClock("measured", rate=1.0), Budget(), None),
    ],
)
def test_warm_restart_without_a_bound_on_its_search_is_refused(clock, budget, evaluations):
    planner = WarmRestart("tabu-search", evaluations=evaluations)
    with pytest.raises(ConfigError, match="no bound"):
        run_online(TwoNodes(), fork_trace(), planner, clock=clock, budget=budget)


@pytest.mark.parametrize(("budget", "evaluations"), [(Budget(placements=40), None), (Budget(), 3)])
def test_warm_restart_runs_under_any_one_bound(budget, evaluations):
    planner = WarmRestart("tabu-search", evaluations=evaluations)
    result = run_online(TwoNodes(), fork_trace(), planner, clock=SLOW, budget=budget)
    assert result.summary["unfinished_tasks"] == 0


def test_warm_restart_takes_a_better_plan_of_its_solver():
    # The greedy plan puts the fork on n1 and ends at 6. With b on n2 it ends at 5.
    trace = Trace.of([Arrival(0.0, fork())])
    greedy = run_online(TwoNodes(), trace, OnlineEft(), clock=FREE)
    searched = run_online(
        TwoNodes(), trace, WarmRestart("tabu-search", evaluations=200), clock=FREE
    )
    assert greedy.summary["mean_response"] == 6.0
    assert searched.summary["mean_response"] == 5.0


class _FirstPlan:
    """Puts b on n2 in the first pass and leaves the later ones to a planner that never searches."""

    name = "first-plan"

    def __init__(self, reuse: bool) -> None:
        self.later = WarmRestart("tabu-search", evaluations=0, reuse=reuse)

    def describe(self) -> dict[str, Any]:
        return {"planner": self.name}

    def plan(self, context: PlanningContext) -> Plan | None:
        return Plan((0, 1, 2), (0, 1, 0)) if context.index == 0 else self.later.plan(context)


@pytest.mark.parametrize(("reuse", "finish"), [(True, 5.0), (False, 6.0)])
def test_warm_restart_keeps_the_current_plan_when_it_is_better(reuse: bool, finish: float):
    # At 1 a second workflow of one second arrives on n2, and the greedy plan ends the fork at 6.
    other = Workflow("v", (Task("d", (Mode(1.0, {"n2": 1.0}),)),))
    trace = Trace.of([Arrival(0.0, fork()), Arrival(1.0, other)])
    result = run_online(TwoNodes(), trace, _FirstPlan(reuse), clock=FREE)
    assert result.workflows[0] == ["w", 0.0, finish, finish]


def test_a_plan_first_start_adopts_the_first_pass_before_any_answer():
    # Pass 0 costs 6 placements, 6 seconds, but is adopted at 0 whatever its
    # charge: a starts on n1 at 0, not at 2 after an answer, then b on n1 at 2,
    # lost when n1 fails at 3. Answers start no task before the plan.
    result = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW, start="plan")
    assert _attempts(result)[:2] == [("a", 0, 0.0, 2.0, "finished"), ("b", 0, 2.0, 3.0, "lost")]
    first = result.passes[0]
    assert (first["began"], first["ended"], first["outcome"]) == (0.0, 0.0, "adopted")
    assert (first["placements"], first["charged"]) == (6, 6.0)
    assert all(row[0] != "a" for row in result.answers)
    assert result.config["start"] == "plan"
    assert check_run(online_problem(TwoNodes(), fork_trace()), fork_trace(), result) == ()
    default = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW)
    assert default.config["start"] == "answers"
    assert _attempts(default)[0] == ("a", 0, 2.0, 3.0, "lost")


def test_a_plan_first_start_that_overruns_leaves_the_start_to_the_answers():
    result = run_online(
        TwoNodes(),
        fork_trace(),
        OnlineEft(),
        clock=SLOW,
        budget=Budget(placements=2),
        start="plan",
    )
    assert result.passes[0]["outcome"] == "interrupted"
    assert _attempts(result)[0] == ("a", 0, 2.0, 3.0, "lost")
    with pytest.raises(ModelError, match="start must be"):
        run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW, start="first")  # type: ignore[arg-type]


def test_decode_returns_the_nodes_the_builder_chose_and_records_anytime():
    seen: list[Any] = []

    class Decoding:
        name = "decoding"

        def describe(self) -> dict[str, Any]:
            return {"planner": self.name}

        def plan(self, context: PlanningContext) -> Plan | None:
            seed, estimate = context.seed_plan()
            open_plan = Plan(seed.order, (-1,) * len(seed.order))
            built, built_estimate = context.decode(open_plan)
            seen.append(
                (
                    context.index,
                    context.seed_cost,
                    context.placements,
                    seed,
                    estimate.value,
                    built,
                    built_estimate.value,
                    context.estimate_free(built).value,
                    list(context.anytime),
                )
            )
            return built

    run_online(TwoNodes(), fork_trace(), Decoding(), clock=FREE)
    for _, cost, placements, seed, value, built, built_value, again, anytime in seen:
        # the builder in the seed's order with every node open is the builder pass
        assert placements == 2 * cost
        assert built == seed
        assert all(m >= 0 for m in built.modes)
        assert built_value == value == again
        assert anytime == [(cost, value)]  # the decode equalled the seed: no new best


def test_the_estimate_counts_a_finished_workflow_with_its_realised_response():
    # v runs in [0, 2) and w, which arrives at 3, in [3, 7): responses 2 and 4.
    trace = Trace.of(
        Arrival(at, Workflow(name, (Task(name, (Mode(seconds, {"n1": 1.0}),)),)))
        for name, at, seconds in (("v", 0.0, 2.0), ("w", 3.0, 4.0))
    )
    result = run_online(TwoNodes(), trace, OnlineEft(), clock=FREE)
    assert [row["estimate_after"] for row in result.passes] == [2.0, 3.0]


def test_an_evaluation_that_improves_the_pass_enters_its_anytime_record():
    # At 0 the builder pass puts a, b, c on n1: the fork finishes at 6. With b on
    # n2 [2, 5) and c on n1 [2, 3) it finishes at 5, the pass's new best.
    curves: list[list[tuple[int, float]]] = []

    class Improving:
        name = "improving"

        def describe(self) -> dict[str, Any]:
            return {"planner": self.name}

        def plan(self, context: PlanningContext) -> Plan | None:
            seed, _ = context.seed_plan()
            if context.index > 0:
                return seed
            assert seed.order == (0, 1, 2)
            assert seed.modes == (0, 0, 0)
            better = Plan(seed.order, (0, 1, 0))
            assert context.evaluate(better).value == 5.0
            curves.append(list(context.anytime))
            return better

    run_online(TwoNodes(), fork_trace(), Improving(), clock=FREE)
    assert curves == [[(6, 6.0), (9, 5.0)]]
