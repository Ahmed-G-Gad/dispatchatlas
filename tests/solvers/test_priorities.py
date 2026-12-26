"""Static task priorities against hand-computed values."""

from __future__ import annotations

import math

import pytest

from dispatchatlas.core.model import Dependency, Link, Mode, Network, Problem, Resource, Task
from dispatchatlas.core.solver import StopCriteria
from dispatchatlas.online import Arrival, Trace, online_problem
from dispatchatlas.solvers import default_registry
from dispatchatlas.solvers.priorities import (
    effective_due_dates,
    longest_tails,
    mean_durations,
    min_durations,
    remaining_group_work,
    upward_ranks,
)
from dispatchatlas.solvers.rules import Heft
from tests.helpers import chain_problem, random_problem
from tests.online.cases import ThreeProcessors, topcuoglu_graph

REGISTRY = default_registry(plugins=False)
MACHINES = (Resource("m1"), Resource("m2"))


def test_duration_summaries_over_modes() -> None:
    problem = Problem(
        "durations",
        tasks=(
            Task("a", (Mode(3, {"m1": 1}), Mode(5, {"m2": 1}))),
            Task.on("b", "m1", 2),
            Task("c", (Mode(1, {"m1": 1}), Mode(2, {"m2": 1}), Mode(6, {"m1": 1}))),
        ),
        resources=MACHINES,
    )
    assert min_durations(problem) == [3.0, 2.0, 1.0]
    assert mean_durations(problem) == [4.0, 2.0, 3.0]


def test_effective_due_dates_inherit_the_earliest_due_date_of_the_group() -> None:
    problem = Problem(
        "dues",
        tasks=(
            Task.on("a", "m1", 1, group="j1"),
            Task.on("b", "m1", 1, group="j1", due=8),
            Task.on("c", "m1", 1, group="j1", due=5),
            Task.on("d", "m1", 1),
            Task.on("e", "m1", 1, group="j2"),
            Task.on("f", "m1", 1, due=3),
        ),
        resources=MACHINES,
    )
    assert effective_due_dates(problem) == [5.0, 8.0, 5.0, math.inf, math.inf, 3.0]


def _branching() -> Problem:
    """``a`` (3 or 4) -> ``b`` (2, lag 1) -> ``c`` (4), ``a`` -> ``d`` (1), and ``x`` elsewhere."""
    return Problem(
        "branching",
        tasks=(
            Task("a", (Mode(3, {"m1": 1}), Mode(4, {"m2": 1})), group="j"),
            Task.on("b", "m1", 2, group="j"),
            Task.on("c", "m2", 4, group="j"),
            Task.on("d", "m2", 1, group="k"),
            Task.on("x", "m1", 7),
        ),
        resources=MACHINES,
        dependencies=(Dependency("a", "b", lag=1), Dependency("b", "c"), Dependency("a", "d")),
    )


def test_longest_tails_follow_the_critical_path() -> None:
    # c = 4, b = 2 + 4, d = 1, a = 3 + max(1 + 6, 1). x stands alone.
    assert longest_tails(_branching()) == [10.0, 6.0, 4.0, 1.0, 7.0]
    assert longest_tails(chain_problem()) == [5.0, 2.0, 4.0]


def test_remaining_group_work_sums_the_group_from_the_task_on() -> None:
    # a's group work is a, b, and c. d belongs to another group, and x to none.
    assert remaining_group_work(_branching()) == [9.0, 6.0, 4.0, 1.0, 7.0]


def test_remaining_group_work_follows_dependencies_within_the_group() -> None:
    problem = Problem(
        "detour",
        tasks=(
            Task.on("p", "m1", 1, group="g"),
            Task.on("q", "m1", 2, group="h"),
            Task.on("r", "m1", 4, group="g"),
            Task.on("s", "m1", 8, group="g"),
        ),
        resources=MACHINES,
        dependencies=(Dependency("p", "q"), Dependency("q", "r"), Dependency("p", "s")),
    )
    # r follows p only through q of group h, so it is not part of p's group work.
    assert remaining_group_work(problem) == [9.0, 2.0, 4.0, 8.0]


def test_upward_ranks_by_hand() -> None:
    problem = Problem(
        "heft",
        tasks=(
            Task("a", (Mode(2, {"e1": 1}), Mode(4, {"c1": 1}))),
            Task.on("b", "e1", 1),
            Task("c", (Mode(3, {"c1": 1}), Mode(5, {"e1": 1}))),
        ),
        resources=(Resource("e1", tier="edge"), Resource("c1", tier="cloud")),
        dependencies=(
            Dependency("a", "b", lag=1, data=4),
            Dependency("a", "c", lag=2),
            Dependency("b", "c", data=2),
        ),
        network=Network((Link("edge", "cloud", bandwidth=2, latency=1),)),
    )
    # Mean durations 3, 1, 4. Communication, over pairs on two resources: a -> b
    # is 1 + (1 + 4 / 2), a -> c is the lag 2, and b -> c is 1 + 2 / 2.
    c = 4.0
    b = 1.0 + (2.0 + c)
    a = 3.0 + max(1.0 + 3.0 + b, 2.0 + c)
    assert upward_ranks(problem) == pytest.approx([a, b, c])
    assert upward_ranks(chain_problem()) == [5.0, 2.0, 4.0]


def test_heft_reproduces_the_published_example() -> None:
    # Topcuoglu, Hariri and Wu (2002): the sample graph of Fig. 3, its upward
    # ranks (Table 1), the scheduling order and length 80 (p. 264), and the
    # schedule of Fig. 4a. n3 and n4 tie at 80. The task index puts n3 first,
    # as the paper's order does.
    trace = Trace.of([Arrival(0.0, topcuoglu_graph())])
    problem = online_problem(ThreeProcessors(), trace)
    ranks = upward_ranks(problem)
    printed = [108.0, 77.0, 80.0, 80.0, 69.0, 63.333, 42.667, 35.667, 44.333, 14.667]
    assert ranks == pytest.approx(printed, abs=5e-4)
    order = sorted(range(10), key=lambda task: (-ranks[task], task))
    assert [task + 1 for task in order] == [1, 3, 4, 2, 5, 6, 9, 7, 8, 10]
    schedule = Heft().solve(problem, StopCriteria()).schedule
    assert schedule is not None
    assert {a.task: (a.mode + 1, a.start) for a in schedule.assignments} == {
        "n1": (3, 0.0),
        "n2": (1, 27.0),
        "n3": (3, 9.0),
        "n4": (2, 18.0),
        "n5": (3, 28.0),
        "n6": (2, 26.0),
        "n7": (3, 38.0),
        "n8": (1, 57.0),
        "n9": (2, 56.0),
        "n10": (2, 73.0),
    }
    assert max(a.end for a in schedule.assignments) == 80.0


@pytest.mark.parametrize(
    ("solver_id", "expected"),
    [
        ("input-order", "bcda"),  # releases 1, 0, 0, 0
        ("shortest-processing-time", "cadb"),  # durations 3, 5, 2, 4
        ("longest-processing-time", "bdac"),
        ("earliest-due-date", "cdab"),  # due dates 20, none, 9, 12
        ("least-slack", "dcab"),  # latest starts 17, none, 7, 2
        ("most-work-remaining", "dbac"),  # work left 3, 5, 2, 10, with e in the job of d
        ("longest-remaining-path", "dbac"),  # tails 3, 5, 2, 10
    ],
)
def test_each_rule_takes_the_tasks_in_its_documented_order(solver_id: str, expected: str) -> None:
    problem = Problem(
        "rules",
        tasks=(
            Task.on("a", "m1", 3, release=1, due=20),
            Task.on("b", "m1", 5),
            Task.on("c", "m1", 2, due=9),
            Task.on("d", "m1", 4, due=12, group="job"),
            Task.on("e", "m2", 6, group="job"),
        ),
        resources=MACHINES,
        dependencies=(Dependency("d", "e"),),
    )
    result = REGISTRY.create(solver_id).solve(problem, StopCriteria(max_evaluations=1))
    assert result.schedule is not None
    # The schedule lists its tasks by start time, and e runs on the other machine.
    taken = [item.task for item in result.schedule.assignments if item.task != "e"]
    assert "".join(taken) == expected


@pytest.mark.parametrize("seed", range(10))
def test_upward_ranks_average_over_every_pair_of_locations(seed: int) -> None:
    # The definition, written out: one transfer time per pair of modes.
    problem = random_problem(seed, tasks=14, density=0.3, network=True)
    durations, index = mean_durations(problem), problem.task_index
    expected = [0.0] * problem.size
    for task in reversed(problem.topological_order):
        tails = [0.0]
        for dependency in problem.dependencies:
            if index[dependency.before] != task:
                continue
            after = index[dependency.after]
            times = [
                problem.transfer_time(dependency, source.location, target.location)
                for source in problem.tasks[task].modes
                for target in problem.tasks[after].modes
                if None not in (source.location, target.location)
                and source.location != target.location
            ]
            mean = sum(times) / len(times) if times else 0.0
            tails.append(dependency.lag + mean + expected[after])
        expected[task] = durations[task] + max(tails)
    assert upward_ranks(problem) == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("seed", range(10))
def test_path_priorities_dominate_their_successors(seed: int) -> None:
    problem = random_problem(seed, tasks=14, density=0.3, network=seed % 2 == 0)
    tails, ranks = longest_tails(problem), upward_ranks(problem)
    shortest, mean = min_durations(problem), mean_durations(problem)
    lags = {(d.before, d.after): d.lag for d in problem.dependencies}
    for task, followers in enumerate(problem.successors):
        name = problem.tasks[task].id
        assert tails[task] >= shortest[task]
        assert ranks[task] >= mean[task] - 1e-9
        for following in followers:
            lag = lags[(name, problem.tasks[following].id)]
            assert tails[task] >= shortest[task] + lag + tails[following] - 1e-9
            assert ranks[task] >= mean[task] + lag + ranks[following] - 1e-9
    assert max(tails) <= sum(shortest) + sum(lags.values())
