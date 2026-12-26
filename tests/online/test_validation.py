"""The independent check of an executed online schedule."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

from dispatchatlas.core import Dependency, Mode, Problem, Task
from dispatchatlas.online import (
    Arrival,
    Failure,
    OnlineEft,
    OnlineResult,
    PlanningClock,
    Trace,
    Workflow,
    check_run,
    online_problem,
    run_online,
)
from tests.online.cases import ThreeProcessors, TwoNodes, fork_trace


def _run() -> tuple[Problem, Trace, OnlineResult]:
    trace = fork_trace()
    problem = online_problem(TwoNodes(), trace)
    result = run_online(TwoNodes(), trace, OnlineEft(), clock=PlanningClock(rate=math.inf))
    return problem, trace, result


def _with(result: OnlineResult, attempts: list[list[Any]]) -> OnlineResult:
    return replace(result, attempts=attempts)


def _pair(at: float = 0.0, **changes: Any) -> Trace:
    """a and then b on P1 (2 s) or P2 (4 s), with a failure of each node far apart."""

    def task(name: str, release: float = 0.0) -> Task:
        modes = (Mode(2.0, {"P1": 1.0}, "P1"), Mode(4.0, {"P2": 1.0}, "P2"))
        return Task(name, modes, release=release)

    tasks = (task("a", changes.pop("release", 0.0)), task("b"))
    workflow = Workflow("w", tasks, (Dependency("a", "b", **changes),))
    return Trace.of([Arrival(at, workflow), Failure(20.0, "P1"), Failure(30.0, "P2")])


@pytest.mark.parametrize(
    ("trace", "attempts", "expected"),
    [
        # w arrives at 5, and a starts at 4.
        (_pair(5.0), [["a", 0, 4.0, 6.0, "finished"]], "starts before its workflow arrives"),
        # a may start 3 after the arrival at 5, and starts at 7.
        (_pair(5.0, release=3.0), [["a", 0, 7.0, 9.0, "finished"]], "before its release 8.0"),
        # The data of a reach b on the same node at 2 + 3.
        (
            _pair(lag=3.0),
            [["a", 0, 0.0, 2.0, "finished"], ["b", 0, 4.0, 6.0, "finished"]],
            "arrive at 5.0",
        ),
        # Six units of data take 6 s from P1 to P2.
        (
            _pair(data=6.0),
            [["a", 0, 0.0, 2.0, "finished"], ["b", 1, 7.0, 11.0, "finished"]],
            "arrive at 8.0",
        ),
        # a would end at 12 and cannot be lost at 20.
        (_pair(), [["a", 0, 10.0, 20.0, "lost"]], "lost after its duration was out"),
        # a runs again on P2 before P1 has lost it.
        (
            _pair(),
            [["a", 0, 19.0, 20.0, "lost"], ["a", 1, 19.5, 23.5, "finished"]],
            "overlapping attempts",
        ),
        (_pair(), [["a", 2, 0.0, 2.0, "finished"]], "invalid mode 2"),
        (_pair(), [["z", 0, 0.0, 2.0, "finished"]], "unknown task 'z'"),
    ],
)
def test_the_check_finds_a_broken_rule_of_one_attempt_or_pair(
    trace: Trace, attempts: list[list[Any]], expected: str
):
    problem = online_problem(ThreeProcessors(), trace)
    run = OnlineResult(config={}, seed=0, trace=trace.digest, problem="", attempts=attempts)
    issues = check_run(problem, trace, run)
    assert any(expected in issue for issue in issues), issues


def test_the_check_accepts_the_runs_own_execution():
    problem, trace, result = _run()
    assert check_run(problem, trace, result) == ()


def test_the_check_finds_each_broken_rule():
    problem, trace, result = _run()
    # The run: a n1 [0, 2), b n1 [2, 3) lost, c n2 [3, 8), b n2 [8, 11).
    cases = {
        "before the data": [
            ["a", 0, 0.0, 2.0, "finished"],
            ["b", 0, 2.0, 3.0, "lost"],
            ["c", 1, 1.0, 6.0, "finished"],
            ["b", 1, 8.0, 11.0, "finished"],
        ],
        "while it is down": [
            ["a", 0, 0.0, 2.0, "finished"],
            ["b", 0, 2.0, 3.0, "lost"],
            ["c", 0, 4.0, 5.0, "finished"],
            ["b", 1, 8.0, 11.0, "finished"],
        ],
        "holds 2.0 units": [
            ["a", 0, 0.0, 2.0, "finished"],
            ["b", 0, 2.0, 3.0, "lost"],
            ["c", 1, 3.0, 8.0, "finished"],
            ["b", 1, 7.0, 10.0, "finished"],
        ],
        "none of its resources failed": [
            ["a", 0, 0.0, 2.0, "finished"],
            ["b", 1, 2.0, 3.0, "lost"],
            ["c", 1, 3.0, 8.0, "finished"],
            ["b", 1, 8.0, 11.0, "finished"],
        ],
        "instead of": [
            ["a", 0, 0.0, 2.5, "finished"],
            ["b", 0, 2.5, 3.0, "lost"],
            ["c", 1, 3.0, 8.0, "finished"],
            ["b", 1, 8.0, 11.0, "finished"],
        ],
        "finished twice": [
            ["a", 0, 0.0, 2.0, "finished"],
            ["a", 1, 2.0, 6.0, "finished"],
            ["c", 1, 6.0, 11.0, "finished"],
            ["b", 1, 11.0, 14.0, "finished"],
        ],
        "still running": [
            ["a", 0, 0.0, 2.0, "finished"],
            ["c", 1, 3.0, 8.0, "running"],
        ],
    }
    for expected, attempts in cases.items():
        issues = check_run(problem, trace, _with(result, attempts))
        assert any(expected in issue for issue in issues), (expected, issues)
