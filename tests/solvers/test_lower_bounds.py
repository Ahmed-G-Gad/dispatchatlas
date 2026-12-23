"""The makespan bounds: hand-computed values, a check over every pair, and validity."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import pytest

from dispatchatlas.benchmarks import generate
from dispatchatlas.core import Dependency, Mode, Problem, Resource, Task
from dispatchatlas.core.errors import ModelError
from dispatchatlas.core.solver import Status, StopCriteria
from dispatchatlas.solvers import default_registry
from dispatchatlas.solvers.lower_bounds import (
    attainable_improvement,
    makespan_bounds,
    platform_throughput,
)

SPEEDS = {"slow": 1.0, "fast": 4.0}
CORES = {"slow": 2.0, "fast": 1.0}
THROUGHPUT = 1.5
"""Two slow cores and a fast one: (2 x 1 + 1 x 4) / 4 cores of the fast speed."""


def _problem(durations: Sequence[float], arcs: Sequence[tuple[int, int]]) -> Problem:
    """Tasks on one slow and one fast node. A duration is that of a fast core."""
    return Problem(
        "bounds",
        tuple(
            Task(
                f"t{i}",
                tuple(
                    Mode(duration * SPEEDS["fast"] / speed, {node: 1.0})
                    for node, speed in SPEEDS.items()
                ),
            )
            for i, duration in enumerate(durations)
        ),
        tuple(Resource(node, capacity=cores) for node, cores in CORES.items()),
        tuple(Dependency(f"t{a}", f"t{b}") for a, b in arcs),
    )


def _chain(start: int, duration: Sequence[float], neighbours: Sequence[Sequence[int]]) -> float:
    """Return the longest chain strictly beyond ``start``, by plain recursion."""
    return max(
        (duration[n] + _chain(n, duration, neighbours) for n in neighbours[start]), default=0.0
    )


def test_the_head_tail_bound_by_hand():
    # A source of 10 s, 4 parallel tasks of 6 s and a sink of 10 s on 2 cores. The source and the
    # sink frame 24 s of work on 2 cores. The critical path is 26, the total work over 2 is 22.
    arcs = [(0, k) for k in range(1, 5)] + [(k, 5) for k in range(1, 5)]
    bounds = makespan_bounds(_problem([10, 6, 6, 6, 6, 10], arcs), 2.0)
    assert (bounds.critical_path, bounds.work, bounds.head_tail) == (26.0, 22.0, 32.0)
    assert bounds.best == 32.0


def test_the_head_tail_bound_is_the_largest_over_every_head_and_tail():
    rng = random.Random(3)
    for _ in range(40):
        n = rng.randint(1, 12)
        arcs = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.3]
        duration = [float(rng.randint(0, 9)) for _ in range(n)]
        before = [[a for a, b in arcs if b == t] for t in range(n)]
        after = [[b for a, b in arcs if a == t] for t in range(n)]
        head = [_chain(t, duration, before) for t in range(n)]
        tail = [_chain(t, duration, after) for t in range(n)]
        expected = max(
            h
            + q
            + sum(d for d, x, y in zip(duration, head, tail, strict=True) if x >= h and y >= q)
            / 2.5
            for h in head
            for q in tail
            if any(x >= h and y >= q for x, y in zip(head, tail, strict=True))
        )
        bounds = makespan_bounds(_problem(duration, arcs), 2.5)
        assert bounds.head_tail == pytest.approx(expected)
        assert bounds.head_tail >= bounds.work - 1e-9


def test_no_optimal_makespan_is_below_the_bounds():
    enumeration = default_registry(plugins=False).create("enumeration")
    rng = random.Random(7)
    met = 0
    for _ in range(20):
        arcs = [(a, b) for a in range(4) for b in range(a + 1, 4) if rng.random() < 0.3]
        problem = _problem([rng.randint(1, 9) for _ in range(4)], arcs)
        result = enumeration.solve(problem, StopCriteria())
        assert result.status is Status.OPTIMAL
        assert result.value is not None
        best = makespan_bounds(problem).best
        assert result.value >= best - 1e-9
        met += result.value <= best + 1e-9
    assert met > 0  # the bounds are attained on some of them


def test_no_schedule_is_below_the_bounds():
    heft = default_registry(plugins=False).create("heft")
    rng = random.Random(5)
    for _ in range(10):
        arcs = [(a, b) for a in range(30) for b in range(a + 1, 30) if rng.random() < 0.08]
        problem = _problem([rng.randint(1, 40) for _ in range(30)], arcs)
        value = heft.solve(problem, StopCriteria()).value
        assert value is not None
        assert value >= makespan_bounds(problem, THROUGHPUT).best - 1e-9


def test_the_throughput_is_the_summed_speed_over_the_fastest():
    assert platform_throughput(_problem([3, 5], [])) == pytest.approx(THROUGHPUT)
    problem = _problem([3, 5], [])
    assert makespan_bounds(problem) == makespan_bounds(problem, platform_throughput(problem))


def test_the_throughput_of_a_generated_platform_covers_its_restricted_tasks():
    # Some tasks may not run in the cloud, so their shortest duration is that of a slower core, and
    # the platform completes such work faster than its speeds over the cloud's speed tell.
    problem = generate("continuum-workflow", seed=2, applications=3, tasks=5)
    speeds = {r.id: float(r.metadata.get("speed", 1.0)) for r in problem.resources}
    used = {r for t in problem.tasks for m in t.modes for r in m.demands}
    summed = sum(r.capacity * speeds[r.id] for r in problem.resources if r.id in used)
    assert platform_throughput(problem) >= summed / max(speeds.values()) * (1 - 1e-6)


def test_the_throughput_holds_where_no_task_may_run_on_the_fastest_node():
    # Two tasks of 4 s run side by side on the two slow cores. The summed speed over the fastest is
    # 1.5 and would claim a bound of 8 / 1.5, above the makespan of 4.
    tasks = tuple(Task(name, (Mode(4.0, {"slow": 1.0}),)) for name in ("a", "b"))
    problem = Problem("slow", tasks, tuple(Resource(n, capacity=c) for n, c in CORES.items()))
    enumeration = default_registry(plugins=False).create("enumeration")
    assert enumeration.solve(problem, StopCriteria()).value == 4.0
    assert makespan_bounds(problem).best == 4.0
    assert makespan_bounds(problem, THROUGHPUT).best > 4.0


def test_the_throughput_counts_the_units_that_a_mode_holds():
    # Work 4 on two of the three cores for 4 s, or on one core of the pool for 8 s.
    task = Task("a", (Mode(4.0, {"m": 2.0}), Mode(8.0, {"pool": 1.0})))
    problem = Problem("units", (task,), (Resource("m", capacity=3.0), Resource("pool")))
    assert platform_throughput(problem) == pytest.approx(3 * 0.5 + 0.5)


def test_the_throughput_refuses_work_that_holds_nothing_and_a_problem_without_work():
    free = Problem("free", (Task("a", (Mode(1.0, {}),)),), (Resource("m"),))
    with pytest.raises(ModelError, match="holds no resource"):
        platform_throughput(free)
    empty = Problem("empty", (Task("a", (Mode(0.0, {"m": 1.0}),)),), (Resource("m"),))
    with pytest.raises(ModelError, match="no task"):
        platform_throughput(empty)


@pytest.mark.parametrize("throughput", [0.0, -1.0, math.inf, math.nan])
def test_the_bounds_refuse_a_bad_throughput(throughput: float):
    with pytest.raises(ModelError, match="throughput"):
        makespan_bounds(_problem([1], []), throughput)


def test_the_bounds_refuse_lags():
    tasks = (Task.on("a", "m", 1.0), Task.on("b", "m", 1.0))
    problem = Problem("lag", tasks, (Resource("m"),), (Dependency("a", "b", lag=1.0),))
    with pytest.raises(ModelError, match="lags"):
        makespan_bounds(problem, 1.0)


def test_the_attainable_improvement_is_in_percent_of_the_value():
    assert attainable_improvement(200.0, 150.0) == 25.0
    assert attainable_improvement(150.0, 150.0) == 0.0
    assert attainable_improvement(100.0, 150.0) == -50.0  # no lower bound on this value
    for value in (0.0, -1.0, math.inf):
        with pytest.raises(ModelError, match="positive"):
            attainable_improvement(value, 1.0)
    for bound in (math.nan, math.inf, -math.inf):
        with pytest.raises(ModelError, match="the bound must be finite"):
            attainable_improvement(1.0, bound)
