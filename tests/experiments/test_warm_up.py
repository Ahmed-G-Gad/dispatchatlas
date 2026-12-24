"""What a solver does once in a process, and the one instant an attempt counts from."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import ClassVar

import pytest

from dispatchatlas.core import (
    MissingDependencyError,
    Problem,
    Solver,
    SolveResult,
    SolverInfo,
    StopCriteria,
    problem_digest,
)
from dispatchatlas.core.clock import clock_start
from dispatchatlas.experiments import (
    Category,
    FamilySource,
    Protocol,
    SolverSpec,
    read_failures,
    read_runs,
    run,
)
from dispatchatlas.experiments.execution import (
    Completion,
    Failure,
    Task,
    attempt,
    warm_up,
    warm_up_task,
)
from dispatchatlas.experiments.records import ErrorKind
from dispatchatlas.solvers import default_registry
from dispatchatlas.solvers.rules import RandomSearch
from tests.experiments.solvers import ColdStart, Phased, Warmed, registry, tiny_experiment
from tests.helpers import chain_problem, random_problem

REGISTRY = registry()
ROOT = Path(__file__).resolve().parents[2]
ONE_PROBLEM = (FamilySource("flow-shop", (1,), {"jobs": 3, "machines": 2}),)

_FIRST_SOLVES = """
import json
import sys

from dispatchatlas.experiments.execution import warm_up
from dispatchatlas.core import DispatchAtlasError, StopCriteria
from dispatchatlas.solvers import default_registry
from tests.helpers import chain_problem

solvers = default_registry(plugins=False)
late, solved = {}, 0
for info in solvers.infos():
    if info.requires:
        continue
    solver = solvers.create(info.id)
    warm_up(solver)
    before = set(sys.modules)
    try:
        solver.solve(chain_problem(), StopCriteria(max_evaluations=30), 2)
    except DispatchAtlasError:
        continue
    solved += 1
    new = sorted(set(sys.modules) - before)
    if new:
        late[info.id] = new[:5]
print(json.dumps({"late": late, "solved": solved}))
"""


def _task(solver: Solver, stop: StopCriteria) -> Task:
    problem = random_problem(5)
    return Task("run-0", 1, problem, problem_digest(problem), solver, stop, seed=3)


def test_the_warm_up_of_a_solver_is_not_charged_to_its_first_run() -> None:
    stop = StopCriteria(time_limit=1.0)
    solver = Warmed(seconds=2.0, key="first-run")
    began = time.perf_counter()
    first = attempt(_task(solver, stop))
    assert time.perf_counter() - began >= 2.0
    assert isinstance(first, Completion)
    # The two seconds were paid before the clock of the attempt started: a run charged
    # with them would last that long at least, and would evaluate one schedule only.
    assert first.measurement.wall_seconds < 2.0
    assert first.outcome.elapsed < 2.0
    assert first.outcome.trace[0].elapsed < 1.0
    assert first.outcome.evaluations > 1
    # A later run of the process pays nothing and is timed alike.
    later = attempt(_task(solver, stop))
    assert isinstance(later, Completion)
    assert later.outcome.trace[0].elapsed < 1.0


def test_a_first_call_cost_paid_inside_solve_is_charged_to_the_first_run() -> None:
    stop = StopCriteria(time_limit=1.0)
    solver = ColdStart(seconds=2.0, key="charged")
    first = attempt(_task(solver, stop))
    assert isinstance(first, Completion)
    # Without a warm_up method the cost is inside the time limit: no search is left.
    assert first.outcome.evaluations == 1
    assert first.outcome.trace[0].elapsed >= 1.95
    assert any(note.startswith("the run took") for note in first.notes)
    later = attempt(_task(solver, stop))
    assert isinstance(later, Completion)
    assert later.outcome.evaluations > 1


def test_an_attempt_with_an_origin_counts_from_it_and_skips_the_warm_up() -> None:
    stop = StopCriteria(time_limit=3.0)
    solver = Warmed(seconds=0.3, key="origin")
    task = _task(solver, stop)
    assert warm_up_task(task) is None
    origin = time.perf_counter() - 2.0
    result = attempt(task, origin=origin)
    assert isinstance(result, Completion)
    # The two seconds between the origin and the call are inside the wall time and the
    # limit: with a limit counted from the call, both times would be five seconds.
    assert 3.0 <= result.measurement.wall_seconds < 5.0
    assert result.outcome.trace[0].elapsed >= 2.0
    assert 3.0 <= result.outcome.elapsed < 5.0


def test_a_warm_up_that_raises_fails_the_attempt_before_its_solve() -> None:
    task = _task(Warmed(broken=True), StopCriteria(max_evaluations=5))
    workers = []
    for failure in (attempt(task), warm_up_task(task, "worker-1")):
        assert isinstance(failure, Failure)
        assert failure.error.kind is ErrorKind.EXCEPTION
        assert failure.error.message == "the backend cannot be loaded"
        assert failure.category is Category.TERMINAL
        assert failure.solve_started is False
        assert failure.measurement.cpu_seconds is None
        workers.append(failure.measurement.worker)
    assert workers == ["main", "worker-1"]


def test_warming_up_calls_the_hook_of_a_solver_that_has_one() -> None:
    before = time.perf_counter()
    warm_up(RandomSearch())
    warm_up(Warmed(seconds=1.0, key="hook"))
    assert time.perf_counter() - before >= 1.0
    again = time.perf_counter()
    warm_up(Warmed(seconds=1.0, key="hook"))
    assert time.perf_counter() - again < 1.0
    assert "numpy.random" in sys.modules


@pytest.mark.parametrize(
    ("solver_id", "package"),
    [("cp-sat", "ortools"), ("restricted-neighbourhood-search", "ortools"), ("milp", "pulp")],
)
def test_the_solvers_with_a_backend_import_it_when_warmed_up(solver_id: str, package: str) -> None:
    solver = default_registry(plugins=False).create(solver_id)
    if find_spec(package) is None:
        with pytest.raises(MissingDependencyError, match=package):
            warm_up(solver)
    else:
        warm_up(solver)
        assert package in sys.modules


def test_no_built_in_solver_imports_a_module_during_its_first_solve() -> None:
    # A fresh interpreter: in this one, earlier tests have imported everything.
    done = subprocess.run(
        [sys.executable, "-c", _FIRST_SOLVES],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    report = json.loads(done.stdout.strip().splitlines()[-1])
    # A module a solver imports on its first solve is charged to the first run of every
    # process: import it in the solver's module, or in the solver's warm_up method.
    assert report["late"] == {}
    assert report["solved"] >= 60


@pytest.mark.parametrize("late", [0.0, 0.15], ids=["prompt", "late"])
def test_process_workers_warm_up_a_solver_before_the_start_of_its_solve(
    tmp_path: Path, late: float
) -> None:
    limit, paid = 1.0, 2.0
    parameters = {"seconds": paid, "key": "workers", "late": late}
    experiment = tiny_experiment(
        solvers=(SolverSpec("test-warmed", parameters=parameters),),
        protocols=(Protocol("clock", StopCriteria(time_limit=limit)),),
        instances=ONE_PROBLEM,
        replicates=4,
        backend="process",
        workers=2,
    )
    summary = run(experiment, tmp_path, registry=REGISTRY)
    assert read_failures(summary.directory) == ()
    records = read_runs(summary.directory)
    assert len(records) == 4
    # Each of the two workers paid two seconds for its first run, before the instant its
    # hard limit, its wall time, and its solver's clock count from. A run charged
    # with them would last that long at least, and would find its first incumbent
    # after them, and half of them is the margin of a slow machine. The solver that returns
    # late stands for such a machine: its runs pass their limit by more than the
    # engine lets pass without a note, and are charged with no warm-up for it.
    for record in records:
        assert record.provenance.wall_seconds < limit + paid / 2
        assert abs(record.provenance.wall_seconds - record.outcome.elapsed) < paid / 2
        assert record.outcome.trace[0].elapsed < limit
        assert record.outcome.evaluations > 1
        if late:
            assert any(note.startswith("the run took") for note in record.notes)
    # The warm-up is part of what the first run of a worker waited for its solve.
    waited = [record.provenance.waited_seconds or 0.0 for record in records]
    assert max(waited) >= paid


def test_a_warm_up_that_raises_in_a_worker_fails_the_run(tmp_path: Path) -> None:
    experiment = tiny_experiment(
        solvers=(SolverSpec("test-warmed", parameters={"broken": True}),),
        instances=ONE_PROBLEM,
        replicates=1,
        backend="process",
        workers=1,
    )
    summary = run(experiment, tmp_path, registry=REGISTRY)
    assert (summary.completed, summary.failed) == (0, 1)
    (failure,) = read_failures(summary.directory)
    assert failure.error.kind is ErrorKind.EXCEPTION
    assert failure.error.type == "dispatchatlas.core.errors.SolverError"
    assert failure.solve_started is False


@dataclass(frozen=True)
class _Probe:
    """Records where a clock created inside its solve starts."""

    seen: list[float] = field(default_factory=list)
    info: ClassVar[SolverInfo] = RandomSearch.info

    def solve(self, problem: Problem, stop: StopCriteria, seed: int = 0) -> SolveResult:
        self.seen.append(clock_start())
        return RandomSearch().solve(problem, stop, seed)


def test_an_attempt_counts_from_the_instant_the_worker_states_as_its_start() -> None:
    probe = _Probe()
    problem = chain_problem()
    task = Task("r", 1, problem, problem_digest(problem), probe, StopCriteria(max_evaluations=5), 1)
    origin = time.perf_counter() - 1.0
    result = attempt(task, origin=origin)
    assert isinstance(result, Completion)
    assert probe.seen == [origin]
    assert result.measurement.wall_seconds >= 0.95
    assert result.outcome.elapsed >= 0.95


def test_a_solver_that_budgets_phases_gives_each_its_share_inside_an_attempt() -> None:
    stop = StopCriteria(time_limit=2.0)
    own = attempt(_task(Phased(own_origin=True), stop))
    assert isinstance(own, Completion)
    assert int(own.outcome.extras["first"]) > 1
    assert int(own.outcome.extras["second"]) > 1
    assert own.measurement.wall_seconds >= 2.0
    # Without an origin of its own, the second phase counts its half from the
    # start of the attempt: that half is over when the phase begins.
    shared = attempt(_task(Phased(own_origin=False), stop))
    assert isinstance(shared, Completion)
    assert int(shared.outcome.extras["first"]) > 1
    assert int(shared.outcome.extras["second"]) == 1
    assert shared.measurement.wall_seconds < 2.0
