"""The engine's notes on a run, the clock origin of an attempt, and what replays."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest

from dispatchatlas.core import SerializationError, Solver, StopCriteria, StopReason, problem_digest
from dispatchatlas.core.solver import TracePoint
from dispatchatlas.experiments import (
    Experiment,
    Protocol,
    ReplayOutcome,
    SolverSpec,
    plan,
    read_failures,
    read_runs,
    replay,
    run,
)
from dispatchatlas.experiments.execution import (
    CLOCK_MARGIN_SECONDS,
    OVERRUN_MARGIN,
    Completion,
    Failure,
    Task,
    attempt,
    observe,
)
from dispatchatlas.experiments.records import ErrorKind, ProblemRef, Provenance, RunRecord
from dispatchatlas.solvers import default_registry
from dispatchatlas.solvers.rules import RandomSearch
from tests.experiments.solvers import (
    Phased,
    Scripted,
    SlowSetup,
    Tardy,
    Timeless,
    registry,
    tiny_experiment,
)
from tests.helpers import chain_problem, random_problem

REGISTRY = registry()
EVALUATIONS = StopCriteria(max_evaluations=20)


def _attempt(solver: Solver, stop: StopCriteria = EVALUATIONS) -> Completion:
    problem = chain_problem()
    task = Task("run-0", 1, problem, problem_digest(problem), solver, stop, seed=3)
    result = attempt(task)
    assert isinstance(result, Completion)
    return result


def _noted(notes: tuple[str, ...], start: str) -> bool:
    return any(note.startswith(start) for note in notes)


def test_a_run_inside_its_limits_earns_no_note() -> None:
    assert _attempt(RandomSearch()).notes == ()
    assert _attempt(Scripted(times=(0.0, 0.0), evaluations=(1, 1))).notes == ()


def test_no_built_in_solver_earns_a_note_under_an_evaluation_limit() -> None:
    solvers = default_registry(plugins=False)
    completed = set()
    for info in solvers.infos():
        problem = chain_problem()
        solver = solvers.create(info.id)
        stop = StopCriteria(max_evaluations=30)
        task = Task("run-0", 1, problem, problem_digest(problem), solver, stop, seed=2)
        result = attempt(task)
        # A busy machine may halt the process between the readings of the two clocks. That
        # is rare, and rarer three times in a row. A solver that misreports always does.
        for _ in range(2):
            if isinstance(result, Completion) and _noted(result.notes, "the solver reports"):
                result = attempt(task)
        if isinstance(result, Completion):
            completed.add(info.id)
            assert result.notes == (), info.id
    assert len(completed) >= 60
    # Where a backend is installed, the check covers the solvers that need it.
    backends = {"cp-sat": "ortools", "restricted-neighbourhood-search": "ortools", "milp": "pulp"}
    for solver_id, package in backends.items():
        assert (solver_id in completed) == (find_spec(package) is not None), solver_id


def test_the_milp_solver_times_its_trace_point_with_its_elapsed_time() -> None:
    pytest.importorskip("pulp")
    solver = default_registry(plugins=False).create("milp")
    for _ in range(20):
        completion = _attempt(solver, StopCriteria(time_limit=30.0))
        (point,) = completion.outcome.trace
        assert point.elapsed == completion.outcome.elapsed
        assert not _noted(completion.notes, "the trace")


def test_a_run_beyond_its_time_limit_is_noted_with_its_wall_time() -> None:
    late = _attempt(Tardy(seconds=0.3), StopCriteria(time_limit=0.1))
    assert late.measurement.wall_seconds >= 0.25
    (overrun,) = [note for note in late.notes if note.startswith("the run took")]
    assert "under a time limit of 0.1 s" in overrun
    assert "times the limit" in overrun
    assert late.outcome.stop_reason is StopReason.COMPLETED
    # The same work under a limit it stays inside earns no such note.
    assert not _noted(_attempt(Tardy(seconds=0.3), StopCriteria(time_limit=5.0)).notes, "the run")


def test_an_elapsed_time_the_engine_contradicts_is_noted() -> None:
    # The solver read its clock before 0.3 s of work: it reports less than the engine saw.
    under = _attempt(Tardy(seconds=0.3)).notes
    assert _noted(under, "the solver reports")
    assert "the engine measured" in under[0]
    (over,) = _attempt(Scripted(times=(0.0,), evaluations=(1,), elapsed=30.0)).notes
    assert over.startswith("the solver reports 30 s elapsed, the engine measured")


@pytest.mark.parametrize(
    ("script", "start"),
    [
        ({"times": (-1.0, 0.0), "evaluations": (1, 1)}, "the trace holds a negative time"),
        ({"times": (0.0, -2.0), "evaluations": (1, 1)}, "the times of the trace decrease"),
        ({"times": (0.0, 5.0), "evaluations": (1, 1)}, "the trace holds a time (5.0 s) beyond"),
        ({"times": (0.0, 0.0), "evaluations": (2, 1)}, "the evaluation counts of the trace"),
        (
            {"times": (0.0, 0.0), "evaluations": (1, 1), "last": 123.0},
            "the last value of the trace (123.0) differs from the value of the outcome",
        ),
        ({}, "the solver is iterative and returned a schedule without a trace"),
    ],
)
def test_a_trace_that_cannot_be_drawn_is_noted(script: dict[str, Any], start: str) -> None:
    completion = _attempt(Scripted(**script))
    assert _noted(completion.notes, start)
    # The run is recorded all the same: a note qualifies it, it does not fail it.
    assert completion.outcome.feasible


def test_a_constructive_solver_needs_no_trace() -> None:
    outcome = replace(_attempt(RandomSearch()).outcome, trace=())
    assert observe(outcome, EVALUATIONS, 0.0, iterative=False) == ()
    assert observe(outcome, EVALUATIONS, 0.0, iterative=True) == (
        "the solver is iterative and returned a schedule without a trace",
    )


def test_the_margins_of_the_time_notes() -> None:
    point = TracePoint(0.0, 1, 0, 0.0)
    outcome = replace(_attempt(RandomSearch()).outcome, trace=(), elapsed=1.0)
    outcome = replace(outcome, trace=(replace(point, value=outcome.value or 0.0),))
    stop = StopCriteria(time_limit=1.0)
    assert observe(outcome, stop, 1.0 + OVERRUN_MARGIN, iterative=True) == ()
    assert _noted(observe(outcome, stop, 1.2, iterative=True), "the run took 1.2 s")
    quick = replace(outcome, elapsed=0.0)
    assert observe(quick, EVALUATIONS, CLOCK_MARGIN_SECONDS, iterative=True) == ()
    assert _noted(observe(quick, EVALUATIONS, 0.06, iterative=True), "the solver reports 0 s")
    # A long run may differ by the same share of its wall time.
    assert observe(replace(outcome, elapsed=96.0), EVALUATIONS, 100.0, iterative=True) == ()
    assert observe(replace(outcome, elapsed=94.0), EVALUATIONS, 100.0, iterative=True) != ()
    # Under a short limit the margin in seconds holds, under a long one the share.
    brief = StopCriteria(time_limit=0.05)
    assert not _noted(observe(quick, brief, 0.09, iterative=True), "the run took")
    assert _noted(observe(quick, brief, 0.11, iterative=True), "the run took 0.11 s")
    long = StopCriteria(time_limit=100.0)
    assert not _noted(observe(outcome, long, 104.0, iterative=True), "the run took")
    assert _noted(observe(outcome, long, 106.0, iterative=True), "the run took 106 s")


def test_a_stop_for_the_time_limit_well_before_the_limit_is_noted() -> None:
    point = TracePoint(0.0, 1, 0, 0.0)
    base = _attempt(RandomSearch()).outcome
    outcome = replace(base, trace=(replace(point, value=base.value or 0.0),), elapsed=0.5)
    stop = StopCriteria(time_limit=1.0)
    start = "the solver stopped for its time limit after 0.5 s of wall time, under a time limit"
    timed = replace(outcome, stop_reason=StopReason.TIME_LIMIT)
    assert observe(timed, stop, 0.5, iterative=True) == (f"{start} of 1 s",)
    # Another stop reason ends a run before its limit without contradiction.
    assert observe(outcome, stop, 0.5, iterative=True) == ()
    assert outcome.stop_reason is StopReason.EVALUATION_LIMIT
    # At the limit, within the margins, nothing is noted.
    assert observe(replace(timed, elapsed=0.96), stop, 0.96, iterative=True) == ()
    assert observe(replace(timed, elapsed=1.0), stop, 1.0, iterative=True) == ()
    # A solver that halves its limit for two searches, both counted from the
    # start of the attempt, leaves half of the limit unused.
    phased = _attempt(Phased(own_origin=False), StopCriteria(time_limit=2.0))
    assert _noted(phased.notes, "the solver stopped for its time limit after")
    assert not _noted(
        _attempt(Phased(own_origin=True), StopCriteria(time_limit=0.6)).notes, "the solver stopped"
    )


def test_a_trace_time_a_second_reading_of_the_clock_explains_is_not_noted() -> None:
    point = TracePoint(0.0, 1, 0, 0.0)
    base = _attempt(RandomSearch()).outcome
    after = replace(point, value=base.value or 0.0, elapsed=1.0 + 5e-7)
    outcome = replace(base, trace=(after,), elapsed=1.0)
    assert observe(outcome, EVALUATIONS, 1.0, iterative=True) == ()
    beyond = replace(outcome, trace=(replace(after, elapsed=1.001),))
    assert _noted(observe(beyond, EVALUATIONS, 1.0, iterative=True), "the trace holds a time")


@pytest.mark.parametrize(
    ("where", "message"),
    [
        ("elapsed", "the solver reports an elapsed time of nan s"),
        ("infinite", "the solver reports an elapsed time of inf s"),
        ("time", "point 1 of the trace holds a time of nan s"),
        ("value", "point 0 of the trace holds a value of nan"),
    ],
)
def test_a_time_that_is_not_a_finite_number_fails_the_attempt(where: str, message: str) -> None:
    problem = chain_problem()
    task = Task("run-0", 1, problem, problem_digest(problem), Timeless(where), EVALUATIONS, seed=3)
    failure = attempt(task)
    assert isinstance(failure, Failure)
    assert failure.error.kind is ErrorKind.EXCEPTION
    assert failure.error.type == "dispatchatlas.core.errors.SolverError"
    assert failure.error.message == message
    assert failure.measurement.cpu_seconds is not None


def test_a_run_whose_times_are_not_numbers_fails_and_the_session_continues(tmp_path: Path) -> None:
    experiment = tiny_experiment(
        solvers=(SolverSpec("test-timeless"), SolverSpec("input-order")),
        replicates=1,
    )
    summary = run(experiment, tmp_path, registry=REGISTRY)
    assert (summary.completed, summary.failed, summary.pending) == (2, 2, 0)
    failures = read_failures(summary.directory)
    assert {failure.solver.name for failure in failures} == {"test-timeless"}
    assert all(failure.error.kind is ErrorKind.EXCEPTION for failure in failures)
    assert all("elapsed time of nan s" in failure.error.message for failure in failures)


def test_notes_are_logged_and_stored_in_the_record(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    experiment = tiny_experiment(
        solvers=(SolverSpec("test-tardy", parameters={"seconds": 0.3}), SolverSpec("input-order")),
        protocols=(Protocol("clock", StopCriteria(time_limit=0.1)),),
        replicates=1,
    )
    with caplog.at_level(logging.WARNING, logger="dispatchatlas"):
        summary = run(experiment, tmp_path, registry=REGISTRY)
    records = {record.solver.name: record for record in read_runs(summary.directory)[:2]}
    tardy = records["test-tardy"]
    assert len(tardy.notes) == 2
    assert _noted(tardy.notes, "the run took")
    assert _noted(tardy.notes, "the solver reports")
    prompt = records["input-order"]
    if prompt.provenance.wall_seconds <= CLOCK_MARGIN_SECONDS:  # else the machine was busy
        assert prompt.notes == ()
    assert tardy.verify() == ()
    assert RunRecord.from_dict(tardy.to_dict()) == tardy
    logged = [entry.getMessage() for entry in caplog.records]
    for note in tardy.notes:
        assert any(note in message for message in logged)


def test_the_notes_of_a_record_are_a_list_of_texts() -> None:
    completion = _attempt(RandomSearch())
    document = _document(completion, notes=("the run took 2 s",))
    assert RunRecord.from_dict(document).notes == ("the run took 2 s",)
    document["notes"] = []
    assert RunRecord.from_dict(document).notes == ()
    for malformed in ("a note", [1], [None], None):
        document["notes"] = malformed
        with pytest.raises(SerializationError, match="note"):
            RunRecord.from_dict(document)


def _document(completion: Completion, **changes: Any) -> dict[str, Any]:
    experiment = tiny_experiment(solvers=(SolverSpec("random-search"),), replicates=1)
    return _stored(experiment, completion, **changes).to_dict()


def _stored(experiment: Experiment, completion: Completion, **changes: Any) -> RunRecord:
    planned = plan(experiment, registry=REGISTRY)
    item = planned.runs[0]
    problem = planned.problems[0]
    measured = completion.measurement
    values: dict[str, Any] = {
        "run_id": item.run_id,
        "experiment": planned.experiment,
        "config_hash": planned.config_hash,
        "problem": ProblemRef(problem.id, problem.family, problem.digest),
        "solver": planned.solvers[0],
        "protocol": planned.protocols[0],
        "replicate": item.replicate,
        "seed": item.seed,
        "outcome": completion.outcome,
        "result_hash": completion.result_hash,
        "schedule": completion.schedule,
        "provenance": Provenance(
            1, 1, measured.started, measured.finished, measured.wall_seconds, measured.cpu_seconds
        ),
        "notes": completion.notes,
    }
    values.update(changes)
    record = RunRecord(identity_hash="", **values)
    return replace(record, identity_hash=record.identity_digest())


# ------------------------------------------------------------- clock origin


def test_the_set_up_of_a_solver_counts_in_an_experiment_and_not_outside_one() -> None:
    problem = random_problem(5)
    solver = SlowSetup(setup=1.0)
    stop = StopCriteria(time_limit=1.5)
    # Called on its own, the solver starts its clock after its set-up.
    began = time.perf_counter()
    alone = solver.solve(problem, stop, 3)
    alone_wall = time.perf_counter() - began
    assert alone.stop_reason is StopReason.TIME_LIMIT
    assert 1.5 <= alone.elapsed < 2.5
    assert alone_wall >= 2.5
    # In an attempt the engine's origin holds: the set-up is inside the
    # elapsed time and the limit, so the search stops a second earlier.
    task = Task("run-0", 1, problem, problem_digest(problem), solver, stop, seed=3)
    inside = attempt(task)
    assert isinstance(inside, Completion)
    assert inside.outcome.stop_reason is StopReason.TIME_LIMIT
    assert 1.5 <= inside.outcome.elapsed < 2.5
    assert inside.measurement.wall_seconds < 2.5
    assert inside.outcome.trace[0].elapsed >= 0.95
    assert inside.outcome.evaluations < alone.evaluations
    assert not _noted(inside.notes, "the solver reports")


def test_a_mapping_heuristic_past_a_short_limit_is_flagged() -> None:
    solver = default_registry(plugins=False).create("min-min")
    stop = StopCriteria(time_limit=1e-4)
    # The second problem is for a machine that maps the first one within the margin.
    for tasks in (800, 2400):
        problem = random_problem(7, tasks=tasks, machines=8)
        result = attempt(Task("run-0", 1, problem, problem_digest(problem), solver, stop, seed=1))
        assert isinstance(result, Completion)
        # The heuristic checks no limit: it completes, late, and only the note says so.
        assert result.outcome.stop_reason is StopReason.COMPLETED
        assert result.outcome.evaluations == 1
        wall = result.measurement.wall_seconds
        assert wall > 1e-4 * (1.0 + OVERRUN_MARGIN)
        late = wall - 1e-4 > CLOCK_MARGIN_SECONDS
        assert _noted(result.notes, "the run took") == late
        if late:
            assert "under a time limit of 0.0001 s" in result.notes[0]
            break
    else:
        pytest.fail("min-min mapped 2400 tasks within the margin of the overrun note")


# -------------------------------------------------------------- replayable


def test_a_run_under_a_time_only_protocol_is_not_replayable_whatever_stopped_it() -> None:
    completion = _attempt(RandomSearch(), StopCriteria(time_limit=5.0, patience=3))
    assert completion.outcome.stop_reason is StopReason.STAGNATION
    assert completion.outcome.replayable
    experiment = tiny_experiment(
        solvers=(SolverSpec("random-search"),),
        protocols=(Protocol("clock", StopCriteria(time_limit=5.0, patience=3)),),
        replicates=1,
    )
    stagnated = _stored(experiment, completion)
    assert not stagnated.replayable
    # An evaluation or iteration limit beside the time limit fixes the schedule of the search.
    for bound in ({"max_evaluations": 50}, {"max_iterations": 50}):
        stop = StopCriteria.from_dict({"time_limit": 5.0, "patience": 3, **bound})
        assert replace(stagnated, protocol=Protocol("both", stop)).replayable
        # Unless the schedule follows whichever limit binds, the time limit among them.
        binding = StopCriteria.from_dict({**stop.to_dict(), "schedule": "binding"})
        assert not replace(stagnated, protocol=Protocol("both", binding)).replayable
    counted = StopCriteria(max_evaluations=50, schedule="binding")
    assert replace(stagnated, protocol=Protocol("evals", counted)).replayable
    assert replace(stagnated, protocol=Protocol("evals", EVALUATIONS)).replayable
    # A solver that is not iterative follows no schedule: its completed run reproduces.
    constructive = replace(stagnated.solver, iterative=False)
    assert replace(stagnated, solver=constructive).replayable


def test_replay_skips_the_runs_of_a_time_only_protocol(tmp_path: Path) -> None:
    experiment = tiny_experiment(
        solvers=(SolverSpec("input-order"), SolverSpec("random-search")),
        protocols=(Protocol("clock", StopCriteria(time_limit=5.0, patience=3)),),
        replicates=1,
    )
    summary = run(experiment, tmp_path, registry=REGISTRY)
    reasons = {record.outcome.stop_reason for record in read_runs(summary.directory)}
    assert reasons == {StopReason.COMPLETED, StopReason.STAGNATION}
    report = replay(experiment, tmp_path, registry=REGISTRY)
    outcomes = {(entry.solver, entry.outcome) for entry in report.entries}
    assert outcomes == {
        ("input-order", ReplayOutcome.MATCH),
        ("random-search", ReplayOutcome.SKIPPED),
    }
    skipped = [entry for entry in report.entries if entry.outcome is ReplayOutcome.SKIPPED]
    assert all("only bound of the run's protocol is its time limit" in e.detail for e in skipped)
    assert report.ok
