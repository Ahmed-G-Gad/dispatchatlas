"""The runner and the store: resumption, retries, settlement, and the readers."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from dispatchatlas.core import ConfigError, SerializationError, check_schedule
from dispatchatlas.experiments import (
    Category,
    SolverSpec,
    experiment_directory,
    plan,
    read_experiment,
    read_failures,
    read_plan,
    read_runs,
    read_sessions,
    run,
)
from dispatchatlas.experiments.records import ErrorKind, SessionStatus
from dispatchatlas.experiments.store import (
    EXPERIMENT_FILE,
    PLAN_FILE,
    RUNS,
    SESSIONS,
    Store,
    failure_path,
    results_config_hash,
    run_path,
)
from tests.experiments.solvers import registry, tiny_experiment
from tests.helpers import chain_problem

REGISTRY = registry()


def _hashes(directory: Path) -> dict[str, str]:
    return {record.run_id: record.result_hash for record in read_runs(directory)}


def _files(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_an_experiment_writes_one_verified_record_per_run(tmp_path: Path) -> None:
    experiment = tiny_experiment()
    summary = run(experiment, tmp_path, registry=REGISTRY)
    assert summary.done
    assert summary.session == 1
    assert (summary.planned, summary.completed, summary.failed) == (10, 10, 0)
    assert summary.directory == experiment_directory(tmp_path, "tiny")

    records = read_runs(summary.directory)
    stored = read_plan(summary.directory)
    assert stored == plan(experiment, registry=REGISTRY)
    assert [record.run_id for record in records] == [item.run_id for item in stored.runs]
    for record, planned in zip(records, stored.runs, strict=True):
        assert record.config_hash == experiment.config_hash
        assert record.seed == planned.seed
        assert record.solver.name == planned.solver
        assert record.provenance.attempt == 1
        assert record.provenance.session == 1
        assert record.provenance.worker == "main"
        assert record.provenance.hard_limit is None
        assert record.provenance.wall_seconds >= 0.0
        assert record.outcome.feasible
        path = run_path(
            summary.directory, planned.solver, planned.problem, planned.replicate, planned.protocol
        )
        assert path.is_file()
        text = path.read_text()
        assert text.endswith("\n")
        assert text.isascii()
        assert json.loads(text)["schema"] == "dispatchatlas.run/1"
    assert read_failures(summary.directory) == ()
    assert read_experiment(summary.directory) == experiment


def test_schedules_are_checked_and_can_be_left_out(tmp_path: Path) -> None:
    from dispatchatlas.benchmarks import generate  # noqa: PLC0415

    with_schedules = read_runs(run(tiny_experiment(), tmp_path / "a", registry=REGISTRY).directory)
    problem = generate("flow-shop", 1, jobs=3, machines=2)
    for record in with_schedules:
        if record.problem.id == problem.id:
            assert record.schedule is not None
            assert check_schedule(problem, record.schedule) == ()
    without = tiny_experiment(record_schedules=False)
    records = read_runs(run(without, tmp_path / "b", registry=REGISTRY).directory)
    assert all(record.schedule is None for record in records)
    assert {r.run_id: r.result_hash for r in records} == {
        r.run_id: r.result_hash for r in with_schedules
    }


def test_resuming_completes_the_experiment_with_the_same_results(tmp_path: Path) -> None:
    experiment = tiny_experiment()
    first = run(experiment, tmp_path / "split", registry=REGISTRY, max_runs=4)
    assert (first.completed, first.pending, first.attempted) == (4, 6, 4)
    second = run(experiment, tmp_path / "split", registry=REGISTRY)
    assert (second.session, second.attempted, second.completed, second.pending) == (2, 6, 10, 0)
    third = run(experiment, tmp_path / "split", registry=REGISTRY)
    assert third.attempted == 0
    assert third.done
    whole = run(experiment, tmp_path / "whole", registry=REGISTRY)
    assert _hashes(second.directory) == _hashes(whole.directory)
    sessions = read_sessions(second.directory)
    assert [session.session for session in sessions] == [1, 2, 3]
    assert all(session.status is SessionStatus.FINISHED for session in sessions)
    assert sessions[0].counts["attempted"] == 4
    assert sessions[1].counts["completed"] == 10


def test_an_interrupted_session_resumes_where_it_stopped(tmp_path: Path) -> None:
    marker = tmp_path / "interrupt-once"
    solvers = (
        SolverSpec("input-order"),
        SolverSpec("test-interrupter", parameters={"marker": str(marker)}),
        SolverSpec("random-search"),
    )
    experiment = tiny_experiment(solvers=solvers)
    with pytest.raises(KeyboardInterrupt):
        run(experiment, tmp_path / "out", registry=REGISTRY)
    directory = experiment_directory(tmp_path / "out", "tiny")
    (session,) = read_sessions(directory)
    assert session.status is SessionStatus.INTERRUPTED
    assert session.finished is not None
    assert session.counts["completed"] == 1
    assert len(read_runs(directory)) == 1
    summary = run(experiment, tmp_path / "out", registry=REGISTRY)
    assert summary.done
    assert summary.completed == len(plan(experiment, registry=REGISTRY).runs)
    assert _hashes(directory) == _hashes(
        run(experiment, tmp_path / "again", registry=REGISTRY).directory
    )


def test_recoverable_failures_are_retried_within_the_budget(tmp_path: Path) -> None:
    marker = tmp_path / "calls"
    marker.mkdir()
    solvers = (SolverSpec("test-flaky", parameters={"marker": str(marker), "failures": 1}),)
    experiment = tiny_experiment(solvers=solvers, replicates=1, retries=1)
    summary = run(experiment, tmp_path / "out", registry=REGISTRY)
    assert (summary.completed, summary.failed, summary.errors, summary.succeeded) == (2, 0, 2, 2)
    failures = read_failures(summary.directory)
    assert [(f.provenance.attempt, f.category) for f in failures] == [
        (1, Category.RECOVERABLE),
        (1, Category.RECOVERABLE),
    ]
    assert failures[0].error.type == "RuntimeError"
    assert failures[0].error.kind is ErrorKind.EXCEPTION
    assert "transient failure 1" in failures[0].error.message
    assert all(record.provenance.attempt == 2 for record in read_runs(summary.directory))
    first = failures[0]
    path = failure_path(
        summary.directory,
        first.solver.name,
        first.problem.id,
        first.replicate,
        first.protocol.name,
        1,
    )
    assert path.is_file()


def test_settled_runs_wait_for_a_larger_retry_budget(tmp_path: Path) -> None:
    marker = tmp_path / "calls"
    marker.mkdir()
    solvers = (SolverSpec("test-flaky", parameters={"marker": str(marker), "failures": 1}),)
    experiment = tiny_experiment(solvers=solvers, replicates=1)
    first = run(experiment, tmp_path / "out", registry=REGISTRY)
    assert (first.completed, first.failed, first.pending) == (0, 2, 0)
    again = run(experiment, tmp_path / "out", registry=REGISTRY)
    assert again.attempted == 0
    assert again.failed == 2
    retried = run(experiment.with_execution(retries=1), tmp_path / "out", registry=REGISTRY)
    assert (retried.attempted, retried.completed, retried.failed) == (2, 2, 0)
    assert all(record.provenance.attempt == 2 for record in read_runs(retried.directory))
    assert all(record.provenance.session == 3 for record in read_runs(retried.directory))


def test_terminal_failures_settle_a_run_at_once(tmp_path: Path) -> None:
    solvers = (SolverSpec("input-order"), SolverSpec("test-refuser"))
    experiment = tiny_experiment(solvers=solvers, retries=3)
    summary = run(experiment, tmp_path, registry=REGISTRY)
    assert (summary.completed, summary.failed, summary.errors) == (2, 2, 2)
    failures = read_failures(summary.directory)
    assert {(f.solver.name, f.provenance.attempt, f.category) for f in failures} == {
        ("test-refuser", 1, Category.TERMINAL)
    }
    assert failures[0].error.type == "dispatchatlas.core.errors.SolverError"
    again = run(experiment, tmp_path, registry=REGISTRY, retry_failed=True)
    assert (again.attempted, again.failed) == (2, 2)
    attempts = sorted(f.provenance.attempt for f in read_failures(summary.directory))
    assert attempts == [1, 1, 2, 2]


def test_another_configuration_is_refused_unless_fresh(tmp_path: Path) -> None:
    experiment = tiny_experiment()
    first = run(experiment, tmp_path, registry=REGISTRY)
    changed = replace(experiment, seed=experiment.seed + 1)
    with pytest.raises(ConfigError, match="another configuration"):
        run(changed, tmp_path, registry=REGISTRY)
    assert _hashes(first.directory)
    fresh = run(changed, tmp_path, registry=REGISTRY, fresh=True)
    assert fresh.session == 1
    assert fresh.done
    assert {record.config_hash for record in read_runs(fresh.directory)} == {changed.config_hash}


@pytest.mark.parametrize("damaged", [None, "{ not json"], ids=["missing", "unreadable"])
def test_the_plan_states_the_configuration_when_the_experiment_file_cannot_be_read(
    damaged: str | None, tmp_path: Path
) -> None:
    experiment = tiny_experiment()
    directory = run(experiment, tmp_path, registry=REGISTRY).directory
    stored = (directory / EXPERIMENT_FILE).read_bytes()
    if damaged is None:
        (directory / EXPERIMENT_FILE).unlink()
    else:
        (directory / EXPERIMENT_FILE).write_text(damaged, encoding="utf-8")
    assert results_config_hash(directory) == experiment.config_hash
    held = _files(directory)
    changed = replace(experiment, seed=experiment.seed + 1)
    with pytest.raises(ConfigError, match="another configuration"):
        run(changed, tmp_path, registry=REGISTRY)
    assert _files(directory) == held
    again = run(experiment, tmp_path, registry=REGISTRY)
    assert (again.attempted, again.completed) == (0, again.planned)
    assert (directory / EXPERIMENT_FILE).read_bytes() == stored


@pytest.mark.parametrize("left", [PLAN_FILE, RUNS, SESSIONS])
def test_results_without_a_readable_configuration_are_refused_unless_fresh(
    left: str, tmp_path: Path
) -> None:
    experiment = tiny_experiment()
    directory = run(experiment, tmp_path, registry=REGISTRY).directory
    (directory / EXPERIMENT_FILE).unlink()
    if left == PLAN_FILE:
        document = json.loads((directory / PLAN_FILE).read_text(encoding="utf-8"))
        del document["config_hash"]
        (directory / PLAN_FILE).write_text(json.dumps(document), encoding="utf-8")
    else:
        (directory / PLAN_FILE).unlink()
    for name in {RUNS, SESSIONS} - {left}:
        shutil.rmtree(directory / name)
    held = _files(directory)
    with pytest.raises(ConfigError, match=r"neither experiment\.json nor plan\.json gives a"):
        run(experiment, tmp_path, registry=REGISTRY)
    assert _files(directory) == held
    fresh = run(experiment, tmp_path, registry=REGISTRY, fresh=True)
    assert (fresh.session, fresh.attempted, fresh.done) == (1, fresh.planned, True)


def test_a_directory_without_results_has_no_configuration(tmp_path: Path) -> None:
    assert results_config_hash(tmp_path / "absent") is None
    experiment = tiny_experiment()
    directory = experiment_directory(tmp_path, experiment.id)
    directory.mkdir()
    (directory / "notes.txt").write_text("no result", encoding="utf-8")
    assert results_config_hash(directory) is None
    assert run(experiment, tmp_path, registry=REGISTRY).done


def test_an_experiment_directory_has_one_runner_at_a_time(tmp_path: Path) -> None:
    experiment = tiny_experiment()
    with (
        Store(experiment_directory(tmp_path, experiment.id)).locked(),
        pytest.raises(ConfigError, match="in use by another experiment runner"),
    ):
        run(experiment, tmp_path, registry=REGISTRY)
    assert run(experiment, tmp_path, registry=REGISTRY).done


def test_invalid_or_foreign_records_are_run_again(tmp_path: Path) -> None:
    experiment = tiny_experiment()
    summary = run(experiment, tmp_path, registry=REGISTRY)
    records = read_runs(summary.directory)
    planned = read_plan(summary.directory).runs

    def path_of(index: int) -> Path:
        item = planned[index]
        return run_path(summary.directory, item.solver, item.problem, item.replicate, item.protocol)

    edited = json.loads(path_of(0).read_text())
    edited["outcome"]["value"] += 1.0
    path_of(0).write_text(json.dumps(edited))
    foreign = json.loads(path_of(1).read_text())
    foreign["run_id"] = "run-ffffffffffffffff"
    path_of(1).write_text(json.dumps(foreign))
    path_of(2).write_text("{ not json")

    with pytest.raises(SerializationError):
        read_runs(summary.directory)
    again = run(experiment, tmp_path, registry=REGISTRY)
    assert again.attempted == 3
    assert [r.result_hash for r in read_runs(summary.directory)] == [r.result_hash for r in records]


def test_moving_instance_files_keeps_the_results(tmp_path: Path) -> None:
    from dispatchatlas.core import save_problem  # noqa: PLC0415
    from dispatchatlas.experiments import FileSource  # noqa: PLC0415

    save_problem(chain_problem(), tmp_path / "old" / "chain.json")
    experiment = replace(
        tiny_experiment(instances=(FileSource(Path("old/chain.json")),)), base=tmp_path
    )
    first = run(experiment, tmp_path / "out", registry=REGISTRY)
    (tmp_path / "old").rename(tmp_path / "new")
    moved = replace(experiment, instances=(FileSource(Path("new/chain.json")),))
    again = run(moved, tmp_path / "out", registry=REGISTRY)
    assert again.attempted == 0
    assert again.completed == first.completed == first.planned


def test_changed_problems_are_rerun(tmp_path: Path) -> None:
    from dispatchatlas.core import save_problem  # noqa: PLC0415
    from dispatchatlas.experiments import FileSource  # noqa: PLC0415

    save_problem(chain_problem(), tmp_path / "chain.json")
    experiment = replace(
        tiny_experiment(instances=(FileSource(Path("chain.json")),)), base=tmp_path
    )
    first = run(experiment, tmp_path / "out", registry=REGISTRY)
    save_problem(
        replace(chain_problem(), objectives=("total_completion_time",)), tmp_path / "chain.json"
    )
    second = run(experiment, tmp_path / "out", registry=REGISTRY)
    assert second.attempted == first.planned
    assert {r.outcome.objective for r in read_runs(second.directory)} == {"total_completion_time"}
