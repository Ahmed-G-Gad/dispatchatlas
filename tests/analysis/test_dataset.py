"""Reading an experiment directory into a dataset."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from dispatchatlas.analysis.dataset import Run, load_dataset
from dispatchatlas.core import StopReason
from dispatchatlas.core.errors import ConfigError, SerializationError
from dispatchatlas.experiments import read_plan, read_runs
from tests.analysis.analysis_data import experiment_dir, make_dataset

__all__ = ["experiment_dir"]


def test_every_planned_run_appears_in_plan_order(experiment_dir: Path) -> None:
    dataset = load_dataset(experiment_dir)
    plan = read_plan(experiment_dir)
    assert [run.run_id for run in dataset.runs] == [run.run_id for run in plan.runs]
    assert dataset.counts() == {"succeeded": 56, "infeasible": 0, "failed": 0, "missing": 0}
    assert dataset.experiment == "tiny"
    assert dataset.config_hash == plan.config_hash
    assert [entry.name for entry in dataset.solvers] == [
        "input-order",
        "random-search",
        "hc",
        "shortest-processing-time",
    ]
    assert dataset.objectives == ("makespan",)
    records = {record.run_id: record for record in read_runs(experiment_dir)}
    first = dataset.runs[0]
    assert first.record == records[first.run_id]
    assert first.value("makespan") == records[first.run_id].outcome.value
    assert first.points(("makespan",)) == ((first.value("makespan"),),)


def test_cells_hold_the_replicates_of_one_solver_and_problem(experiment_dir: Path) -> None:
    dataset = load_dataset(experiment_dir)
    problem = dataset.problems[0].id
    cell = dataset.cell("hc", problem, "evals")
    assert [run.replicate for run in cell] == [0, 1, 2]
    assert len(dataset.cell("input-order", problem, "evals")) == 1
    assert dataset.cell("hc", "no-such-problem", "evals") == ()


def test_missing_records_are_missing_runs(experiment_dir: Path) -> None:
    dataset = load_dataset(experiment_dir)
    target = dataset.runs[0]
    path = next((experiment_dir / "runs").rglob("*.json"))
    record = load_dataset(experiment_dir)
    assert record.counts()["missing"] == 0
    moved = path.with_suffix(".bak")
    path.rename(moved)
    try:
        counts = load_dataset(experiment_dir).counts()
    finally:
        moved.rename(path)
    assert counts["missing"] == 1
    assert target.status == "succeeded"


def test_selection_keeps_order_and_refuses_unknown_names() -> None:
    dataset = make_dataset({"a": {"p1": [1.0], "p2": [2.0]}, "b": {"p1": [3.0]}})
    selected = dataset.select(solvers=["b"], problems=["p1"])
    assert [run.run_id for run in selected.runs] == ["run-p-b-p1-0"]
    assert [problem.id for problem in selected.problems] == ["p1"]
    with pytest.raises(ConfigError, match="unknown solver 'c'"):
        dataset.select(solvers=["c"])
    with pytest.raises(ConfigError, match="twice"):
        dataset.select(problems=["p1", "p1"])
    with pytest.raises(ConfigError, match="unknown problem"):
        dataset.problem("p9")


def test_statuses_of_synthetic_runs() -> None:
    dataset = make_dataset({"a": {"p1": [1.0, "infeasible", "failed", None]}})
    assert [run.status for run in dataset.runs] == ["succeeded", "infeasible", "failed", "missing"]
    assert [run.points(("makespan",)) for run in dataset.runs] == [((1.0,),), (), (), ()]
    assert dataset.runs[1].value("makespan") == 1e6
    assert dataset.runs[3].objectives == {}


def test_an_unreadable_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(SerializationError, match=r"plan\.json"):
        load_dataset(tmp_path)


def _stopped(item: Run, reason: StopReason, cap: float | None) -> Run:
    """The run as if its solver had stopped for ``reason`` under a cap of ``cap`` seconds."""
    record = item.record
    assert record is not None
    return replace(
        item,
        record=replace(
            record,
            outcome=replace(record.outcome, stop_reason=reason),
            provenance=replace(record.provenance, time_cap=cap),
        ),
    )


def test_a_run_is_censored_when_it_stopped_on_a_time_cap() -> None:
    dataset = make_dataset({"a": {"p1": [1.0, "failed", None]}})
    done, failed, missing = dataset.runs
    assert [done.censored, failed.censored, missing.censored] == [False, False, False]
    assert done.outcome is not None
    assert done.outcome.evaluations == 10
    assert done.outcome.stop_reason is StopReason.EVALUATION_LIMIT
    capped = {
        # The time limit of a protocol is no cap, and a cap that did not stop the run did nothing.
        (None, StopReason.TIME_LIMIT): False,
        (None, StopReason.EVALUATION_LIMIT): False,
        (5.0, StopReason.EVALUATION_LIMIT): False,
        (5.0, StopReason.TARGET_REACHED): False,
        (5.0, StopReason.TIME_LIMIT): True,
    }
    for (cap, reason), censored in capped.items():
        item = _stopped(done, reason, cap)
        assert item.censored is censored
        # A censored run is still a succeeded run, and its stop and evaluations are on record.
        assert item.succeeded
        assert item.outcome is not None
        assert item.outcome.stop_reason is reason
