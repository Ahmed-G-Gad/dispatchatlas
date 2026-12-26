"""``dispatchatlas experiment``: validate, estimate, run, check, and replay experiments."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from dispatchatlas.cli._common import (
    PROG,
    CommandError,
    Commands,
    add_command,
    add_group,
    affinity,
    emit_fields,
    emit_json,
    emit_table,
    existing_file,
    non_negative_integer,
    non_negative_number,
    positive_integer,
    positive_number,
    seconds,
    text,
    workers,
)
from dispatchatlas.core.errors import ConfigError
from dispatchatlas.experiments import (
    Caveat,
    CheckReport,
    Compatibility,
    Estimate,
    Experiment,
    ReplayEntry,
    ReplayOutcome,
    ReplayReport,
    RunSummary,
    check_compatibility,
    check_experiment,
    estimate,
    load_experiment,
    plan,
    read_experiment,
    replay,
    run,
)
from dispatchatlas.experiments.checking import SEVERITIES
from dispatchatlas.experiments.config import BACKENDS, CPU_RESERVE
from dispatchatlas.experiments.store import (
    EXPERIMENT_FILE,
    FAILURES,
    experiment_directory,
    results_config_hash,
)

__all__ = ["register"]

_RESUME = "records written so far are kept. Run the same command again to resume"

_SHOWN = 6
"""Names a summary line lists before it abbreviates."""


def register(commands: Commands) -> None:
    """Add the commands of ``experiment``: validate, estimate, run, check, and replay."""
    group = add_group(
        commands,
        "experiment",
        "Validate, estimate, run, check, and replay experiments.",
        "Run experiments described by a TOML or JSON file: every solver on every "
        "problem under every stopping protocol, with seeds shared across solvers, one "
        "record per run, and resumption after an interruption.",
    )
    validate = add_command(
        group,
        "validate",
        _validate,
        "Check an experiment file and plan its runs without running them.",
        description="Read an experiment file strictly, load every problem, check every solver "
        "and parameter, and plan the runs, verifying that the comparison is fair. Nothing "
        "runs.",
        epilog=f"example:\n  {PROG} experiment validate experiment.toml --check-compatibility",
    )
    validate.add_argument("config", metavar="CONFIG", help="experiment file (.toml or .json)")
    validate.add_argument(
        "--check-compatibility",
        action="store_true",
        help="list every problem and solver pair that is excluded, with the features the "
        "solver does not model, and every caveat, even when no pair remains",
    )
    validate.add_argument(
        "--runs",
        action="store_true",
        help="list every planned run with its id, problem, solver, protocol, replicate, and "
        "seed, as 'experiment run' would write them to plan.json. With --json, 'runs' is then "
        "that list in place of its length",
    )
    estimated = add_command(
        group,
        "estimate",
        _estimate,
        "Count an experiment's runs and bound how long they can take.",
        description="Plan an experiment, count its runs, and bound their duration from the "
        "protocols' time limits. With --output, runs already completed there are left out.",
    )
    estimated.add_argument("config", metavar="CONFIG", help="experiment file (.toml or .json)")
    estimated.add_argument(
        "--output", metavar="DIR", help="output directory of earlier runs of the experiment"
    )
    _add_execution(estimated)
    running = add_command(
        group,
        "run",
        _run,
        "Run an experiment, resuming from the records it already has.",
        description="Run every planned run that has no record yet. The records go to "
        "DIR/<experiment id>/. Running the command again resumes the experiment. The exit code "
        "is 1 when runs failed.",
        epilog=f"example:\n  {PROG} experiment run experiment.toml --output results --workers auto",
        interrupted=_RESUME,
    )
    running.add_argument("config", metavar="CONFIG", help="experiment file (.toml or .json)")
    running.add_argument("--output", metavar="DIR", required=True, help="output directory")
    _add_execution(running)
    _add_affinity(running)
    running.add_argument(
        "--fresh",
        action="store_true",
        help="discard every record of the experiment directory first",
    )
    running.add_argument(
        "--retry-failed",
        action="store_true",
        help="give every run that failures settled one more attempt",
    )
    running.add_argument(
        "--max-runs",
        type=non_negative_integer,
        metavar="N",
        help="attempt at most N runs in this session",
    )
    running.add_argument(
        "--deadline-seconds",
        type=positive_number,
        metavar="SECONDS",
        help="start no run that cannot end within SECONDS wall seconds of the session's "
        "start: a run with a time limit (the protocol's or its solver's cap) starts only if "
        "the limit ends before the deadline, a run without one only while the deadline has "
        "not passed. The runs held back stay pending for the next session. The limit alone "
        "is counted, so leave a margin for start-up and overshoot",
    )
    checked = add_command(
        group,
        "check",
        _check,
        "Check an experiment directory before its results are used.",
        description="Read an experiment directory and report what qualifies its results: whether "
        "the stored experiment still matches its config hash, whether the plan is the plan that "
        "experiment gives, whether every planned run has a valid record or failures that settle "
        "it, whether the budgets were kept, and whether the sessions agree on code and "
        "settings. Each finding is blocking, a limitation, or a note. Nothing is written and "
        "nothing runs. The exit code is 0 when no finding is blocking, 1 when a finding is "
        "blocking or the directory cannot be checked, and 2 for a command line that is "
        "not valid.",
        epilog=f"example:\n  {PROG} experiment check results/shop-baselines --replicate-floor 10",
    )
    checked.add_argument(
        "directory", metavar="DIR", help="experiment directory written by 'experiment run'"
    )
    checked.add_argument(
        "--replicate-floor",
        type=positive_integer,
        metavar="N",
        help="report the cells of replicated solvers with fewer than N completed replicates "
        "(default: no floor)",
    )
    checked.add_argument(
        "--overrun-tolerance",
        type=non_negative_number,
        metavar="SHARE",
        help="share of a time limit by which a completed run may pass it without counting as "
        "over (default: the margin of the engine's note on a run)",
    )
    checked.add_argument(
        "--no-compare-plan",
        action="store_true",
        help="do not derive the plan again from the stored experiment, which loads every "
        "problem. The plan file is then compared with the last session's digest only",
    )
    replayed = add_command(
        group,
        "replay",
        _replay,
        "Run completed runs again and check that they reproduce.",
        description="Run the completed runs of an experiment directory again from their "
        "recorded seeds and compare the results with the records. Runs stopped by their "
        "wall-clock limit are skipped, and so are runs of iterative solvers whose parameter "
        "schedule reads the elapsed time. Nothing is written. The exit code is 1 when a run "
        "does not reproduce.",
        epilog=f"example:\n  {PROG} experiment replay results/shop-baselines --backend sequential",
    )
    replayed.add_argument(
        "directory", metavar="DIR", help="experiment directory written by 'experiment run'"
    )
    replayed.add_argument(
        "--run",
        action="append",
        metavar="ID",
        help="replay this run only. Repeat for several (default: every completed run)",
    )
    _add_execution(replayed)
    _add_affinity(replayed)


def _add_execution(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workers",
        type=workers,
        metavar="N",
        help=f"worker processes, or 'auto' for the available processors minus {CPU_RESERVE} "
        "(default: the experiment's setting)",
    )
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        help="run in worker processes, or one at a time in this process "
        "(default: the experiment's setting)",
    )


def _add_affinity(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--affinity",
        type=affinity,
        metavar="WHERE",
        help="processors of the workers: 'inherit' for those of this process, 'pin' for one "
        "of them each, or indices such as 0,2,4 (default: the experiment's setting, and "
        "--backend sequential implies 'inherit')",
    )


# -------------------------------------------------------------------- validate


def _validate(arguments: argparse.Namespace) -> int:
    experiment = load_experiment(existing_file(arguments.config))
    compatibility = check_compatibility(experiment) if arguments.check_compatibility else None
    if compatibility is not None and not arguments.json:
        _print_compatibility(compatibility)
    try:
        planned = plan(experiment)
    except ConfigError:
        if compatibility is not None and arguments.json:
            emit_json({"compatibility": compatibility.to_dict()})
        raise
    document: dict[str, Any] = planned.to_dict()
    if not arguments.runs:
        document["runs"] = len(planned.runs)
    if compatibility is not None:
        document["compatibility"] = compatibility.to_dict()
    if arguments.json:
        emit_json(document)
        return 0
    fairness = document["fairness"]
    emit_fields(
        [
            ("experiment", f"{experiment.id} (config hash {experiment.config_hash[:12]})"),
            ("problems", _counted([item.id for item in planned.problems], "problem")),
            ("solvers", _counted([item.name for item in planned.solvers], "solver")),
            ("protocols", "\n".join(_protocol(item) for item in document["protocols"])),
            ("replicates", _replicates(experiment)),
            ("seeds", _seeds(experiment)),
            ("runs", len(planned.runs)),
            ("excluded", _count(len(planned.exclusions), "problem and solver pair")),
            ("caveats", "\n".join(_caveat(item) for item in planned.caveats) or "none"),
            ("fair", "yes" if fairness["fair"] else "no: " + " / ".join(fairness["issues"])),
            (
                "notes",
                "\n".join([*fairness["notes"], *fairness["conditional_notes"]]) or "none",
            ),
        ]
    )
    if arguments.runs:
        print()
        emit_table(
            ("run", "problem", "solver", "protocol", "replicate", "seed"),
            [
                (run.run_id, run.problem, run.solver, run.protocol, run.replicate, run.seed)
                for run in planned.runs
            ],
        )
    return 0


def _replicates(experiment: Experiment) -> str:
    """Describe how many replicates each kind of solver of an experiment runs."""
    timed = (
        ", and per solver declared deterministic under a time limit"
        if experiment.replicate_timed
        else ""
    )
    own = "".join(
        f"\n{solver.name}: {solver.replicates}"
        for solver in experiment.solvers
        if solver.replicates is not None
    )
    return f"{experiment.replicates} per stochastic solver{timed}{own}"


def _seeds(experiment: Experiment) -> str:
    """Describe what an experiment derives its run seeds from."""
    if experiment.seed_namespace is None:
        return f"derived from seed {experiment.seed}"
    return f"derived from seed {experiment.seed} in namespace {experiment.seed_namespace}"


def _print_compatibility(compatibility: Compatibility) -> None:
    rows: list[tuple[str, object]] = [
        ("excluded", "\n".join(item.reason for item in compatibility.exclusions) or "none"),
        ("caveats", "\n".join(_caveat(item) for item in compatibility.caveats) or "none"),
    ]
    emit_fields(rows)
    print()


def _protocol(document: dict[str, Any]) -> str:
    stop = ", ".join(f"{key}={text(value)}" for key, value in document["stop"].items())
    parities = ", ".join(document["parities"]) or "no parity"
    return f"{document['name']}: {stop} ({parities})"


def _caveat(item: Caveat) -> str:
    return f"{item.solver} on {_count(len(item.problems), 'problem')}: {item.message}"


def _counted(names: Sequence[str], what: str) -> str:
    """Return ``"<n> <what>s: a, b, c, ..."``, naming the first few."""
    shown = ", ".join(names[:_SHOWN]) + (", ..." if len(names) > _SHOWN else "")
    return f"{_count(len(names), what)}: {shown}"


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


# -------------------------------------------------------------------- estimate


def _estimate(arguments: argparse.Namespace) -> int:
    experiment = load_experiment(existing_file(arguments.config))
    result = estimate(
        experiment, root=arguments.output, backend=arguments.backend, workers=arguments.workers
    )
    document = _estimate_document(experiment, result)
    if arguments.json:
        emit_json(document)
        return 0
    emit_fields(
        [
            ("experiment", f"{experiment.id} (config hash {experiment.config_hash[:12]})"),
            (
                "runs",
                f"{result.planned} planned: {result.completed} completed, {result.failed} "
                f"failed, {result.remaining} remaining",
            ),
            (
                "grid",
                f"{_count(result.problems, 'problem')}, {_count(result.solvers, 'solver')}, "
                f"{_count(result.protocols, 'protocol')}, "
                f"{_count(result.exclusions, 'excluded pair')}",
            ),
            ("by protocol", _tally(result.by_protocol)),
            ("by solver", _tally(result.by_solver)),
            ("workers", result.workers),
            ("duration", _duration(result)),
        ]
    )
    return 0


def _estimate_document(experiment: Experiment, result: Estimate) -> dict[str, Any]:
    return {
        "experiment": experiment.id,
        "config_hash": experiment.config_hash,
        "planned": result.planned,
        "completed": result.completed,
        "failed": result.failed,
        "remaining": result.remaining,
        "problems": result.problems,
        "solvers": result.solvers,
        "protocols": result.protocols,
        "exclusions": result.exclusions,
        "by_protocol": dict(result.by_protocol),
        "by_solver": dict(result.by_solver),
        "workers": result.workers,
        "timed": result.timed,
        "untimed": result.untimed,
        "budget_seconds": result.budget_seconds,
        "worst_case_seconds": result.worst_case_seconds,
        "budget_wall_seconds": result.budget_wall_seconds,
        "worst_case_wall_seconds": result.worst_case_wall_seconds,
    }


def _tally(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in counts.items()) or "-"


def _duration(result: Estimate) -> str:
    lines = []
    if result.timed:
        lines.append(
            f"{result.timed} timed runs: {seconds(result.budget_wall_seconds)} of time limits "
            f"on {result.workers} workers, at most {seconds(result.worst_case_wall_seconds)} "
            "with hard limits and retries"
        )
    if result.untimed:
        lines.append(f"{result.untimed} runs without a time limit, whose duration has no bound")
    return "\n".join(lines) or "nothing remains to run"


# ------------------------------------------------------------------------- run


def _run(arguments: argparse.Namespace) -> int:
    experiment = load_experiment(existing_file(arguments.config))
    directory = experiment_directory(arguments.output, experiment.id)
    found = None if arguments.fresh else _results_config_hash(directory)
    if found is not None and found != experiment.config_hash:
        raise CommandError(
            f"{directory} holds results of another configuration of experiment {experiment.id} "
            f"(config hash {found[:12]}, now {experiment.config_hash[:12]})",
            hint="pass --fresh to discard them, or give the experiment another id",
        )
    summary = run(
        experiment,
        arguments.output,
        fresh=arguments.fresh,
        retry_failed=arguments.retry_failed,
        max_runs=arguments.max_runs,
        deadline_seconds=arguments.deadline_seconds,
        backend=arguments.backend,
        workers=arguments.workers,
        affinity=arguments.affinity,
    )
    deadline = arguments.deadline_seconds is not None
    if arguments.json:
        document = _run_document(summary)
        if deadline:
            document["held_back"] = summary.held_back
        emit_json(document)
    else:
        fields: list[tuple[str, object]] = [
            ("experiment", f"{summary.experiment}, session {summary.session}"),
            ("directory", summary.directory),
            (
                "runs",
                f"{summary.planned} planned: {summary.completed} completed, "
                f"{summary.failed} failed, {summary.pending} pending",
            ),
            (
                "session",
                f"{summary.attempted} attempts: {summary.succeeded} succeeded, "
                f"{summary.errors} failed, in {seconds(summary.elapsed)}",
            ),
        ]
        if deadline:
            fields.append(("deadline", f"{summary.held_back} runs held back, which stay pending"))
        emit_fields(fields)
    if summary.failed:
        raise CommandError(
            f"{summary.failed} of {summary.planned} runs failed. Their records are under "
            f"{summary.directory / FAILURES}",
            hint="fix the cause, then run again with --retry-failed",
        )
    return 0


def _results_config_hash(directory: Path) -> str | None:
    """Return the config hash of the results in a directory, with a hint when none can be read."""
    try:
        return results_config_hash(directory)
    except ConfigError as error:
        raise CommandError(
            str(error), hint="pass --fresh to discard them, or choose another output directory"
        ) from error


def _run_document(summary: RunSummary) -> dict[str, Any]:
    return {
        "experiment": summary.experiment,
        "config_hash": summary.config_hash,
        "directory": summary.directory,
        "session": summary.session,
        "planned": summary.planned,
        "completed": summary.completed,
        "failed": summary.failed,
        "pending": summary.pending,
        "attempted": summary.attempted,
        "succeeded": summary.succeeded,
        "errors": summary.errors,
        "elapsed": summary.elapsed,
        "done": summary.done,
    }


# ---------------------------------------------------------------------- replay


def _check(arguments: argparse.Namespace) -> int:
    directory = Path(arguments.directory).resolve()
    if not directory.is_dir():
        raise CommandError(
            f"{directory} is not a directory",
            hint=f"pass the directory that '{PROG} experiment run' reported",
        )
    options: dict[str, Any] = {}
    if arguments.overrun_tolerance is not None:
        options["overrun_tolerance"] = arguments.overrun_tolerance
    report = check_experiment(
        directory,
        replicate_floor=arguments.replicate_floor,
        compare_plan=not arguments.no_compare_plan,
        **options,
    )
    if arguments.json:
        emit_json(report.to_dict())
    else:
        emit_fields(_check_rows(report))
    blocking = len(report.of("blocking"))
    if blocking:
        raise CommandError(
            f"{_count(blocking, 'blocking finding')} in {directory}",
            hint="the results are not ready to be used. A run without a record gets one when "
            f"'{PROG} experiment run' is run again with the same file and output",
        )
    return 0


def _check_rows(report: CheckReport) -> list[tuple[str, object]]:
    """Lay a check report out as labelled values, each finding under its severity."""
    hash_text = "unknown" if report.config_hash is None else report.config_hash[:12]
    summary = ", ".join(
        f"{len(report.of(severity))} blocking"
        if severity == "blocking"
        else _count(len(report.of(severity)), severity)
        for severity in SEVERITIES
    )
    rows: list[tuple[str, object]] = [
        ("experiment", f"{report.experiment or 'unknown'} (config hash {hash_text})"),
        ("runs", _tally(report.counts) if report.counts else "not counted"),
        ("findings", summary),
    ]
    for finding in report.findings:
        under = "" if finding.protocol is None else f" (protocol {finding.protocol})"
        lines = [f"{finding.code}{under}: {finding.message}"]
        lines += [f"- {item}" for item in finding.items[:_SHOWN]]
        if len(finding.items) > _SHOWN:
            lines.append(f"- and {len(finding.items) - _SHOWN} more (--json lists every item)")
        rows.append((finding.severity, "\n".join(lines)))
    return rows


def _replay(arguments: argparse.Namespace) -> int:
    directory = Path(arguments.directory).resolve()
    if not (directory / EXPERIMENT_FILE).is_file():
        raise CommandError(
            f"{directory} is not an experiment directory: it has no {EXPERIMENT_FILE}",
            hint=f"pass the directory that '{PROG} experiment run' reported",
        )
    experiment = read_experiment(directory)
    if experiment.id != directory.name:
        # The id only names the directory, so a moved experiment keeps its config hash.
        experiment = replace(experiment, id=directory.name)
    report = replay(
        experiment,
        directory.parent,
        runs=arguments.run,
        backend=arguments.backend,
        workers=arguments.workers,
        affinity=arguments.affinity,
    )
    if arguments.json:
        emit_json(_replay_document(report))
    else:
        counts = ", ".join(f"{report.count(outcome)} {outcome.value}" for outcome in ReplayOutcome)
        emit_fields(
            [
                ("experiment", f"{report.experiment} (config hash {report.config_hash[:12]})"),
                ("outcomes", counts),
                *(
                    (entry.run_id, _describe(entry))
                    for entry in report.entries
                    if entry.outcome is not ReplayOutcome.MATCH
                ),
            ]
        )
    if not report.ok:
        failing = report.count(ReplayOutcome.MISMATCH) + report.count(ReplayOutcome.FAILED)
        raise CommandError(
            f"{failing} of {len(report.entries)} runs did not reproduce",
            hint="the entries above list the fields that differ",
        )
    return 0


def _describe(entry: ReplayEntry) -> str:
    """Describe an outcome other than a match, one line per differing field."""
    lines = [
        f"{entry.outcome.value}: {entry.solver} on {entry.problem}, protocol {entry.protocol}, "
        f"replicate {entry.replicate}: {entry.detail}"
    ]
    lines += [
        f"{item.field}: recorded {item.recorded}, replayed {item.replayed}"
        for item in entry.differences
    ]
    return "\n".join(lines)


def _replay_document(report: ReplayReport) -> dict[str, Any]:
    return {
        "experiment": report.experiment,
        "config_hash": report.config_hash,
        "ok": report.ok,
        "counts": {outcome.value: report.count(outcome) for outcome in ReplayOutcome},
        "entries": [
            {
                "run_id": entry.run_id,
                "solver": entry.solver,
                "problem": entry.problem,
                "protocol": entry.protocol,
                "replicate": entry.replicate,
                "outcome": entry.outcome.value,
                "detail": entry.detail,
                "differences": [
                    {"field": item.field, "recorded": item.recorded, "replayed": item.replayed}
                    for item in entry.differences
                ],
            }
            for entry in report.entries
        ],
    }
