"""Fair comparison: the same budget, problems, and seeds for every solver, verified.

Solvers are compared fairly when, under each protocol, every one of them runs
with identical stop criteria on the same problems with the same seeds. The
planner builds runs that way, and :func:`assess` checks it on the finished plan
instead of assuming it, so the claim can also be re-checked from a stored
``plan.json``:

- every protocol bounds the run with a time, evaluation, or iteration limit.
- every run refers to one of the plan's protocols, so all runs under a
  protocol share its stop criteria.
- every solver has its full set of replicates under every protocol on every
  problem it is not excluded from (exclusions are recorded with their reason,
  see :mod:`~dispatchatlas.experiments.compatibility`).
- all runs of one problem and replicate share one seed, so results are paired
  across solvers and protocols.

A protocol's **parities** name the budgets it equalises, read off its stop
criteria: ``equal-wall-clock`` (``time_limit``), ``equal-evaluations``
(``max_evaluations``), ``equal-iterations`` (``max_iterations``), and
``fixed-target`` (``target``). Wall-clock budgets depend on the speed and load
of the machine, and runs they stop cannot be replayed. An iteration means a
different amount of work in different solvers.

The assessment also carries **notes**: facts that break none of these rules
but that a reader of a comparison needs (:func:`notes`). A note never refuses
a plan. Both concern protocols with a time limit:

- solvers whose ``threads`` parameters differ are noted, because equal
  wall-clock budgets then buy unequal processor time. Each solver counts with
  the value its plan entry records, which is the one its instance holds, the
  default included. A solver without such a parameter counts as one thread.
- solvers declared deterministic that run once are noted when the experiment
  has more replicates, because the result of a run that the clock ends
  depends on the speed and load of the machine and one run does not show by
  how much. The experiment key ``replicate_timed`` gives them every replicate,
  and a solver whose entry states its own count is not noted. A stop
  criterion ends the run of an iterative solver, so such a solver is a note.
  A solver that is not iterative ends when its algorithm does: a constructive
  rule never reads the clock, and an exact solver can be ended by its time
  limit. The plan cannot tell the two apart, so such a solver is a
  **conditional note** (:func:`conditional_notes`), which holds only if the
  time limit ends one of its runs.

A plan says what should run. :func:`assess_outcomes` compares the records of
the completed runs with it, protocol by protocol: for which reasons the runs
of the iterative solvers ended, since runs of one protocol that ended for
different reasons did not spend the same budget, which solvers' runs took
more wall time than their time limit allows, and which of the solvers of a
conditional note had a run that the time limit ended. The time limit of a run
is the one of its protocol, or the time cap its record states.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from dispatchatlas.core.errors import ConfigError
from dispatchatlas.core.solver import StopReason
from dispatchatlas.experiments.execution import OVERRUN_MARGIN, overran

if TYPE_CHECKING:
    from dispatchatlas.core.solver import StopCriteria
    from dispatchatlas.experiments.config import Protocol
    from dispatchatlas.experiments.planning import Plan
    from dispatchatlas.experiments.records import RunRecord, SolverEntry

__all__ = [
    "EQUAL_EVALUATIONS",
    "EQUAL_ITERATIONS",
    "EQUAL_WALL_CLOCK",
    "FIXED_TARGET",
    "PARITIES",
    "Fairness",
    "Outcomes",
    "Overrun",
    "ProtocolOutcomes",
    "assess",
    "assess_outcomes",
    "conditional_notes",
    "notes",
    "parities",
]

EQUAL_WALL_CLOCK = "equal-wall-clock"
EQUAL_EVALUATIONS = "equal-evaluations"
EQUAL_ITERATIONS = "equal-iterations"
FIXED_TARGET = "fixed-target"
PARITIES = (EQUAL_WALL_CLOCK, EQUAL_EVALUATIONS, EQUAL_ITERATIONS, FIXED_TARGET)
"""Every parity name, in report order."""

_SHOWN = 3
"""Examples an issue lists before summarising the rest."""


def parities(stop: StopCriteria) -> tuple[str, ...]:
    """Return the parities that stop criteria realise, in :data:`PARITIES` order."""
    found: list[str] = []
    if stop.time_limit is not None:
        found.append(EQUAL_WALL_CLOCK)
    if stop.max_evaluations is not None:
        found.append(EQUAL_EVALUATIONS)
    if stop.max_iterations is not None:
        found.append(EQUAL_ITERATIONS)
    if stop.target is not None:
        found.append(FIXED_TARGET)
    return tuple(found)


@dataclass(frozen=True)
class Fairness:
    """The fair-comparison assessment of a plan.

    Attributes:
        solvers: Names of the solvers compared.
        protocols: Parities of each protocol, by protocol name.
        paired: Whether every problem and replicate has one seed.
        issues: Every violation found. Empty for a fair plan.
        notes: Facts that violate nothing but bear on a comparison. They
            leave a plan fair.
        conditional_notes: Facts that bear on a comparison only if a run
            ends a certain way, which the plan cannot tell
            (:func:`conditional_notes`). They leave a plan fair.
    """

    solvers: tuple[str, ...]
    protocols: Mapping[str, tuple[str, ...]]
    paired: bool
    issues: tuple[str, ...]
    notes: tuple[str, ...] = ()
    conditional_notes: tuple[str, ...] = ()

    @property
    def fair(self) -> bool:
        """Whether no violation was found."""
        return not self.issues

    @property
    def parities(self) -> tuple[str, ...]:
        """Every parity some protocol realises, in :data:`PARITIES` order."""
        found = {parity for items in self.protocols.values() for parity in items}
        return tuple(parity for parity in PARITIES if parity in found)

    def to_dict(self) -> dict[str, Any]:
        """Return the assessment as a JSON-ready dictionary."""
        return {
            "fair": self.fair,
            "solvers": list(self.solvers),
            "protocols": {name: list(items) for name, items in self.protocols.items()},
            "parities": list(self.parities),
            "seeds": "common random numbers per problem and replicate",
            "paired": self.paired,
            "issues": list(self.issues),
            "notes": list(self.notes),
            "conditional_notes": list(self.conditional_notes),
        }


def assess(plan: Plan) -> Fairness:
    """Check that a plan compares its solvers fairly.

    Args:
        plan: A plan, freshly built or read from a store.

    Returns:
        The assessment. Its ``issues`` name every violation, and its
        ``notes`` what else bears on the comparison.
    """
    issues: list[str] = []
    for protocol in plan.protocols:
        if not protocol.stop.bounded:
            issues.append(
                f"protocol {protocol.name!r} sets no time, evaluation, or iteration limit"
            )

    excluded = {(item.problem, item.solver) for item in plan.exclusions}
    expected = {
        (problem.id, solver.name, protocol.name, replicate)
        for problem in plan.problems
        for solver in plan.solvers
        if (problem.id, solver.name) not in excluded
        for protocol in plan.protocols
        for replicate in range(plan.replicates_of(solver, protocol))
    }
    cells = Counter((run.problem, run.solver, run.protocol, run.replicate) for run in plan.runs)
    missing = sorted(expected - set(cells))
    if missing:
        issues.append(_listed("missing runs", missing))
    unexpected = sorted(set(cells) - expected)
    if unexpected:
        issues.append(
            _listed("runs outside the grid of problems, solvers, and protocols", unexpected)
        )
    repeated = sorted(cell for cell, count in cells.items() if count > 1)
    if repeated:
        issues.append(_listed("runs planned twice", repeated))
    identifiers = Counter(run.run_id for run in plan.runs)
    clashes = sorted(identifier for identifier, count in identifiers.items() if count > 1)
    if clashes:
        issues.append(_listed("run ids used twice", clashes))

    seeds: dict[tuple[str, int], set[int]] = {}
    for run in plan.runs:
        seeds.setdefault((run.problem, run.replicate), set()).add(run.seed)
    unpaired = sorted(key for key, values in seeds.items() if len(values) > 1)
    if unpaired:
        issues.append(_listed("problems and replicates with several seeds", unpaired))

    return Fairness(
        solvers=tuple(solver.name for solver in plan.solvers),
        protocols={protocol.name: parities(protocol.stop) for protocol in plan.protocols},
        paired=not unpaired,
        issues=tuple(issues),
        notes=tuple(note for protocol in plan.protocols for note in notes(plan, protocol)),
        conditional_notes=tuple(
            note for protocol in plan.protocols for note in conditional_notes(plan, protocol)
        ),
    )


def notes(
    plan: Plan, protocol: Protocol, solvers: Collection[str] | None = None
) -> tuple[str, ...]:
    """Return what bears on a comparison under one protocol without breaking a rule.

    Args:
        plan: The plan.
        protocol: One of its protocols.
        solvers: Names of the solvers compared. ``None`` compares every
            solver of the plan.

    Returns:
        One sentence, without its capital and full stop, for each fact: the
        compared solvers' thread counts differ under a time limit, and
        iterative solvers declared deterministic run once under a time limit
        although the experiment has more replicates. Empty for a protocol
        without a time limit.
    """
    if protocol.stop.time_limit is None:
        return ()
    compared = [solver for solver in plan.solvers if solvers is None or solver.name in solvers]
    found: list[str] = []
    threads = {solver.name: solver.threads or 1 for solver in compared}
    if len(set(threads.values())) > 1:
        counts = ", ".join(f"{name}: {count}" for name, count in threads.items())
        found.append(
            f"protocol {protocol.name!r} sets a time limit and compares solvers whose thread "
            f"counts differ ({counts}), so its equal wall-clock budgets are unequal processor "
            "budgets"
        )
    single = [solver.name for solver in _unreplicated(plan, protocol, solvers) if solver.iterative]
    if single:
        found.append(
            f"protocol {protocol.name!r} sets a time limit and gives one run per problem to "
            f"the iterative solvers declared deterministic ({', '.join(single)}): a run that "
            "the time limit ends depends on the speed and load of the machine, and one run "
            "does not show by how much. Setting replicate_timed = true gives them every "
            "replicate"
        )
    return tuple(found)


def conditional_notes(
    plan: Plan, protocol: Protocol, solvers: Collection[str] | None = None
) -> tuple[str, ...]:
    """Return what bears on a comparison under one protocol only if a run ends a certain way.

    A solver declared deterministic that is not iterative ends when its
    algorithm does. A constructive rule never reads the clock, and an exact
    solver can be ended by its time limit. The plan cannot tell the two
    apart, so what it says about them holds only for a run that the time
    limit ends. :func:`assess_outcomes` finds those runs among the records.

    Args:
        plan: The plan.
        protocol: One of its protocols.
        solvers: Names of the solvers compared. ``None`` compares every
            solver of the plan.

    Returns:
        One sentence, without its capital and full stop: solvers declared
        deterministic that are not iterative run once under a time limit
        although the experiment has more replicates. Empty when there is none,
        and for a protocol without a time limit.
    """
    single = [
        solver.name for solver in _unreplicated(plan, protocol, solvers) if not solver.iterative
    ]
    if not single:
        return ()
    return (
        f"protocol {protocol.name!r} sets a time limit and gives one run per problem to the "
        f"solvers declared deterministic that are not iterative ({', '.join(single)}): the "
        "result of such a run depends on the speed and load of the machine only if the time "
        "limit ends it, as it can end the run of an exact solver, and one run does not show by "
        "how much. Setting replicate_timed = true gives them every replicate",
    )


@dataclass(frozen=True)
class Overrun:
    """The completed runs of one solver against their time limits.

    The time limit of a run is the time cap its record states, and without
    one the time limit of its protocol.

    Attributes:
        runs: Completed runs of the solver under the protocol.
        over: How many of them took more wall time than their time limit with
            the tolerance allows, by the rule of
            :func:`~dispatchatlas.experiments.execution.overran`.
        worst: The largest ratio of wall time to time limit among those.
    """

    runs: int
    over: int
    worst: float


@dataclass(frozen=True)
class ProtocolOutcomes:
    """How the completed runs of one protocol ended.

    Attributes:
        protocol: Name of the protocol.
        stop_reasons: For each iterative solver with a completed run, in plan
            order, how many of its runs ended for each stop reason. Solvers
            that are not iterative end when their algorithm does and are
            left out.
        overruns: For each solver with a completed run over its time limit,
            in plan order, the count and extent. Empty for a protocol
            without a time limit whose runs state no time cap.
        unreplicated: For each solver declared deterministic that is not
            iterative, runs once per problem under the protocol's time limit
            although the experiment has more replicates, and has a completed
            run that the time limit ended, in plan order, how many of its
            runs ended for each stop reason. These are the solvers of the
            plan's conditional note whose condition holds.
    """

    protocol: str
    stop_reasons: Mapping[str, Mapping[str, int]]
    overruns: Mapping[str, Overrun]
    unreplicated: Mapping[str, Mapping[str, int]] = field(default_factory=dict)

    @property
    def divergent(self) -> bool:
        """Whether the runs of the iterative solvers ended for more than one reason.

        Runs that ended for different reasons, such as one at the time limit
        and one for lack of improvement, did not spend the same budget, in
        one solver or across several. A reached target or a proof of
        optimality is a legitimate end, so a divergence qualifies a
        comparison and does not refuse it.
        """
        return len({reason for counts in self.stop_reasons.values() for reason in counts}) > 1

    def to_dict(self) -> dict[str, Any]:
        """Return the outcomes as a JSON-ready dictionary."""
        return {
            "protocol": self.protocol,
            "stop_reasons": {name: dict(counts) for name, counts in self.stop_reasons.items()},
            "divergent": self.divergent,
            "overruns": {
                name: {"runs": item.runs, "over": item.over, "worst": item.worst}
                for name, item in self.overruns.items()
            },
            "unreplicated": {name: dict(counts) for name, counts in self.unreplicated.items()},
        }


@dataclass(frozen=True)
class Outcomes:
    """The outcomes of an experiment's completed runs, compared with its plan.

    Attributes:
        protocols: The outcomes under each protocol, in plan order.
        overrun_tolerance: Share of a time limit by which a run may exceed
            it without counting as over. The clock margin of
            :func:`~dispatchatlas.experiments.execution.overran` applies
            beside it.
        records: How many records counted: those of runs of the plan.
    """

    protocols: tuple[ProtocolOutcomes, ...]
    overrun_tolerance: float
    records: int

    @property
    def divergent(self) -> tuple[str, ...]:
        """Names of the protocols whose stop reasons diverge."""
        return tuple(item.protocol for item in self.protocols if item.divergent)

    def protocol(self, name: str) -> ProtocolOutcomes:
        """Return the outcomes under the protocol with the given name.

        Raises:
            KeyError: If the plan has no such protocol.
        """
        for item in self.protocols:
            if item.protocol == name:
                return item
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        """Return the assessment as a JSON-ready dictionary."""
        return {
            "records": self.records,
            "overrun_tolerance": self.overrun_tolerance,
            "divergent": list(self.divergent),
            "protocols": [item.to_dict() for item in self.protocols],
        }


def assess_outcomes(
    plan: Plan,
    records: Iterable[RunRecord],
    *,
    overrun_tolerance: float = OVERRUN_MARGIN,
) -> Outcomes:
    """Compare the outcomes of an experiment's completed runs with its plan.

    A plan can be fair and its runs still not comparable: under one
    protocol, a solver that stops for lack of improvement spends less than
    the budget another one uses to its time limit, and a solver that honours
    no deadline spends more. Neither shows in the plan.

    Args:
        plan: The plan.
        records: Records of completed runs. A record of a run that is not in
            the plan does not count.
        overrun_tolerance: Share of its time limit by which the wall time of
            a completed run may exceed it without counting as over. The time
            limit is the time cap where the record states one. A run
            counts as over by the rule of the engine's note on it,
            :func:`~dispatchatlas.experiments.execution.overran`, so a wall
            time within the clock margin of the limit never does.

    Returns:
        For each protocol, the stop reasons of the iterative solvers' runs,
        the solvers whose runs took more wall time than their time limit
        allows, and the solvers declared deterministic that run once and
        are not iterative whose runs the time limit ended.

    Raises:
        ConfigError: If ``overrun_tolerance`` is not zero or a positive
            number.
    """
    tolerance = overrun_tolerance
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not tolerance >= 0:
        raise ConfigError(f"overrun_tolerance must be zero or a positive number, got {tolerance!r}")
    reasons: dict[tuple[str, str], Counter[str]] = {}
    walls: dict[tuple[str, str], list[tuple[float, float | None]]] = {}
    counted = 0
    for record in records:
        if not plan.has_run(record.run_id):
            continue
        counted += 1
        run = plan.run(record.run_id)
        cell = (run.protocol, run.solver)
        reasons.setdefault(cell, Counter())[record.outcome.stop_reason.value] += 1
        provenance = record.provenance
        walls.setdefault(cell, []).append((provenance.wall_seconds, provenance.time_cap))
    protocols: list[ProtocolOutcomes] = []
    for protocol in plan.protocols:
        limit = protocol.stop.time_limit
        overruns: dict[str, Overrun] = {}
        for solver in plan.solvers:
            taken = walls.get((protocol.name, solver.name), [])
            # A cap that a record states is the time limit its run received.
            over = [
                wall / allowed
                for wall, cap in taken
                if (allowed := limit if cap is None else cap) is not None
                and overran(wall, allowed, tolerance)
            ]
            if over:
                overruns[solver.name] = Overrun(len(taken), len(over), max(over))
        ended = {
            solver.name: dict(sorted(reasons[protocol.name, solver.name].items()))
            for solver in plan.solvers
            if (protocol.name, solver.name) in reasons
        }
        protocols.append(
            ProtocolOutcomes(
                protocol=protocol.name,
                stop_reasons={
                    solver.name: ended[solver.name]
                    for solver in plan.solvers
                    if solver.iterative and solver.name in ended
                },
                overruns=overruns,
                unreplicated={
                    solver.name: ended[solver.name]
                    for solver in _unreplicated(plan, protocol)
                    if not solver.iterative
                    and StopReason.TIME_LIMIT.value in ended.get(solver.name, {})
                },
            )
        )
    return Outcomes(tuple(protocols), float(tolerance), counted)


def _unreplicated(
    plan: Plan, protocol: Protocol, solvers: Collection[str] | None = None
) -> list[SolverEntry]:
    """Return the solvers declared deterministic that run once under a protocol's time limit.

    They are the solvers, among those named, that are not stochastic, whose
    entries state no replicate count of their own, and that the plan gives
    fewer runs per problem under the protocol than the experiment has
    replicates. Empty for a protocol without a time limit.
    """
    if protocol.stop.time_limit is None:
        return []
    return [
        solver
        for solver in plan.solvers
        if (solvers is None or solver.name in solvers)
        and not solver.stochastic
        and solver.replicates is None
        and plan.replicates_of(solver, protocol) < plan.replicates
    ]


def _listed(what: str, items: list[Any]) -> str:
    shown = ", ".join(str(item) for item in items[:_SHOWN])
    more = f" and {len(items) - _SHOWN} more" if len(items) > _SHOWN else ""
    return f"{len(items)} {what}: {shown}{more}"
