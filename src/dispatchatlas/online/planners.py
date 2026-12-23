"""Built-in planners: the greedy reference, HEFT, the warm restart of a static solver, a recorder.

- :class:`OnlineEft`: online earliest finish time. At every decision point it
  ranks every task to plan again, in the order the tasks fall due (ties by
  the run's priority, by default HEFT's upward rank), each on the node that
  finishes it earliest given the tasks before it. It is the greedy reference:
  every planner that seeds with it and never searches commits exactly where
  it does, and on a trace of arrivals with free planning it commits every
  task where the dispatcher alone would, at the same time.
- :class:`EventHeft`: HEFT re-run at every decision point. It ranks every
  task to plan by its upward rank, whatever the time it falls due, each on
  the node that finishes it earliest around the committed tasks. It is the
  static list-scheduling reference of the loop: on a single arrival with free
  planning it commits where :class:`~dispatchatlas.solvers.rules.Heft` plans.
- :class:`WarmRestart`: re-runs a registered static solver at every decision
  point under the budget, on the :class:`~dispatchatlas.online.planning.Residual`
  problem, and keeps the current plan unless the solver's plan is strictly
  better. The library's solvers take no initial solution, so the warm start
  is the incumbent the solver must beat: the better of the greedy plan and the
  plan that was current before the event.
- :class:`RecordingPlanner`: plans as the planner it wraps does and keeps
  every plan, which the record of a run does not hold.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from dispatchatlas.core.errors import ConfigError
from dispatchatlas.core.solver import StopCriteria
from dispatchatlas.online.planning import (
    BudgetExhausted,
    Estimate,
    Plan,
    Planner,
    PlanningContext,
)
from dispatchatlas.solvers.registry import default_registry

__all__ = ["EventHeft", "OnlineEft", "RecordingPlanner", "WarmRestart"]


@dataclass(frozen=True)
class OnlineEft:
    """Online earliest finish time: the greedy plan, at every decision point."""

    @property
    def name(self) -> str:
        """``"online-eft"``."""
        return "online-eft"

    def describe(self) -> dict[str, Any]:
        """Return ``{"planner": "online-eft"}``."""
        return {"planner": self.name}

    def plan(self, context: PlanningContext) -> Plan | None:
        """Return the greedy plan."""
        plan, _ = context.seed_plan()
        return plan


@dataclass(frozen=True)
class EventHeft:
    """HEFT re-run on every uncommitted task, at every decision point.

    Tasks are placed by decreasing upward rank (ties by task index), each
    after its predecessors, on the allowed mode that finishes it earliest,
    filling idle gaps between the committed tasks and those placed before it.
    Tasks of different workflows compete by rank alone. Ranks average over all
    the nodes of the platform, up or down
    (:attr:`~dispatchatlas.online.planning.PlanningContext.upward_ranks`). A
    pass costs one placement per allowed mode of each task to plan, as the
    greedy plan does. Under a budget that cannot pay for it, the pass overruns.
    """

    @property
    def name(self) -> str:
        """``"event-heft"``."""
        return "event-heft"

    def describe(self) -> dict[str, Any]:
        """Return ``{"planner": "event-heft"}``."""
        return {"planner": self.name}

    def plan(self, context: PlanningContext) -> Plan | None:
        """Return HEFT's plan of the tasks to plan."""
        ranks = context.upward_ranks
        order = tuple(sorted(context.tasks, key=lambda task: (-ranks[task], task)))
        plan, _ = context.decode(Plan(order, (-1,) * len(order)))
        return plan


@dataclass(frozen=True)
class WarmRestart:
    """Re-run a static solver from the current plan, under the pass's budget.

    A pass computes the greedy plan, then, budget permitting, evaluates the
    plan that was current before the event (repaired: tasks it did not hold,
    or held on a node now down, take their earliest-finishing node), and keeps the
    better as the incumbent. It then runs the solver on the residual problem.
    Each of the solver's evaluations is charged as one decode of the residual
    problem in which every task tries every one of its modes, an upper bound
    on the builder's work. The evaluations it may make are what the budget
    leaves after reserving one evaluation of its result. In ``measured`` mode
    the solver's time limit is the seconds the budget leaves. The solver's
    plan, its tasks ordered by their start in its schedule, replaces the
    incumbent only if its estimate is strictly better. With no budget left
    after the greedy plan the pass returns the greedy plan: seeding without
    searching.

    The search needs a bound: ``evaluations``, a placement cap in the budget
    (a seconds budget implies one in ``counted`` mode at a finite rate), or, in
    ``measured`` mode, a seconds budget. A pass with none raises
    :class:`~dispatchatlas.core.errors.ConfigError` rather than return the
    greedy plan without ever running the solver.

    Attributes:
        solver: Registered id of the static solver.
        parameters: Its parameters.
        patience: Iterations without improvement after which the solver stops,
            for the time-limit-and-stall protocol.
        evaluations: Most evaluations the solver may make in one pass, within
            the budget. 0 never runs it: the pass seeds and never searches.
        reuse: Also evaluate the current plan as a candidate incumbent.
    """

    solver: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    patience: int | None = None
    evaluations: int | None = None
    reuse: bool = True

    def __post_init__(self) -> None:
        if self.patience is not None and self.patience < 1:
            raise ConfigError(f"patience must be at least 1, got {self.patience!r}")
        if self.evaluations is not None and self.evaluations < 0:
            raise ConfigError(f"evaluations must be non-negative, got {self.evaluations!r}")

    @property
    def name(self) -> str:
        """``"warm-restart"``."""
        return "warm-restart"

    def describe(self) -> dict[str, Any]:
        """Return the planner's name, solver, and parameters."""
        return {
            "planner": self.name,
            "solver": self.solver,
            "parameters": dict(self.parameters),
            "patience": self.patience,
            "evaluations": self.evaluations,
            "reuse": self.reuse,
        }

    def plan(self, context: PlanningContext) -> Plan | None:
        """Seed, reuse the current plan, then re-run the solver, and return the best plan."""
        plan, estimate = context.seed_plan()
        if not context.tasks or (self.evaluations == 0 and not self.reuse):
            return plan
        best: tuple[Plan, Estimate] = (plan, estimate)
        previous = context.previous
        if self.reuse and previous is not None and previous != plan:
            remaining = context.remaining
            if remaining is None or context.cost(previous) <= remaining:
                candidate = context.evaluate(previous)
                if candidate.better_than(best[1]):
                    best = (previous, candidate)
        solver = default_registry().create(self.solver, **dict(self.parameters))
        residual = context.residual(deadlines="deadline" in solver.info.supports)
        per_decode = sum(len(task.modes) for task in residual.problem.tasks)
        final = len(context.tasks)
        remaining = context.remaining
        evaluations = self.evaluations
        if remaining is not None:
            affordable = (remaining - final) // max(1, per_decode)
            evaluations = affordable if evaluations is None else min(evaluations, affordable)
        if evaluations is not None and evaluations < 1:
            return best[0]
        seconds = context.remaining_seconds() if context.clock.mode == "measured" else None
        if evaluations is None and seconds is None:
            raise ConfigError(
                f"WarmRestart({self.solver!r}) has no bound on its search: pass "
                "evaluations=..., or a Budget with placements, or with seconds "
                "(the seconds bound a solver only in the measured clock mode, "
                "and the placement cap a seconds budget implies needs a finite rate)"
            )
        stop = StopCriteria(
            time_limit=seconds,
            max_evaluations=evaluations,
            patience=self.patience,
        )
        result = solver.solve(residual.problem, stop, context.seed)
        try:
            context.charge(result.evaluations * per_decode)
        except BudgetExhausted:
            return best[0]
        if result.schedule is None:
            return best[0]
        starts = {item.task: (item.start, item.mode) for item in result.schedule.assignments}
        candidate_plan = residual.plan_from(starts)
        remaining = context.remaining
        if remaining is not None and context.cost(candidate_plan) > remaining:
            return best[0]
        candidate = context.evaluate(candidate_plan)
        if candidate.better_than(best[1]):
            best = (candidate_plan, candidate)
        return best[0]


class RecordingPlanner:
    """Plans as another planner does, and keeps every plan it returns.

    The records of a run hold what each pass cost and what became of it, but not its plan. This
    wrapper keeps the plans for measures that need them, such as
    :func:`~dispatchatlas.online.trace_analysis.failure_hits`. It has the name and the description
    of the planner it wraps, so the records of a run do not change. Use a new one for every run.

    Args:
        inner: The planner that plans.

    Attributes:
        inner: The planner that plans.
        plans: The plan of every pass so far, in pass order. It is ``None`` for a pass that declined
            or that exhausted its budget.
    """

    def __init__(self, inner: Planner) -> None:
        self.inner = inner
        self.plans: list[Plan | None] = []

    @property
    def name(self) -> str:
        """The name of the planner it wraps."""
        return self.inner.name

    def describe(self) -> dict[str, Any]:
        """Return the description of the planner it wraps."""
        return self.inner.describe()

    def plan(self, context: PlanningContext) -> Plan | None:
        """Return the plan of the planner it wraps, and keep it."""
        plan: Plan | None = None
        try:
            plan = self.inner.plan(context)
        finally:
            self.plans.append(plan)
        return plan
