"""Seeded generators of traces: arrivals and node availability.

Poisson arrivals and outages draw from streams derived from the caller's seed with
:func:`~dispatchatlas.core.seeds.derive_seed`, one stream per purpose:
``online-arrivals`` for arrival times, and ``online-availability:<node>`` for
each node's outages. The same seed therefore gives the same arrivals whatever
the availability model, and adding a node leaves the outages of the others
unchanged. Times are rounded to microseconds, so a trace written on one
platform hashes the same on every other.

Arrivals:

- :func:`poisson_arrivals`: exponential gaps at a rate, which
  :func:`rate_for_load` derives from an offered load.
  :func:`poisson_arrivals_at_load` does both.
- :func:`submitted_arrivals`: given submit times, such as those of the
  Alibaba 2018 batch jobs. :func:`times_at_rate` brings such times to a rate
  and :func:`submitted_arrivals_at_load` to an offered load.
- :func:`as_workflow` makes a problem one workflow of a trace.

Availability, :func:`availability_events`: each node alternates between an
up time drawn from a time-to-failure distribution and a down time drawn from
a time-to-repair distribution, an alternating renewal process
(:class:`AlternatingRenewal`). :class:`Exponential`, :class:`Weibull` and
:class:`LogNormal` distributions are provided, and any object with ``sample``
and ``describe`` methods can replace them, so a published availability model
plugs in the same way.

A process that starts with every node up is not in its long-run state: nodes
fail less often at first than later, or more often. The three distributions
are also :class:`StationaryDistribution` objects, which know their mean and
their equilibrium law. :meth:`AlternatingRenewal.stationary_outages` uses both
to start a node in its long-run state. The module
:mod:`dispatchatlas.online.failures` does so for every node of a platform.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

from dispatchatlas.core.errors import ModelError
from dispatchatlas.core.model import Problem, Resource, Scalar
from dispatchatlas.core.seeds import derive_seed
from dispatchatlas.online._common import finite, positive
from dispatchatlas.online.events import (
    SHORTEST_PERIOD,
    TIME_DECIMALS,
    Arrival,
    Event,
    Failure,
    Repair,
    Trace,
    Workflow,
    round_time,
)

__all__ = [
    "TIME_DECIMALS",
    "AlternatingRenewal",
    "Distribution",
    "Exponential",
    "LogNormal",
    "RateAdjustment",
    "StationaryDistribution",
    "Weibull",
    "as_workflow",
    "availability_events",
    "poisson_arrivals",
    "poisson_arrivals_at_load",
    "rate_for_load",
    "submitted_arrivals",
    "submitted_arrivals_at_load",
    "times_at_rate",
    "workflow_work",
]

_LOG_MEAN_LIMIT = 709.0
"""``exp`` of a larger number overflows a float (``log(sys.float_info.max)`` is 709.78)."""


def _round(time: float) -> float:
    return round_time(time)


class Distribution(Protocol):
    """A distribution of positive durations."""

    def sample(self, rng: random.Random) -> float:
        """Draw one duration from ``rng``."""
        ...

    def describe(self) -> dict[str, Scalar]:
        """Return the distribution's name and parameters, for records."""
        ...


@runtime_checkable
class StationaryDistribution(Distribution, Protocol):
    """A distribution whose mean and equilibrium law are known in closed form.

    Consider a process whose periods follow the distribution of ``X`` and that
    has run for a long time. The time left at a given instant in the current
    period follows the equilibrium law of ``X``, also called its stationary
    excess law. Its density at ``x`` is ``P(X > x) / E[X]``, and its mean is
    ``E[X**2] / (2 * E[X])``.
    """

    @property
    def mean(self) -> float:
        """The mean duration."""
        ...

    def sample_equilibrium(self, rng: random.Random) -> float:
        """Draw the time left in the period that is running at a given instant."""
        ...


@dataclass(frozen=True)
class Exponential:
    """Exponential durations with the given mean."""

    mean: float

    def __post_init__(self) -> None:
        positive(self.mean, "exponential mean")

    def sample(self, rng: random.Random) -> float:
        """Draw one duration."""
        return rng.expovariate(1.0 / self.mean)

    def sample_equilibrium(self, rng: random.Random) -> float:
        """Draw the time left in a period that is running.

        The law has no memory, so the time left follows the law itself.
        """
        return self.sample(rng)

    def describe(self) -> dict[str, Scalar]:
        """Return ``{"distribution": "exponential", "mean": ...}``."""
        return {"distribution": "exponential", "mean": self.mean}


@dataclass(frozen=True)
class Weibull:
    """Weibull durations with a shape and a scale.

    The mean is ``scale * Gamma(1 + 1 / shape)``. A shape below 1 gives a
    falling hazard, as measured for the failures of many clusters. A shape of
    1 is the exponential distribution.
    """

    shape: float
    scale: float

    def __post_init__(self) -> None:
        positive(self.shape, "Weibull shape")
        positive(self.scale, "Weibull scale")

    @property
    def mean(self) -> float:
        """The mean duration."""
        return self.scale * math.gamma(1.0 + 1.0 / self.shape)

    def sample(self, rng: random.Random) -> float:
        """Draw one duration."""
        return rng.weibullvariate(self.scale, self.shape)

    def sample_equilibrium(self, rng: random.Random) -> float:
        """Draw the time left in a period that is running.

        The equilibrium density at ``x`` is proportional to
        ``exp(-(x / scale)**shape)``. Then ``(x / scale)**shape`` follows a
        gamma law of shape ``1 / shape`` and scale 1, so the draw is ``scale``
        times a draw of that law raised to the power ``1 / shape``.
        """
        inverse = 1.0 / self.shape
        return self.scale * float(rng.gammavariate(inverse, 1.0) ** inverse)

    def describe(self) -> dict[str, Scalar]:
        """Return ``{"distribution": "weibull", "shape": ..., "scale": ...}``."""
        return {"distribution": "weibull", "shape": self.shape, "scale": self.scale}


@dataclass(frozen=True)
class LogNormal:
    """Log-normal durations, ``exp(mu + sigma * Z)`` for a standard normal ``Z``.

    ``mu`` and ``sigma`` are the mean and standard deviation of the underlying
    normal distribution of the logarithm, the parameterisation of the fits of
    the Failure Trace Archive. ``mu`` may be negative. ``sigma`` must be
    positive, and ``mu + sigma**2 / 2`` must stay below 709, so that the mean,
    ``exp(mu + sigma**2 / 2)``, is a finite float. The distribution is
    heavy-tailed, as measured for the repair times of many clusters.

    Sampling uses ``rng.lognormvariate``, which draws through
    ``rng.normalvariate``, a rejection method, so the number of uniform
    numbers a duration consumes from ``rng`` varies.
    """

    mu: float
    sigma: float

    def __post_init__(self) -> None:
        finite(self.mu, "log-normal mu")
        positive(self.sigma, "log-normal sigma")
        if self.mu + self.sigma**2 / 2.0 >= _LOG_MEAN_LIMIT:
            raise ModelError(
                f"log-normal mu + sigma**2 / 2 must be below {_LOG_MEAN_LIMIT:g} for the "
                f"mean to be finite, got mu={self.mu!r}, sigma={self.sigma!r}"
            )

    @property
    def mean(self) -> float:
        """The mean duration."""
        return math.exp(self.mu + self.sigma**2 / 2.0)

    def sample(self, rng: random.Random) -> float:
        """Draw one duration."""
        return rng.lognormvariate(self.mu, self.sigma)

    def sample_equilibrium(self, rng: random.Random) -> float:
        """Draw the time left in a period that is running.

        A period that is running at a given instant follows the length-biased
        law, which for a log-normal law is the log-normal law of
        ``mu + sigma**2`` and ``sigma``. The instant is uniform within the
        period, so the draw is a uniform fraction of a draw of that law.
        """
        return rng.random() * rng.lognormvariate(self.mu + self.sigma**2, self.sigma)

    def describe(self) -> dict[str, Scalar]:
        """Return ``{"distribution": "lognormal", "mu": ..., "sigma": ...}``."""
        return {"distribution": "lognormal", "mu": self.mu, "sigma": self.sigma}


@dataclass(frozen=True)
class AlternatingRenewal:
    """Up times and down times drawn in turn, each independently.

    Attributes:
        time_to_failure: Distribution of the time from a start or a repair to
            the next failure.
        time_to_repair: Distribution of the time from a failure to its repair.
    """

    time_to_failure: Distribution
    time_to_repair: Distribution

    def outages(
        self, rng: random.Random, horizon: float, start: float = 0.0
    ) -> list[tuple[float, float]]:
        """Return ``(failure, repair)`` times of the outages that begin before ``horizon``.

        The node is up at ``start``. The repair of the last outage is kept even
        when it falls after the horizon, so every failed node comes back.
        """
        outages: list[tuple[float, float]] = []
        time = start
        while True:
            failure = _round(time + self.time_to_failure.sample(rng))
            if failure >= horizon:
                return outages
            repair = _round(failure + self.time_to_repair.sample(rng))
            repair = max(repair, _round(failure + 10.0**-TIME_DECIMALS))
            if outages and failure <= outages[-1][1]:
                failure = _round(outages[-1][1] + 10.0**-TIME_DECIMALS)
                repair = max(repair, _round(failure + 10.0**-TIME_DECIMALS))
            outages.append((failure, repair))
            time = repair

    @property
    def mean_cycle(self) -> float:
        """The mean time from one failure to the next: a mean up time plus a mean down time.

        A node in its long-run state fails ``1 / mean_cycle`` times per unit
        of time.

        Raises:
            ModelError: If a distribution is not a :class:`StationaryDistribution`.
        """
        return _stationary(self.time_to_failure).mean + _stationary(self.time_to_repair).mean

    @property
    def availability(self) -> float:
        """The long-run probability that a node is up: its mean up time over its mean cycle.

        Raises:
            ModelError: If a distribution is not a :class:`StationaryDistribution`.
        """
        return _stationary(self.time_to_failure).mean / self.mean_cycle

    def stationary_outages(
        self, rng: random.Random, horizon: float, *, time_scale: float = 1.0
    ) -> list[tuple[float, float]]:
        """Return the outages of a node that is in its long-run state at time zero.

        The node is up at time zero with the probability :attr:`availability`.
        The time left in the period that is running then comes from the
        equilibrium law of that period, and every later period from the
        distributions themselves. The process is then stationary: the expected
        number of failures per unit of time is the same at every time.

        A node that starts down has its first outage at time zero. That entry
        states the condition at the start and not a failure within the run.
        Every up time and every down time lasts at least one microsecond.

        Args:
            rng: Source of the draws.
            horizon: No failure begins at or after this time.
            time_scale: Factor on every drawn duration: the length of one unit
                of the distributions in the unit of ``horizon``. The value
                3600 turns distributions in hours into outages in seconds.

        Returns:
            ``(failure, repair)`` times in the unit of ``horizon``. The repair
            of the last outage is kept even when it falls after the horizon.

        Raises:
            ModelError: If a distribution is not a
                :class:`StationaryDistribution`, or ``time_scale`` or
                ``horizon`` is not positive and finite.
        """
        positive(time_scale, "time_scale")
        positive(horizon, "horizon")
        up, down = _stationary(self.time_to_failure), _stationary(self.time_to_repair)
        if rng.random() < self.availability:
            failure = max(_round(up.sample_equilibrium(rng) * time_scale), SHORTEST_PERIOD)
            if failure >= horizon:
                return []
            length = down.sample(rng) * time_scale
        else:
            failure = 0.0
            length = down.sample_equilibrium(rng) * time_scale
        repair = max(_round(failure + length), _round(failure + SHORTEST_PERIOD))
        scaled = AlternatingRenewal(_Scaled(up, time_scale), _Scaled(down, time_scale))
        later = scaled.outages(rng, horizon, start=_round(repair + SHORTEST_PERIOD))
        return [(failure, repair), *later]

    def describe(self) -> dict[str, Scalar]:
        """Return the model's parameters, flattened, for records."""
        described: dict[str, Scalar] = {"model": "alternating-renewal"}
        for prefix, distribution in (
            ("ttf", self.time_to_failure),
            ("ttr", self.time_to_repair),
        ):
            for key, value in distribution.describe().items():
                described[f"{prefix}_{key}"] = value
        return described


@dataclass(frozen=True)
class _Scaled:
    """A distribution with every draw multiplied by a factor."""

    inner: Distribution
    factor: float

    def sample(self, rng: random.Random) -> float:
        return self.inner.sample(rng) * self.factor

    def describe(self) -> dict[str, Scalar]:
        return {**self.inner.describe(), "time_scale": self.factor}


def _stationary(distribution: Distribution) -> StationaryDistribution:
    """Return ``distribution`` if its mean and equilibrium law are known."""
    if not isinstance(distribution, StationaryDistribution):
        raise ModelError(
            f"{distribution!r} has no mean and equilibrium law in closed form: it needs a "
            "'mean' attribute and a 'sample_equilibrium' method"
        )
    return distribution


def as_workflow(problem: Problem, workflow_id: str) -> Workflow:
    """Return all tasks of ``problem`` as one workflow.

    Every task id is prefixed by ``<workflow_id>/`` and every task belongs to
    the group ``workflow_id``. Task ids are unique within a trace, so several
    problems, or one problem several times, enter one trace under distinct
    workflow ids. :func:`~dispatchatlas.online.events.workflows_from_problem`
    splits a problem into one workflow per group instead.

    Args:
        problem: The problem, such as one read from a workflow file.
        workflow_id: Id of the workflow.
    """
    names = {task.id: f"{workflow_id}/{task.id}" for task in problem.tasks}
    return Workflow(
        workflow_id,
        tuple(replace(task, id=names[task.id], group=workflow_id) for task in problem.tasks),
        tuple(
            replace(dependency, before=names[dependency.before], after=names[dependency.after])
            for dependency in problem.dependencies
        ),
    )


def poisson_arrivals(
    workflows: Sequence[Workflow], rate: float, seed: int, *, start: float = 0.0
) -> Trace:
    """Return the arrivals of ``workflows``, in order, as a Poisson process.

    The gaps between consecutive arrivals, and from ``start`` to the first
    one, are exponential with mean ``1 / rate``, drawn from the
    ``online-arrivals`` stream of ``seed``.

    Args:
        workflows: The workflows, in the order they arrive.
        rate: Arrivals per unit of time. :func:`rate_for_load` derives it from
            an offered load.
        seed: Root seed of the trace.
        start: Time the process starts.

    Returns:
        A trace of arrivals only.
    """
    positive(rate, "arrival rate")
    rng = random.Random(derive_seed(seed, "online-arrivals"))
    time = float(start)
    events: list[Event] = []
    for workflow in workflows:
        time = _round(time + rng.expovariate(rate))
        events.append(Arrival(time, workflow))
    return Trace(tuple(events))


def submitted_arrivals(workflows: Sequence[Workflow], times: Sequence[float]) -> Trace:
    """Return the arrivals of ``workflows`` at the given submit times.

    The times are rounded to microseconds, like every time of a trace.

    Raises:
        ModelError: If the two sequences differ in length.
    """
    if len(workflows) != len(times):
        raise ModelError(f"{len(workflows)} workflows but {len(times)} submit times")
    return Trace(tuple(Arrival(_round(t), w) for w, t in zip(workflows, times, strict=True)))


def workflow_work(workflow: Workflow) -> float:
    """Return the work of a workflow: over its tasks, the least units times duration.

    A task's work is the minimum over its modes of the mode's duration times
    the units it demands in total, the resource time the task needs on the
    mode that needs the least. It is a lower bound on what the workflow
    occupies.
    """
    return sum(
        min(mode.duration * sum(mode.demands.values()) for mode in task.modes)
        for task in workflow.tasks
    )


def rate_for_load(
    workflows: Sequence[Workflow], resources: Iterable[Resource], load: float
) -> float:
    """Return the arrival rate that offers ``load`` to the platform.

    The offered load is ``rate * W / C``: the rate times the mean
    :func:`workflow_work` ``W`` of the workflows, over the total capacity
    ``C`` of the resources that some mode of the workflows demands. Since the
    work counts each task on its cheapest mode, a load of 1 is an upper bound
    on the rate the platform can sustain, not the rate itself.

    Raises:
        ModelError: If ``load`` is not positive, no workflow is given, or no
            resource is demanded.
    """
    positive(load, "load")
    if not workflows:
        raise ModelError("rate_for_load needs at least one workflow")
    demanded = {r for w in workflows for t in w.tasks for m in t.modes for r in m.demands}
    capacity = sum(resource.capacity for resource in resources if resource.id in demanded)
    if capacity <= 0.0:
        raise ModelError("no resource that the workflows demand is given")
    work = sum(workflow_work(w) for w in workflows) / len(workflows)
    if work <= 0.0:
        raise ModelError("the workflows hold no work")
    return load * capacity / work


def poisson_arrivals_at_load(
    workflows: Sequence[Workflow], resources: Iterable[Resource], load: float, seed: int
) -> tuple[float, Trace]:
    """Return the arrival rate for ``load`` and the Poisson arrivals at that rate.

    Args:
        workflows: The workflows, in the order they arrive.
        resources: The resources of the platform.
        load: The offered load, as :func:`rate_for_load` defines it.
        seed: Root seed of the trace, which :func:`poisson_arrivals` uses.

    Returns:
        The rate and a trace of arrivals only.

    Raises:
        ModelError: If :func:`rate_for_load` refuses the arguments.
    """
    rate = rate_for_load(workflows, resources, load)
    return rate, poisson_arrivals(workflows, rate, seed)


@dataclass(frozen=True)
class RateAdjustment:
    """Arrival times brought to a rate, and how they were changed.

    Attributes:
        times: The new times, which start at 0.
        method: ``"thinning"`` when arrivals were left out, or
            ``"time-compression"`` when the time axis was compressed.
        ratio: The target rate over the observed rate. It is the probability
            with which thinning keeps an arrival, or the factor by which the
            time axis was compressed.
        observed_rate: Arrivals per unit of time before the change.
        target_rate: The rate asked for.
    """

    times: tuple[float, ...]
    method: str
    ratio: float
    observed_rate: float
    target_rate: float


def times_at_rate(times: Iterable[float], rate: float, seed: int) -> RateAdjustment:
    """Bring recorded arrival times to ``rate`` arrivals per unit of time.

    The times are sorted and shifted to start at 0. The observed rate is the
    number of gaps between them divided by their span. When it exceeds
    ``rate``, every arrival after the first is kept with the probability
    ``rate / observed`` by its own draw, which preserves the bursts and the
    daily pattern of the record. Otherwise all arrivals are kept and every
    time is divided by ``rate / observed``.

    Args:
        times: The recorded times, in any order.
        rate: The target rate.
        seed: Seed of the thinning, passed to ``random.Random``.

    Returns:
        The new times with the method and its ratio.

    Raises:
        ModelError: If ``times`` holds a value that is not finite or fewer
            than two distinct times, or ``rate`` is not positive and finite.
    """
    ordered = sorted(finite(time, "arrival time") for time in times)
    if len(ordered) < 2 or ordered[-1] <= ordered[0]:
        raise ModelError("times_at_rate needs at least two distinct times")
    positive(rate, "arrival rate")
    shifted = [time - ordered[0] for time in ordered]
    observed = (len(shifted) - 1) / shifted[-1]
    ratio = rate / observed
    if ratio < 1.0:
        rng = random.Random(seed)
        kept = [shifted[0]] + [time for time in shifted[1:] if rng.random() < ratio]
        return RateAdjustment(tuple(kept), "thinning", ratio, observed, rate)
    compressed = tuple(time / ratio for time in shifted)
    return RateAdjustment(compressed, "time-compression", ratio, observed, rate)


def submitted_arrivals_at_load(
    workflows: Sequence[Workflow],
    resources: Iterable[Resource],
    load: float,
    times: Iterable[float],
    seed: int,
) -> tuple[Trace, RateAdjustment]:
    """Return arrivals of ``workflows`` at recorded times, brought to an offered load.

    :func:`times_at_rate` brings the times to the rate that
    :func:`rate_for_load` gives, and the workflows arrive in order at the
    first of the new times.

    Args:
        workflows: The workflows, in the order they arrive.
        resources: The resources of the platform.
        load: The offered load, as :func:`rate_for_load` defines it.
        times: Recorded arrival times, such as the start times of the jobs of
            a cluster trace.
        seed: Seed of the thinning.

    Returns:
        A trace of arrivals only, and the adjustment of all the times.

    Raises:
        ModelError: If fewer times remain than there are workflows, or
            :func:`rate_for_load` or :func:`times_at_rate` refuses the
            arguments.
    """
    adjustment = times_at_rate(times, rate_for_load(workflows, resources, load), seed)
    if len(adjustment.times) < len(workflows):
        raise ModelError(
            f"{len(adjustment.times)} arrival times remain for {len(workflows)} workflows"
        )
    return submitted_arrivals(workflows, adjustment.times[: len(workflows)]), adjustment


def availability_events(
    nodes: Iterable[str],
    model: AlternatingRenewal,
    seed: int,
    horizon: float,
    *,
    start: float = 0.0,
) -> Trace:
    """Return the failures and repairs of ``nodes`` until ``horizon``.

    Each node draws its outages from its own stream,
    ``online-availability:<node>`` of ``seed``, so its outages do not depend
    on the other nodes or on the arrivals.

    Args:
        nodes: Ids of the nodes that can fail.
        model: The availability model.
        seed: Root seed of the trace.
        horizon: No failure begins at or after this time.
        start: Time at which every node is up.

    Returns:
        A trace of failures and repairs only.
    """
    positive(horizon, "horizon")
    events: list[Event] = []
    for node in sorted(set(nodes)):
        rng = random.Random(derive_seed(seed, f"online-availability:{node}"))
        for failure, repair in model.outages(rng, horizon, start):
            events.append(Failure(failure, node))
            events.append(Repair(repair, node))
    return Trace(tuple(events))
