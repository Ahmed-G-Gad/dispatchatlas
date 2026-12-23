"""Failures and repairs of a platform whose nodes fail by the laws of their tiers.

:func:`~dispatchatlas.online.generators.availability_events` gives every node
one availability model and starts it up. The functions here take one model per
tier, start every node in its long-run state, and set how often the platform
fails:

- :data:`FAILURE_TRACE_ARCHIVE` holds laws fitted to published failure traces.
- :func:`stationary_availability_events` draws the failures and repairs.
- :func:`failure_intensity` computes the time axis on which a window of the
  trace holds a given expected number of failures.
- :func:`inject_failures` adds failures at given times, so that every trace
  has them.
- :func:`failure_prone_trace` combines these steps with Poisson arrivals.

``node_tiers`` maps the id of each node to its tier, the
:attr:`~dispatchatlas.core.model.Resource.endpoint` of its resource, and
``models`` maps each tier to its
:class:`~dispatchatlas.online.generators.AlternatingRenewal` model. Both
distributions of a model are
:class:`~dispatchatlas.online.generators.StationaryDistribution` objects.
``time_scale`` is the length of one time unit of the models in the time unit of
the trace. It multiplies up times and down times alike, so it changes how often
nodes fail and not the share of time they are up.
"""

from __future__ import annotations

import math
import random
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from dispatchatlas.core.errors import ModelError
from dispatchatlas.core.model import Resource
from dispatchatlas.core.seeds import derive_seed
from dispatchatlas.online._common import finite, positive
from dispatchatlas.online.events import (
    SHORTEST_PERIOD,
    Event,
    Failure,
    Repair,
    Trace,
    Workflow,
    down_intervals,
    is_initial_outage,
    round_time,
)
from dispatchatlas.online.generators import (
    AlternatingRenewal,
    LogNormal,
    Weibull,
    poisson_arrivals_at_load,
)

__all__ = [
    "FAILURE_TRACE_ARCHIVE",
    "SECONDS_PER_HOUR",
    "FailureIntensity",
    "FailureProneTrace",
    "InjectedFailure",
    "failure_intensity",
    "failure_prone_trace",
    "failure_rates",
    "inject_failures",
    "stationary_availability_events",
]

SECONDS_PER_HOUR = 3600.0
"""The ``time_scale`` of models in hours on a trace in seconds that runs in real time."""

FAILURE_TRACE_ARCHIVE: Mapping[str, AlternatingRenewal] = MappingProxyType(
    {
        "lanl05": AlternatingRenewal(Weibull(0.48, 816.60), LogNormal(0.05, 1.42)),
        "ldns04": AlternatingRenewal(Weibull(0.51, 79.30), LogNormal(0.91, 1.64)),
        "pl05": AlternatingRenewal(Weibull(0.33, 19.35), LogNormal(0.40, 2.45)),
        "nd07cpu": AlternatingRenewal(Weibull(0.45, 4.16), LogNormal(-1.02, 1.27)),
    }
)
"""Availability models fitted to four traces of the Failure Trace Archive, in hours.

The values are the maximum likelihood fits of Kondo, Javadi, Iosup and Epema
(2010, Table VI): a Weibull law for the time a node is available and a
log-normal law for the time it is not. The traces are:

- ``lanl05``: nodes of high-performance computing clusters.
- ``ldns04``: local DNS servers.
- ``pl05``: hosts of the PlanetLab testbed.
- ``nd07cpu``: processors of desktop computers that serve a computing pool while idle.
"""


def stationary_availability_events(
    node_tiers: Mapping[str, str],
    models: Mapping[str, AlternatingRenewal],
    seed: int,
    horizon: float,
    *,
    time_scale: float = 1.0,
) -> Trace:
    """Return the failures and repairs of nodes that are in their long-run state at time zero.

    Each node draws its outages with
    :meth:`~dispatchatlas.online.generators.AlternatingRenewal.stationary_outages`
    from its own stream, ``online-availability:<node>`` of ``seed``, so its
    outages do not depend on the other nodes or on the arrivals.

    A trace takes every node as up before its first event. A node that starts
    down therefore appears as a failure at time zero, which
    :func:`~dispatchatlas.online.events.is_initial_outage` recognises. A run
    applies the events of time zero before any task starts, so this failure
    loses no work.

    Args:
        node_tiers: Tier of each node.
        models: Availability model of each tier.
        seed: Root seed of the trace.
        horizon: No failure begins at or after this time.
        time_scale: Length of one time unit of the models in the time unit of
            the trace.

    Returns:
        A trace of failures and repairs only.

    Raises:
        ModelError: If a tier has no model, a model has no known long-run
            state, or ``horizon`` or ``time_scale`` is not positive and finite.
    """
    _check_tiers(node_tiers.values(), models)
    positive(horizon, "horizon")
    positive(time_scale, "time_scale")
    events: list[Event] = []
    for node in sorted(node_tiers):
        rng = random.Random(derive_seed(seed, f"online-availability:{node}"))
        model = models[node_tiers[node]]
        for failure, repair in model.stationary_outages(rng, horizon, time_scale=time_scale):
            events += [Failure(failure, node), Repair(repair, node)]
    return Trace(tuple(events))


# ---------------------------------------------------------------- intensity


def failure_rates(
    node_tiers: Mapping[str, str], models: Mapping[str, AlternatingRenewal]
) -> dict[str, float]:
    """Return the expected failures per time unit of the models, for each tier.

    A node in its long-run state fails once per mean cycle, so the rate of a
    tier is its number of nodes divided by the mean cycle of its model.

    Args:
        node_tiers: Tier of each node.
        models: Availability model of each tier.

    Returns:
        The rate of each tier that has a node, sorted by tier.

    Raises:
        ModelError: If a tier has no model, or a model has no known mean.
    """
    tiers = list(node_tiers.values())
    _check_tiers(tiers, models)
    return {tier: tiers.count(tier) / models[tier].mean_cycle for tier in sorted(set(tiers))}


@dataclass(frozen=True)
class FailureIntensity:
    """How often the nodes of a platform fail on the time axis of a trace.

    Attributes:
        target: Expected failures of the counted tiers over the window, before
            any rescaling.
        window: Length of the window in the time unit of the trace.
        model_window: Time, in the unit of the models, in which the counted
            tiers have ``target`` expected failures.
        time_scale: Length of one time unit of the models in the time unit of
            the trace. :func:`stationary_availability_events` and
            :func:`inject_failures` take it.
        acceleration: How many times faster than in real time the nodes fail
            and are repaired.
        expected_failures: Expected failures over the window, for each tier.
        rescaled_by: Product of the factors that :meth:`rescaled` applied.
    """

    target: float
    window: float
    model_window: float
    time_scale: float
    acceleration: float
    expected_failures: Mapping[str, float] = field(hash=False)
    rescaled_by: float = 1.0

    def __post_init__(self) -> None:
        frozen = MappingProxyType(dict(self.expected_failures))
        object.__setattr__(self, "expected_failures", frozen)

    def rescaled(self, factor: float) -> FailureIntensity:
        """Return the intensity with ``factor`` times as many expected failures.

        The time axis is divided by ``factor``. A trace drawn again from the
        same seed has the same draws on the new axis.

        Raises:
            ModelError: If ``factor`` is not positive and finite.
        """
        positive(factor, "factor")
        return replace(
            self,
            time_scale=self.time_scale / factor,
            acceleration=self.acceleration * factor,
            expected_failures={t: n * factor for t, n in self.expected_failures.items()},
            rescaled_by=self.rescaled_by * factor,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the attributes as a JSON-ready dictionary, for records."""
        return {
            "target": self.target,
            "window": self.window,
            "model_window": self.model_window,
            "time_scale": self.time_scale,
            "acceleration": self.acceleration,
            "expected_failures": dict(self.expected_failures),
            "rescaled_by": self.rescaled_by,
        }


def failure_intensity(
    node_tiers: Mapping[str, str],
    models: Mapping[str, AlternatingRenewal],
    window: float,
    *,
    target: float,
    counted_tiers: Collection[str],
    real_time_scale: float = SECONDS_PER_HOUR,
) -> FailureIntensity:
    """Return the time axis on which a window has ``target`` expected failures.

    One factor scales the up times and the down times of all tiers, so every
    tier keeps the availability of its model. The factor follows from
    :func:`failure_rates` in closed form. Nothing is drawn or counted. The
    number of failures in one trace is random around its expectation.

    Args:
        node_tiers: Tier of each node.
        models: Availability model of each tier.
        window: Length of the window in the time unit of the trace. Every
            window of this length has the same expected number of failures,
            because the nodes are in their long-run state.
        target: Expected failures over the window, summed over
            ``counted_tiers``.
        counted_tiers: Tiers whose failures ``target`` counts.
        real_time_scale: The ``time_scale`` of a trace that runs in real time,
            which only ``acceleration`` uses. The default is that of models in
            hours and a trace in seconds.

    Returns:
        The intensity.

    Raises:
        ModelError: If the platform has no node of ``counted_tiers``, a tier
            has no model, or a number is not positive and finite.
    """
    positive(window, "window")
    positive(target, "target")
    positive(real_time_scale, "real_time_scale")
    rates = failure_rates(node_tiers, models)
    counted = math.fsum(rates.get(tier, 0.0) for tier in sorted(set(counted_tiers)))
    if counted <= 0.0:
        names = ", ".join(sorted(set(counted_tiers))) or "none"
        raise ModelError(f"the platform has no node of the counted tiers: {names}")
    model_window = target / counted
    time_scale = window / model_window
    return FailureIntensity(
        target=target,
        window=window,
        model_window=model_window,
        time_scale=time_scale,
        acceleration=real_time_scale / time_scale,
        expected_failures={tier: rate * model_window for tier, rate in rates.items()},
    )


# ---------------------------------------------------------------- injected failures


@dataclass(frozen=True)
class InjectedFailure:
    """One failure that :func:`inject_failures` was asked for.

    Attributes:
        tier: Tier of the node.
        time: Time of the failure.
        node: The node that fails, or ``None`` when no node of the tier was up
            and nothing was injected.
        repair: Time at which the injected outage ends, or ``None`` with
            ``node``. The node's own outages can keep it down for longer.
    """

    tier: str
    time: float
    node: str | None
    repair: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return the attributes as a JSON-ready dictionary, for records."""
        return {"tier": self.tier, "time": self.time, "node": self.node, "repair": self.repair}


def inject_failures(
    trace: Trace,
    node_tiers: Mapping[str, str],
    models: Mapping[str, AlternatingRenewal],
    injections: Iterable[tuple[str, float]],
    seed: int,
    *,
    time_scale: float = 1.0,
) -> tuple[Trace, tuple[InjectedFailure, ...]]:
    """Return ``trace`` with a failure of a given tier at each given time.

    The injections apply in the given order. Each one draws its node uniformly
    among the nodes of the tier that are up at its time, and the length of the
    outage from the time to repair of the tier. The outage lasts at least one
    microsecond. Outages of one node that overlap or touch become one outage,
    so failures and repairs still alternate.

    Args:
        trace: The trace.
        node_tiers: Tier of each node.
        models: Availability model of each tier.
        injections: Tier and time of each failure.
        seed: Seed of the draws, passed to ``random.Random``.
        time_scale: Length of one time unit of the models in the time unit of
            the trace.

    Returns:
        The new trace, and one record per injection.

    Raises:
        ModelError: If a tier has no model, a time is negative or not finite,
            or ``time_scale`` is not positive and finite.
    """
    positive(time_scale, "time_scale")
    rng = random.Random(seed)
    injected: list[InjectedFailure] = []
    for tier, time in injections:
        _check_tiers((tier,), models)
        at = round_time(finite(time, "injection time"))
        if at < 0.0:
            raise ModelError(f"injection time must not be negative, got {time!r}")
        down = down_intervals(trace)
        up = sorted(
            node
            for node, tier_of_node in node_tiers.items()
            if tier_of_node == tier
            and not any(failure <= at < repair for failure, repair in down.get(node, []))
        )
        if not up:
            injected.append(InjectedFailure(tier, at, None, None))
            continue
        node = up[rng.randrange(len(up))]
        repair = round_time(at + models[tier].time_to_repair.sample(rng) * time_scale)
        repair = max(repair, round_time(at + SHORTEST_PERIOD))
        trace = _with_outage(trace, node, at, repair)
        injected.append(InjectedFailure(tier, at, node, repair))
    return trace, tuple(injected)


def _with_outage(trace: Trace, node: str, failure: float, repair: float) -> Trace:
    """Return ``trace`` with ``node`` also down from ``failure`` to ``repair``."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted([*down_intervals(trace).get(node, []), (failure, repair)]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    events = [
        event
        for event in trace.events
        if not (isinstance(event, (Failure, Repair)) and event.node == node)
    ]
    for start, end in merged:
        events.append(Failure(start, node))
        if math.isfinite(end):
            events.append(Repair(end, node))
    return Trace(tuple(events))


# ---------------------------------------------------------------- arrivals with failures


@dataclass(frozen=True)
class FailureProneTrace:
    """A trace of arrivals and failures, and the values it was generated from.

    Attributes:
        trace: The arrivals, failures and repairs.
        arrivals: The same arrivals without a failure.
        load: The offered load.
        arrival_rate: Workflows that arrive per unit of time.
        arrival_horizon: Expected time of the last arrival.
        nodes_down_at_start: Nodes that are down at time zero.
        intensity: The failure intensity, rescaled when that was asked for.
        injected: The injected failures.
    """

    trace: Trace
    arrivals: Trace
    load: float
    arrival_rate: float
    arrival_horizon: float
    nodes_down_at_start: int
    intensity: FailureIntensity
    injected: tuple[InjectedFailure, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the values without the two traces, JSON-ready, for records."""
        return {
            "load": self.load,
            "arrival_rate": self.arrival_rate,
            "arrival_horizon": self.arrival_horizon,
            "nodes_down_at_start": self.nodes_down_at_start,
            "intensity": self.intensity.to_dict(),
            "injected": [failure.to_dict() for failure in self.injected],
        }


def failure_prone_trace(
    workflows: Sequence[Workflow],
    resources: Iterable[Resource],
    node_tiers: Mapping[str, str],
    models: Mapping[str, AlternatingRenewal],
    *,
    load: float,
    window_arrivals: float,
    target_failures: float,
    counted_tiers: Collection[str],
    failure_span: float,
    arrival_seed: int,
    availability_seed: int,
    injection_seed: int,
    injections: Iterable[tuple[str, float]] = (),
    rescale: float = 1.0,
    real_time_scale: float = SECONDS_PER_HOUR,
) -> FailureProneTrace:
    """Return Poisson arrivals at an offered load on a platform whose nodes fail.

    The arrival rate follows from ``load``. All other times are stated relative
    to it, so a platform on which every task takes twice as long gives a trace
    on which everything happens at half the rate:

    1. The arrivals come from
       :func:`~dispatchatlas.online.generators.poisson_arrivals_at_load`. The
       arrival horizon is the number of workflows divided by the rate.
    2. :func:`failure_intensity` places ``target_failures`` expected failures
       of ``counted_tiers`` in the expected time of ``window_arrivals``
       arrivals, and ``rescale`` multiplies that number.
    3. :func:`stationary_availability_events` draws the failures until
       ``failure_span`` arrival horizons.
    4. :func:`inject_failures` adds the failures of ``injections``.

    The arrivals do not depend on the failures. The three seeds are separate,
    so a caller can hold one part of the trace fixed and vary another.

    Args:
        workflows: The workflows, in the order they arrive.
        resources: The resources of the platform.
        node_tiers: Tier of each node that can fail.
        models: Availability model of each tier.
        load: The offered load, as
            :func:`~dispatchatlas.online.generators.rate_for_load` defines it.
        window_arrivals: Number of arrivals whose expected time is the window
            of the intensity.
        target_failures: Expected failures of ``counted_tiers`` over the
            window.
        counted_tiers: Tiers whose failures ``target_failures`` counts.
        failure_span: Arrival horizons after which no failure begins. A value
            well above 1 lets nodes fail until the last workflow finishes.
        arrival_seed: Seed of the arrivals.
        availability_seed: Seed of the failures and repairs.
        injection_seed: Seed of the injected failures.
        injections: Tier of each injected failure, and its time as a fraction
            of the arrival horizon.
        rescale: Factor on the expected number of failures.
        real_time_scale: The ``time_scale`` of a trace that runs in real time,
            as in :func:`failure_intensity`.

    Returns:
        The trace with its arrivals and the values it was generated from.

    Raises:
        ModelError: If one of the functions above refuses the arguments.
    """
    positive(window_arrivals, "window_arrivals")
    positive(failure_span, "failure_span")
    rate, arrivals = poisson_arrivals_at_load(workflows, resources, load, arrival_seed)
    horizon = len(workflows) / rate
    intensity = failure_intensity(
        node_tiers,
        models,
        window_arrivals / rate,
        target=target_failures,
        counted_tiers=counted_tiers,
        real_time_scale=real_time_scale,
    )
    if rescale != 1.0:
        intensity = intensity.rescaled(rescale)
    drawn = stationary_availability_events(
        node_tiers,
        models,
        availability_seed,
        failure_span * horizon,
        time_scale=intensity.time_scale,
    )
    failures, injected = inject_failures(
        drawn,
        node_tiers,
        models,
        [(tier, fraction * horizon) for tier, fraction in injections],
        injection_seed,
        time_scale=intensity.time_scale,
    )
    return FailureProneTrace(
        trace=arrivals.merged(failures),
        arrivals=arrivals,
        load=load,
        arrival_rate=rate,
        arrival_horizon=horizon,
        nodes_down_at_start=sum(is_initial_outage(event) for event in failures.events),
        intensity=intensity,
        injected=injected,
    )


def _check_tiers(tiers: Iterable[str], models: Mapping[str, AlternatingRenewal]) -> None:
    """Raise unless every tier has an availability model."""
    missing = sorted(set(tiers) - set(models))
    if missing:
        raise ModelError(f"no availability model is given for tier {missing[0]!r}")
