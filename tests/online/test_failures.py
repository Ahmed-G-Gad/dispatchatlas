"""Long-run availability, failure intensity, injected failures, and arrivals at a load."""

from __future__ import annotations

import itertools
import json
import math
import random
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from dispatchatlas.core import Dependency, Mode, Problem, Resource, Task
from dispatchatlas.core.errors import ModelError
from dispatchatlas.core.model import Scalar
from dispatchatlas.core.seeds import derive_seed
from dispatchatlas.online import (
    AlternatingRenewal,
    Arrival,
    Exponential,
    Failure,
    LogNormal,
    OnlineEft,
    PlanningClock,
    Repair,
    Trace,
    Weibull,
    Workflow,
    availability_events,
    down_intervals,
    is_initial_outage,
    poisson_arrivals,
    rate_for_load,
    run_online,
)
from dispatchatlas.online.failures import (
    FAILURE_TRACE_ARCHIVE,
    SECONDS_PER_HOUR,
    FailureIntensity,
    FailureProneTrace,
    failure_intensity,
    failure_prone_trace,
    failure_rates,
    inject_failures,
    stationary_availability_events,
)
from dispatchatlas.online.generators import (
    StationaryDistribution,
    as_workflow,
    poisson_arrivals_at_load,
    submitted_arrivals_at_load,
    times_at_rate,
)
from tests.online.cases import TwoNodes, fork

MODELS: Mapping[str, AlternatingRenewal] = {
    "device": FAILURE_TRACE_ARCHIVE["ldns04"],
    "fog": FAILURE_TRACE_ARCHIVE["nd07cpu"],
    "cloud": FAILURE_TRACE_ARCHIVE["pl05"],
}


def _tiers(device: int = 6, fog: int = 4, cloud: int = 2) -> dict[str, str]:
    """Nodes named after their tier."""
    counts = {"device": device, "fog": fog, "cloud": cloud}
    return {f"{tier}-{i}": tier for tier, count in counts.items() for i in range(count)}


class _Unknown:
    """A distribution without a known mean or equilibrium law."""

    def sample(self, rng: random.Random) -> float:
        return 1.0 + rng.random()

    def describe(self) -> dict[str, Scalar]:
        return {"distribution": "unknown"}


# ---------------------------------------------------------------- the equilibrium law


@pytest.mark.parametrize(
    ("law", "second_moment"),
    [
        (Weibull(2.0, 3.0), 9.0 * math.gamma(2.0)),
        (Weibull(0.9, 3.0), 9.0 * math.gamma(1.0 + 2.0 / 0.9)),
        (LogNormal(0.2, 0.5), math.exp(0.4 + 0.5)),
        (Exponential(3.0), 18.0),
    ],
)
def test_equilibrium_draws_have_the_mean_of_the_closed_form(law, second_moment):
    rng = random.Random(5)
    draws = [law.sample_equilibrium(rng) for _ in range(40_000)]
    assert min(draws) >= 0.0
    expected = second_moment / (2.0 * law.mean)
    assert math.fsum(draws) / len(draws) == pytest.approx(expected, rel=0.02)


def test_equilibrium_draws_follow_the_law_and_not_only_its_mean():
    rng = random.Random(7)

    def share(law: StationaryDistribution, x: float) -> float:
        return sum(law.sample_equilibrium(rng) <= x for _ in range(40_000)) / 40_000

    for x in (0.5, 2.0, 5.0):
        # a shape of 1 is the exponential law, which is its own equilibrium law
        assert share(Weibull(1.0, 2.0), x) == pytest.approx(1.0 - math.exp(-x / 2.0), abs=0.01)
    for x in (0.5, 1.0, 2.0):
        # shape 2: the integral of exp(-(x / 2)**2) over the mean is an error function
        assert share(Weibull(2.0, 2.0), x) == pytest.approx(math.erf(x / 2.0), abs=0.01)
    law = LogNormal(0.0, 0.6)
    sample = [law.sample(rng) for _ in range(40_000)]
    for x in (0.5, 1.0, 2.0):
        # the distribution function is E[min(X, x)] / E[X]
        below = math.fsum(min(s, x) for s in sample) / math.fsum(sample)
        assert share(law, x) == pytest.approx(below, abs=0.015)


def test_the_provided_distributions_are_stationary_and_others_are_refused():
    reads: tuple[Callable[[AlternatingRenewal], object], ...] = (
        lambda model: model.mean_cycle,
        lambda model: model.availability,
        lambda model: model.stationary_outages(random.Random(1), 10.0),
    )
    for law in (Weibull(0.5, 2.0), LogNormal(0.0, 1.0), Exponential(2.0)):
        assert isinstance(law, StationaryDistribution)
    for model in (
        AlternatingRenewal(_Unknown(), Exponential(1.0)),
        AlternatingRenewal(Exponential(1.0), _Unknown()),
    ):
        for read in reads:
            with pytest.raises(ModelError, match="equilibrium law"):
                read(model)


def test_the_mean_cycle_and_the_availability_follow_from_the_means():
    model = AlternatingRenewal(Exponential(9.0), Exponential(1.0))
    assert model.mean_cycle == 10.0
    assert model.availability == 0.9
    cycles = {name: round(m.mean_cycle, 2) for name, m in FAILURE_TRACE_ARCHIVE.items()}
    assert cycles["nd07cpu"] == 11.12
    assert cycles["ldns04"] == 162.54
    assert cycles["lanl05"] == 1769.02


# ---------------------------------------------------------------- the stationary process


def test_a_stationary_node_has_its_long_run_state_at_every_time():
    model = AlternatingRenewal(Weibull(2.0, 3.0), LogNormal(0.0, 0.5))
    runs, horizon = 8_000, 4.0
    rng = random.Random(3)
    down_at_start = down_later = failures = 0
    for _ in range(runs):
        outages = model.stationary_outages(rng, horizon)
        down_at_start += bool(outages) and outages[0][0] == 0.0
        down_later += any(failure <= 3.0 < repair for failure, repair in outages)
        failures += sum(failure > 0.0 for failure, _ in outages)
    assert down_at_start / runs == pytest.approx(1.0 - model.availability, abs=0.015)
    assert down_later / runs == pytest.approx(1.0 - model.availability, abs=0.015)
    assert failures / runs == pytest.approx(horizon / model.mean_cycle, rel=0.03)


def test_the_share_of_nodes_down_at_the_start_is_the_long_run_share():
    trace = stationary_availability_events(_tiers(6_000, 0, 0), MODELS, 11, 1.0)
    share = sum(is_initial_outage(event) for event in trace.events) / 6_000
    assert share == pytest.approx(1.0 - MODELS["device"].availability, abs=0.01)


def test_every_period_lasts_at_least_a_microsecond():
    model = AlternatingRenewal(Weibull(0.3, 1.0), LogNormal(-3.0, 3.0))
    for seed in range(200):
        outages = model.stationary_outages(random.Random(seed), 1.0, time_scale=1e-3)
        times = [time for outage in outages for time in outage]
        assert all(later - earlier > 0.9e-6 for earlier, later in itertools.pairwise(times))


def test_outages_scale_with_the_time_axis():
    for seed in range(50):
        slow = MODELS["fog"].stationary_outages(
            random.Random(seed), 100.0 * 3600.0, time_scale=SECONDS_PER_HOUR
        )
        fast = MODELS["fog"].stationary_outages(random.Random(seed), 100.0)
        assert len(slow) == len(fast)
        for long, short in zip(slow, fast, strict=True):
            assert [time / 3600.0 for time in long] == pytest.approx(short, abs=1e-4)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_the_time_scale_and_the_horizon_are_positive_and_finite(bad: float):
    model = MODELS["device"]
    with pytest.raises(ModelError, match="time_scale"):
        model.stationary_outages(random.Random(1), 10.0, time_scale=bad)
    with pytest.raises(ModelError, match="horizon"):
        model.stationary_outages(random.Random(1), bad)
    with pytest.raises(ModelError, match="time_scale"):
        stationary_availability_events({}, MODELS, 1, 10.0, time_scale=bad)
    with pytest.raises(ModelError, match="horizon"):
        stationary_availability_events({}, MODELS, 1, bad)


# ---------------------------------------------------------------- failures of a platform


def test_the_outages_of_a_node_depend_on_no_other_node():
    tiers = _tiers()
    trace = stationary_availability_events(tiers, MODELS, 5, 200.0)
    assert trace == stationary_availability_events(tiers, MODELS, 5, 200.0)
    assert trace != stationary_availability_events(tiers, MODELS, 6, 200.0)
    assert len(trace) % 2 == 0  # every failure has its repair
    for node in ("device-0", "fog-1"):
        alone = stationary_availability_events({node: tiers[node]}, MODELS, 5, 200.0)
        assert list(alone.events) == [e for e in trace.events if e.subject == node]
    # another model of one tier leaves the other tiers as they were
    other = stationary_availability_events(
        tiers, {**MODELS, "fog": FAILURE_TRACE_ARCHIVE["lanl05"]}, 5, 200.0
    )

    def of(trace: Trace, tier: str) -> list[object]:
        return [event for event in trace.events if tiers[event.subject] == tier]

    assert of(other, "device") == of(trace, "device")
    assert of(other, "cloud") == of(trace, "cloud")
    assert of(other, "fog") != of(trace, "fog")


def test_arrivals_and_outages_draw_from_the_documented_streams():
    model = AlternatingRenewal(Exponential(5.0), Exponential(1.0))
    outages = random.Random(derive_seed(3, "online-availability:n"))
    started_up = availability_events(["n"], model, 3, 50.0)
    assert down_intervals(started_up)["n"] == model.outages(outages, 50.0)
    outages = random.Random(derive_seed(3, "online-availability:n"))
    stationary = stationary_availability_events({"n": "x"}, {"x": model}, 3, 50.0)
    assert down_intervals(stationary)["n"] == model.stationary_outages(outages, 50.0)
    arrivals = random.Random(derive_seed(3, "online-arrivals"))
    (arrival,) = poisson_arrivals([fork()], 2.0, 3).arrivals
    assert arrival.time == round(arrivals.expovariate(2.0), 6)


def test_a_node_that_starts_down_fails_at_time_zero_and_is_repaired():
    trace = stationary_availability_events(_tiers(200, 0, 0), MODELS, 11, 1.0)
    starts = [event for event in trace.events if is_initial_outage(event)]
    assert starts
    for start in starts:
        first, second = [e for e in trace.events if e.subject == start.subject][:2]
        assert first == start
        assert isinstance(second, Repair)
        assert second.time >= 1e-6


def test_a_run_reads_a_node_that_starts_down():
    # n1 is faster and down until 5, so the first task runs on n2 and the second one on n1
    def workflow(name: str) -> Workflow:
        return Workflow(name, (Task(name, (Mode(2.0, {"n1": 1.0}), Mode(4.0, {"n2": 1.0}))),))

    trace = Trace(
        (
            Failure(0.0, "n1"),
            Repair(5.0, "n1"),
            Arrival(0.0, workflow("a")),
            Arrival(6.0, workflow("b")),
        )
    )
    result = run_online(TwoNodes(), trace, OnlineEft(), clock=PlanningClock("counted", rate=1e5))
    assert [(a[0], int(a[1]), a[4]) for a in result.attempts] == [
        ("a", 1, "finished"),
        ("b", 0, "finished"),
    ]
    assert float(result.attempts[0][2]) < 5.0


def test_a_tier_without_a_model_is_refused():
    models = {"device": MODELS["device"]}
    for call in (
        lambda: stationary_availability_events(_tiers(), models, 1, 10.0),
        lambda: failure_rates(_tiers(), models),
        lambda: inject_failures(Trace(()), _tiers(), models, [("fog", 1.0)], 1),
    ):
        with pytest.raises(ModelError, match="no availability model is given for tier"):
            call()


# ---------------------------------------------------------------- intensity


def test_the_rate_of_a_tier_is_its_nodes_over_the_mean_cycle():
    rates = failure_rates(_tiers(6, 4, 2), MODELS)
    assert list(rates) == ["cloud", "device", "fog"]
    # The mean cycles are 162.543, 11.119 and 150.622 hours, each the sum of the two means.
    assert rates == pytest.approx({"device": 0.03691, "fog": 0.35976, "cloud": 0.01328}, abs=5e-6)


def test_the_window_holds_the_target_of_the_counted_tiers():
    tiers = _tiers()
    intensity = failure_intensity(
        tiers, MODELS, 1000.0, target=7.0, counted_tiers=("device", "cloud")
    )
    expected = intensity.expected_failures
    assert expected["device"] + expected["cloud"] == pytest.approx(7.0)
    assert expected["fog"] == pytest.approx(50.2, abs=0.05)
    assert intensity.time_scale == pytest.approx(1000.0 / intensity.model_window)
    assert intensity.acceleration == pytest.approx(3600.0 / intensity.time_scale)
    # a window twice as long halves the acceleration and keeps the expected failures
    longer = failure_intensity(tiers, MODELS, 2000.0, target=7.0, counted_tiers=("device", "cloud"))
    assert longer.acceleration == pytest.approx(intensity.acceleration / 2.0)
    assert longer.expected_failures == expected


def test_traces_hold_the_expected_number_of_failures():
    tiers = _tiers()
    window = 60.0
    intensity = failure_intensity(
        tiers, MODELS, window, target=7.0, counted_tiers=("device", "fog")
    )
    count, runs = 0, 1500
    for seed in range(runs):
        trace = stationary_availability_events(
            tiers, MODELS, seed, window, time_scale=intensity.time_scale
        )
        count += sum(
            isinstance(e, Failure) and e.time > 0.0 and tiers[e.node] != "cloud"
            for e in trace.events
        )
    assert count / runs == pytest.approx(7.0, rel=0.06)


def test_a_rescaled_intensity_keeps_its_factors():
    intensity = failure_intensity(_tiers(), MODELS, 1000.0, target=7.0, counted_tiers={"fog"})
    twice = intensity.rescaled(4.0).rescaled(0.5)
    assert twice.rescaled_by == 2.0
    assert twice.acceleration == pytest.approx(2.0 * intensity.acceleration)
    assert twice.time_scale == pytest.approx(intensity.time_scale / 2.0)
    assert twice.expected_failures["fog"] == pytest.approx(14.0)
    assert (twice.target, twice.window) == (intensity.target, intensity.window)
    assert json.loads(json.dumps(twice.to_dict())) == twice.to_dict()
    assert FailureIntensity(**twice.to_dict()) == twice
    with pytest.raises(ModelError, match="factor"):
        intensity.rescaled(0.0)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_an_intensity_refuses_numbers_that_are_not_positive(bad: float):
    with pytest.raises(ModelError, match="window"):
        failure_intensity(_tiers(), MODELS, bad, target=1.0, counted_tiers={"fog"})
    with pytest.raises(ModelError, match="target"):
        failure_intensity(_tiers(), MODELS, 1.0, target=bad, counted_tiers={"fog"})


def test_an_intensity_needs_a_node_of_the_counted_tiers():
    with pytest.raises(ModelError, match="no node of the counted tiers: edge, fog"):
        failure_intensity({"d": "device"}, MODELS, 1.0, target=1.0, counted_tiers=("fog", "edge"))


# ---------------------------------------------------------------- injected failures


def test_injected_failures_fall_on_nodes_that_are_up_and_merge_with_their_outages():
    tiers = _tiers(9, 7, 3)
    injections = (("device", 150.0), ("fog", 700.0), ("device", 700.0))
    base = stationary_availability_events(tiers, MODELS, 3, 6000.0, time_scale=2.0)
    trace, injected = inject_failures(base, tiers, MODELS, injections, 8, time_scale=2.0)
    assert [(failure.tier, failure.time) for failure in injected] == list(injections)
    before, after = down_intervals(base), down_intervals(trace)
    for failure in injected:
        node, repair = failure.node, failure.repair
        assert node is not None
        assert repair is not None
        assert tiers[node] == failure.tier
        assert not any(a <= failure.time < b for a, b in before.get(node, []))
        assert any(a <= failure.time and repair <= b for a, b in after[node])
    untouched = set(tiers) - {failure.node for failure in injected}
    assert all(before.get(node) == after.get(node) for node in untouched)
    assert inject_failures(base, tiers, MODELS, injections, 8, time_scale=2.0) == (trace, injected)


def test_an_injected_failure_draws_its_node_uniformly():
    tiers = {"f0": "fog", "f1": "fog", "f2": "fog", "c": "cloud"}
    drawn = [
        inject_failures(Trace(()), tiers, MODELS, [("fog", 5.0)], seed)[1][0].node
        for seed in range(3000)
    ]
    for node in ("f0", "f1", "f2"):
        assert drawn.count(node) / 3000 == pytest.approx(1 / 3, abs=0.05)


def test_an_injected_outage_joins_the_outages_it_overlaps():
    base = Trace((Failure(100.000001, "f"), Repair(400.0, "f"), Failure(900.0, "f")))
    trace, (failure,) = inject_failures(base, {"f": "fog"}, MODELS, [("fog", 100.0)], 1)
    assert failure.node == "f"
    intervals = down_intervals(trace)["f"]
    assert intervals[0][0] == 100.0
    assert intervals[0][1] >= 400.0
    assert intervals[-1][1] == math.inf


def test_a_tier_with_no_node_up_gets_no_failure():
    tiers = {"f": "fog", "c": "cloud"}
    base = Trace((Failure(10.0, "f"),))
    injections = [("fog", 100.0), ("cloud", 200.0)]
    _, (fog, cloud) = inject_failures(base, tiers, MODELS, injections, 1)
    assert fog.to_dict() == {"tier": "fog", "time": 100.0, "node": None, "repair": None}
    assert cloud.node == "c"


def test_an_injected_outage_lasts_at_least_a_microsecond():
    trace, (failure,) = inject_failures(
        Trace(()), {"f": "fog"}, MODELS, [("fog", 100.0)], 1, time_scale=1e-12
    )
    assert (failure.time, failure.repair) == (100.0, 100.000001)
    assert down_intervals(trace) == {"f": [(100.0, 100.000001)]}


@pytest.mark.parametrize("time", [-1.0, math.inf, math.nan])
def test_an_injection_time_is_finite_and_not_negative(time: float):
    with pytest.raises(ModelError, match="injection time"):
        inject_failures(Trace(()), {"f": "fog"}, MODELS, [("fog", time)], 1)


# ---------------------------------------------------------------- arrivals at a load


def _problem() -> Problem:
    """Three tasks in a row on two nodes of two cores."""
    resources = (Resource("fog-0", 2.0, tier="fog"), Resource("cloud-0", 2.0, tier="cloud"))
    tasks = tuple(
        Task(name, (Mode(4.0, {"fog-0": 1.0}), Mode(2.0, {"cloud-0": 1.0}))) for name in "abc"
    )
    return Problem("p", tasks, resources, (Dependency("a", "b"), Dependency("b", "c")))


def _stream(count: int) -> list[Workflow]:
    return [as_workflow(_problem(), f"w{i}") for i in range(count)]


def test_a_problem_becomes_one_workflow_with_its_own_task_ids():
    workflow = as_workflow(_problem(), "job")
    assert workflow.id == "job"
    assert [task.id for task in workflow.tasks] == ["job/a", "job/b", "job/c"]
    assert {task.group for task in workflow.tasks} == {"job"}
    assert [(d.before, d.after) for d in workflow.dependencies] == [
        ("job/a", "job/b"),
        ("job/b", "job/c"),
    ]
    assert [task.modes for task in workflow.tasks] == [task.modes for task in _problem().tasks]


def test_poisson_arrivals_at_a_load_combine_the_two_functions():
    workflows, resources = _stream(5), _problem().resources
    rate, trace = poisson_arrivals_at_load(workflows, resources, 0.6, 11)
    assert rate == rate_for_load(workflows, resources, 0.6)
    assert trace == poisson_arrivals(workflows, rate, 11)


def test_recorded_times_reach_the_rate_by_thinning_or_compression():
    rng = random.Random(0)
    times = list(itertools.accumulate(rng.expovariate(10.0) for _ in range(4000)))
    rng.shuffle(times)
    thinned = times_at_rate(times, 1.0, 3)
    assert thinned.method == "thinning"
    assert thinned.ratio == pytest.approx(1.0 / thinned.observed_rate)
    assert thinned.times[0] == 0.0
    assert (len(thinned.times) - 1) / thinned.times[-1] == pytest.approx(1.0, rel=0.15)
    shifted = {time - min(times) for time in times}
    assert set(thinned.times) <= shifted
    assert thinned == times_at_rate(times, 1.0, 3)
    assert thinned != times_at_rate(times, 1.0, 4)
    compressed = times_at_rate(times, 40.0, 3)
    assert compressed.method == "time-compression"
    assert len(compressed.times) == len(times)
    assert (len(times) - 1) / compressed.times[-1] == pytest.approx(40.0)


@pytest.mark.parametrize(
    ("times", "rate", "message"),
    [
        ([1.0], 1.0, "two distinct times"),
        ([2.0, 2.0], 1.0, "two distinct times"),
        ([0.0, math.nan], 1.0, "finite"),
        ([0.0, 1.0], 0.0, "arrival rate"),
    ],
)
def test_recorded_times_refuse_bad_arguments(times, rate, message):
    with pytest.raises(ModelError, match=message):
        times_at_rate(times, rate, 1)


def test_recorded_arrivals_at_a_load_use_the_first_times():
    workflows, resources = _stream(4), _problem().resources
    times = [100.0 * i + (i % 3) for i in range(500)]
    trace, adjustment = submitted_arrivals_at_load(workflows, resources, 0.6, times, 1)
    assert adjustment.target_rate == rate_for_load(workflows, resources, 0.6)
    assert [arrival.time for arrival in trace.arrivals] == [
        round(time, 6) for time in adjustment.times[:4]
    ]
    assert [arrival.workflow.id for arrival in trace.arrivals] == ["w0", "w1", "w2", "w3"]
    with pytest.raises(ModelError, match="3 arrival times remain for 4 workflows"):
        submitted_arrivals_at_load(workflows, resources, 0.6, times[:3], 1)


def _failure_prone(**changes: Any) -> FailureProneTrace:
    """A small trace with failures, with some arguments replaced."""
    arguments: dict[str, Any] = {
        "load": 0.6,
        "window_arrivals": 20,
        "target_failures": 5.0,
        "counted_tiers": ("cloud",),
        "failure_span": 3.0,
        "injections": (("cloud", 0.2), ("fog", 0.7)),
        "arrival_seed": 1,
        "availability_seed": 2,
        "injection_seed": 3,
        **changes,
    }
    tiers = {"fog-0": "fog", "cloud-0": "cloud"}
    return failure_prone_trace(_stream(30), _problem().resources, tiers, MODELS, **arguments)


def test_a_failure_prone_trace_combines_its_parts():
    result = _failure_prone()
    assert result.arrival_horizon == 30 / result.arrival_rate
    assert result.intensity.window == 20 / result.arrival_rate
    assert result.intensity.expected_failures["cloud"] == pytest.approx(5.0)
    assert result.trace.arrivals == result.arrivals.arrivals
    assert len(result.arrivals) == 30
    failures = [event for event in result.trace.events if isinstance(event, Failure)]
    assert failures
    assert max(event.time for event in failures) < 3.0 * result.arrival_horizon
    assert result.nodes_down_at_start == sum(map(is_initial_outage, failures))
    assert [failure.time for failure in result.injected] == [
        pytest.approx(0.2 * result.arrival_horizon, abs=1e-6),
        pytest.approx(0.7 * result.arrival_horizon, abs=1e-6),
    ]
    assert json.loads(json.dumps(result.to_dict())) == result.to_dict()


def test_the_seeds_of_a_failure_prone_trace_are_separate():
    base = _failure_prone()
    assert _failure_prone() == base
    assert _failure_prone(availability_seed=9).arrivals == base.arrivals
    assert _failure_prone(availability_seed=9).trace != base.trace
    assert _failure_prone(injection_seed=9).arrivals == base.arrivals
    assert _failure_prone(arrival_seed=9).arrivals != base.arrivals


def test_the_real_time_scale_of_a_failure_prone_trace_changes_the_acceleration_only():
    hours, days = _failure_prone(), _failure_prone(real_time_scale=86400.0)
    assert days.trace == hours.trace
    assert days.intensity.time_scale == hours.intensity.time_scale
    assert days.intensity.acceleration == pytest.approx(24.0 * hours.intensity.acceleration)


def test_rescaling_a_failure_prone_trace_changes_its_failures_only():
    base, rescaled = _failure_prone(), _failure_prone(rescale=3.0)
    assert rescaled.arrivals == base.arrivals
    assert rescaled.intensity == base.intensity.rescaled(3.0)
    assert len(rescaled.trace) > len(base.trace)


@pytest.mark.parametrize("name", ["window_arrivals", "failure_span", "target_failures", "rescale"])
def test_a_failure_prone_trace_refuses_numbers_that_are_not_positive(name: str):
    with pytest.raises(ModelError, match="must be positive"):
        _failure_prone(**{name: 0.0})
