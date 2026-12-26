"""Readings of online runs: passes over budget, answered starts, recovery, and pass costs."""

from __future__ import annotations

import copy
import math
import time
from itertools import pairwise
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from dispatchatlas.core import Dependency, Mode, Task
from dispatchatlas.core.errors import ModelError, SerializationError
from dispatchatlas.online import (
    Arrival,
    Budget,
    EventHeft,
    Failure,
    OnlineEft,
    OnlineResult,
    Plan,
    PlanningClock,
    PlanningContext,
    Trace,
    Workflow,
    recovery,
    run_online,
)
from dispatchatlas.online.readings import (
    AnsweredStarts,
    OverBudgetPass,
    PassCost,
    ReferenceRecovery,
    answered_starts,
    over_budget_passes,
    pass_cost_share,
    pass_costs,
    reference_recovery,
    restricted_mean_recovery,
    restricted_mean_recovery_difference,
)
from tests.online.cases import TwoNodes, continuum_case, fork_trace

FREE = PlanningClock(rate=math.inf)
SLOW = PlanningClock(rate=1.0)  # one placement per second: every charge is visible


def _result(**records: Any) -> OnlineResult:
    """Return a run that holds the given raw records and nothing else."""
    return OnlineResult(config={}, seed=0, trace="trace", problem="problem", **records)


# ---------------------------------------------------------------- passes over budget


class _Sleeper:
    """Online EFT after a sleep, so that a measured pass exceeds a shorter budget."""

    name = "sleeper"

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def describe(self) -> dict[str, Any]:
        return {"planner": self.name}

    def plan(self, context: PlanningContext) -> Plan | None:
        time.sleep(self.seconds)
        return OnlineEft().plan(context)


@pytest.fixture(scope="module")
def measured() -> OnlineResult:
    """A measured run whose three passes each sleep for at least twice their budget."""
    return run_online(
        TwoNodes(),
        fork_trace(),
        _Sleeper(0.04),
        clock=PlanningClock("measured"),
        budget=Budget(seconds=0.02),
    )


def test_a_pass_over_budget_that_an_event_interrupts_is_still_listed():
    # Two seconds buy 2 placements. Pass 0 needs 6 and the failure at 3 interrupts it, pass 1
    # needs 3 and overruns, and pass 2 needs 2 and is adopted (see test_runner.py).
    run = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW, budget=Budget(seconds=2.0))
    read = over_budget_passes(run)
    assert read.passes == 3
    assert read.share == pytest.approx(2 / 3)
    assert read.over_budget == tuple(
        OverBudgetPass(
            index, began, outcome, 2.0, run.passes[index]["wall"], run.passes[index]["placements"]
        )
        for index, began, outcome in [(0, 0.0, "interrupted"), (1, 3.0, "overrun")]
    )
    assert len(read.over_budget) == run.summary["over_budget"] > run.summary["overrun"]
    # The charge of a work-based clock is simulated time, so no ratio to the host's seconds is
    # given.
    assert read.clock == "counted"
    assert read.median_wall_ratio is None
    assert read.max_wall_ratio is None


def test_a_measured_pass_over_budget_keeps_its_wall_time_beside_its_charge(measured):
    read = over_budget_passes(measured)
    assert read.passes == len(read.over_budget) == 3
    assert read.share == 1.0
    assert read.clock == "measured"
    for row in read.over_budget:
        assert row.charged == 0.02
        assert row.wall > row.charged
    assert read.median_wall_ratio is not None
    assert read.max_wall_ratio is not None
    assert read.max_wall_ratio >= read.median_wall_ratio > 1.0


def test_the_wall_ratios_read_only_the_passes_over_budget(measured):
    run = copy.deepcopy(measured)
    for row, (over, wall) in zip(
        run.passes, [(True, 0.03), (False, 0.01), (True, 0.05)], strict=True
    ):
        row.update(over_budget=over, wall=wall)
    read = over_budget_passes(run)
    assert [row.index for row in read.over_budget] == [0, 2]
    assert read.share == pytest.approx(2 / 3)
    assert read.median_wall_ratio == pytest.approx(2.0)
    assert read.max_wall_ratio == pytest.approx(2.5)


def test_a_run_without_a_pass_over_budget():
    run = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW)
    read = over_budget_passes(run)
    assert (read.passes, read.share, read.over_budget) == (3, 0.0, ())
    assert read.max_wall_ratio is None
    dispatcher = run_online(TwoNodes(), fork_trace(), None, clock=SLOW)
    assert over_budget_passes(dispatcher).share is None


def test_a_pass_that_lacks_a_field_is_refused_with_its_position_and_the_field():
    document = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW).to_dict()

    def changed(position: int, row: Any) -> OnlineResult:
        copied = copy.deepcopy(document)
        copied["passes"][position] = row
        return OnlineResult.from_dict(copied)

    whole = {**document["passes"][1], "over_budget": True}
    for name in ("over_budget", "index", "began", "outcome", "charged", "wall", "placements"):
        run = changed(1, {k: v for k, v in whole.items() if k != name})
        with pytest.raises(SerializationError, match=f"pass 1 has no field '{name}'"):
            over_budget_passes(run)
    with pytest.raises(SerializationError, match="pass 0 has no field 'over_budget'"):
        over_budget_passes(changed(0, "row"))
    with pytest.raises(SerializationError, match="'over_budget' of pass 1 is no bool: 'yes'"):
        over_budget_passes(changed(1, {**whole, "over_budget": "yes"}))
    with pytest.raises(SerializationError, match="'wall' of pass 1 is no number: None"):
        over_budget_passes(changed(1, {**whole, "wall": None}))


def test_a_pass_without_its_begin_is_refused_by_the_answered_starts():
    run = _answered()
    run.passes.extend([{"began": 0.0}, {"ended": 1.0}])
    with pytest.raises(SerializationError, match="pass 1 has no field 'began'"):
        answered_starts(run, 0.5)


# ---------------------------------------------------------------- answered starts


def _answered() -> OnlineResult:
    return _result(
        events=[[0.0, "arrival", "0"], [10.0, "arrival", "1"], [20.0, "failure", "n1"]],
        attempts=[
            ["a", 0, 1.0, 2.0, "finished"],  # answered, and the first event has no window
            ["b", 1, 12.0, 14.0, "finished"],  # answered, 2 after an event, window 0.5 x 10 = 5
            ["c", 0, 18.0, 19.0, "finished"],  # planned, 8 after an event
            ["d", 2, 21.0, 22.0, "lost"],  # planned, 1 after an event
        ],
        answers=[["a", 0.0, 0.0, 0.1, 0, 1.0, 1], ["b", 10.0, 10.0, 10.1, 1, 12.0, 1]],
    )


def test_the_answered_starts_overall_and_near_events():
    assert answered_starts(_answered(), 0.5) == AnsweredStarts(4, 2, 0.5, 2, 1, 0.5)


def test_the_gain_scales_the_window():
    assert answered_starts(_answered(), 0.0).near_starts == 0
    assert answered_starts(_answered(), 0.1).near_starts == 1  # a window of 1 reaches d
    assert answered_starts(_answered(), 0.8).near_starts == 3  # a window of 8 reaches c


def test_the_window_comes_from_the_times_at_which_passes_began():
    # The passes begin at 0, 1, 2 and 10 up to the event at 10, so the window there is
    # 0.5 x 10 / 3 and b at 12 is not near. The pass at 20 is not in the past of that event.
    run = _answered()
    run.passes.extend({"began": began} for began in (0.0, 1.0, 2.0, 10.0, 20.0))
    read = answered_starts(run, 0.5)
    assert (read.near_starts, read.near_answered) == (1, 0)


def test_an_answer_decides_only_its_own_task_mode_and_start():
    run = _answered()
    run.answers[0][4] = 1
    run.answers[1][5] = 12.5
    assert answered_starts(run, 0.5).answered == 0
    empty = answered_starts(_result(events=run.events), 0.5)
    assert empty == AnsweredStarts(0, 0, None, 0, 0, None)


def test_the_dispatcher_answers_every_start_and_free_planning_none():
    problem, trace = continuum_case(3)
    alone = answered_starts(run_online(problem, trace, None), 0.5)
    planned = answered_starts(run_online(problem, trace, OnlineEft(), clock=FREE), 0.5)
    assert alone.share == 1.0
    assert alone.near_share == 1.0
    assert planned.share == 0.0
    assert planned.starts > 0


@pytest.mark.parametrize("gain", [-0.1, math.inf, math.nan, True, "0.5"])
def test_a_gain_that_is_not_finite_and_non_negative_is_refused(gain):
    with pytest.raises(ModelError, match="gain"):
        answered_starts(_answered(), gain)


# ---------------------------------------------------------------- recovery


def _run(forecasts: list[list[Any]], first: float = 10.0, second: float = 12.0) -> OnlineResult:
    """Return a run of three workflows, the first two of which finish at the given times."""
    return _result(
        workflows=[["0", 0.0, first, first], ["1", 1.0, second, second - 1], ["2", 5.0, 7.0, 2.0]],
        events=[[2.0, "failure", "n1"], [20.0, "arrival", "9"]],
        forecasts=forecasts,
    )


# The cohort of the failure at 2 is workflows 0 and 1. Their planned responses just after it are 9
# and 10, so the level is 9.5.
REFERENCE = _run(
    [
        [2.0, "pre", 0.0, [[0, 8.0], [1, 10.0]]],
        [2.0, "post", 0.0, [[0, 9.0], [1, 11.0]]],
    ]
)
BEFORE = [2.0, "pre", 0.0, [[0, 8.0], [1, 10.0]]]
HIT = [2.0, "post", 0.0, [[0, 12.0], [1, 14.0]]]  # a mean response of 12.5, an excess of 3


def _settled(at: float) -> list[Any]:
    """Return a forecast with the mean response 9.75, which is within 5% of the level."""
    return [at, "post", 0.0, [[0, 9.5], [1, 11.0]]]


def _failure(run: OnlineResult, tolerance: float = 0.05) -> ReferenceRecovery:
    return reference_recovery(run, REFERENCE, horizon=10.0, tolerance=tolerance)[0]


def test_the_recovery_against_the_level_of_the_reference():
    rows = reference_recovery(_run([HIT, _settled(4.0)]), REFERENCE, horizon=10.0, tolerance=0.05)
    assert rows == [
        ReferenceRecovery(
            event=0,
            time=2.0,
            kind="failure",
            subject="n1",
            cohort=2,
            level=9.5,
            recovery_time=2.0,
            recovered=True,
            overshoot=3.0,
            degradation=6.0,
        ),
        ReferenceRecovery(event=1, time=20.0, kind="arrival", subject="9", cohort=0),
    ]


def test_the_cohort_holds_the_arriving_workflow_and_not_the_one_that_just_finished():
    # At 2, workflow 0 finishes, workflow 1 is unfinished and workflow 2 arrives.
    run = _result(
        workflows=[["0", 0.0, 2.0, 2.0], ["1", 1.0, 9.0, 8.0], ["2", 2.0, 6.0, 4.0]],
        events=[[2.0, "arrival", "2"]],
        forecasts=[[2.0, "pre", 0.0, [[1, 9.0]]], [2.0, "post", 0.0, [[1, 9.0], [2, 6.0]]]],
    )
    (row,) = reference_recovery(run, run, horizon=10.0, tolerance=0.0)
    assert row.cohort == 2
    assert row.level == (8.0 + 4.0) / 2


def test_an_event_without_a_recovery_is_censored_at_the_horizon():
    row = _failure(_run([HIT]))
    assert row.recovery_time == 10.0
    assert row.recovered is False
    assert row.degradation == pytest.approx(30.0)


def test_the_forecast_before_the_event_at_its_time_is_no_recovery():
    # The mean response before the failure is 8.5, below the level.
    assert _failure(_run([BEFORE, HIT])) == _failure(_run([HIT]))


def test_a_recovery_at_the_horizon_itself_is_not_censored():
    # Both workflows have finished by the last forecast, with the mean response 9.75. A forecast
    # lists the unfinished workflows only.
    row = _failure(_run([HIT, [12.0, "post", 0.0, []]], first=9.5, second=11.0))
    assert row.recovery_time == 10.0
    assert row.recovered is True
    assert row.degradation == pytest.approx(30.0)
    late = _failure(_run([HIT, [12.5, "post", 0.0, []]], first=9.5, second=11.0))
    assert late.recovered is False


def test_the_tolerance_moves_the_recovery():
    run = _run([HIT, _settled(4.0)])
    assert _failure(run, tolerance=0.01).recovery_time == 10.0
    assert _failure(run, tolerance=0.10).recovery_time == 2.0


def test_the_excess_holds_through_a_forecast_that_cannot_be_read():
    unread = [3.0, "adopt", 0.0, [[0, None], [1, 11.0]]]
    assert _failure(_run([HIT, unread, _settled(4.0)])) == _failure(_run([HIT, _settled(4.0)]))
    row = _failure(_run([unread]))
    assert (row.recovered, row.overshoot, row.degradation) == (False, 0.0, 0.0)


def _one_failure(forecasts: list[list[Any]]) -> OnlineResult:
    """One workflow that arrives at 0 and finishes at 10.8, and a failure at 2 with R- = 10."""
    return _result(
        workflows=[["0", 0.0, 10.8, 10.8]],
        events=[[2.0, "failure", "n1"]],
        forecasts=[[2.0, "pre", 10.0, [[0, 10.0]]], *forecasts],
        summary={"end": 11.0},
    )


def test_the_tolerance_of_the_recovery_and_a_forecast_without_a_prediction():
    hit = [2.0, "post", 12.0, [[0, 12.0]]]
    near = [4.0, "adopt", 10.4, [[0, 10.4]]]
    # Within 5% of 10 at 4, after an excess of 2 for 2 s.
    (row,) = recovery(_one_failure([hit, near]), 0.05)
    assert (row["recovered"], row["recovery_time"], row["degradation"]) == (True, 2.0, 4.0)
    # Within 1% never: 2 for 2 s and 0.4 for 7 s, up to the end at 11.
    (row,) = recovery(_one_failure([hit, near]), 0.01)
    assert (row["recovered"], row["recovery_time"]) == (False, 9.0)
    assert row["degradation"] == pytest.approx(4.0 + 0.4 * 7)
    # A forecast that cannot predict the workflow leaves no degradation.
    unread = [3.0, "adopt", None, [[0, None]]]
    (row,) = recovery(_one_failure([hit, unread, near]), 0.05)
    assert (row["recovered"], row["recovery_time"], row["degradation"]) == (True, 2.0, None)


def test_an_event_whose_level_the_reference_cannot_predict_has_no_recovery():
    reference = _run([[2.0, "post", 0.0, [[0, None], [1, 11.0]]]])
    row = reference_recovery(_run([HIT]), reference, horizon=10.0, tolerance=0.05)[0]
    assert row == ReferenceRecovery(event=0, time=2.0, kind="failure", subject="n1", cohort=2)


@pytest.mark.parametrize("seed", range(3))
def test_a_run_recovers_at_once_against_itself(seed):
    problem, trace = continuum_case(seed)
    run = run_online(problem, trace, EventHeft(), clock=FREE)
    rows = reference_recovery(run, run, horizon=trace.events[-1].time, tolerance=0.0)
    assert [(row.time, row.kind, row.subject) for row in rows] == [tuple(e) for e in run.events]
    read = [row for row in rows if row.level is not None]
    assert read
    for row in read:
        assert (row.recovery_time, row.recovered) == (0.0, True)
        assert (row.overshoot, row.degradation) == (0.0, 0.0)


def test_a_forecast_stamped_slightly_before_its_event_is_at_the_event():
    # Eight tasks of 0.1 in a chain finish at 0.7999999999999999 in floats, and the runner applies
    # the failure at 0.8 in that step. Its forecasts carry the time of the step.
    names = [f"t{k}" for k in range(9)]
    chain = Workflow(
        "w",
        tuple(Task(name, (Mode(0.1, {"n1": 1.0}), Mode(0.3, {"n2": 1.0}))) for name in names),
        tuple(Dependency(before, after) for before, after in pairwise(names)),
    )
    trace = Trace.of([Arrival(0.0, chain), Failure(0.8, "n1")])
    run = run_online(TwoNodes(), trace, OnlineEft(), clock=FREE)
    times = [row[0] for row in run.forecasts]
    assert times[-1] < 0.8
    (_, row) = reference_recovery(run, run, horizon=1.0, tolerance=0.0)
    assert row.level is not None
    assert (row.recovery_time, row.recovered) == (0.0, True)


def test_runs_of_different_traces_are_refused():
    other = OnlineResult(config={}, seed=0, trace="other", problem="problem")
    with pytest.raises(ModelError, match="both must be of one trace"):
        reference_recovery(other, REFERENCE, horizon=10.0, tolerance=0.05)


@pytest.mark.parametrize("horizon", [0.0, -1.0, math.inf, math.nan, True])
def test_a_horizon_that_is_not_positive_and_finite_is_refused(horizon):
    with pytest.raises(ModelError, match="horizon"):
        reference_recovery(REFERENCE, REFERENCE, horizon=horizon, tolerance=0.05)
    with pytest.raises(ModelError, match="horizon"):
        restricted_mean_recovery([], horizon)


def test_a_negative_tolerance_is_refused():
    with pytest.raises(ModelError, match="tolerance"):
        reference_recovery(REFERENCE, REFERENCE, horizon=1.0, tolerance=-0.1)


def _row(recovery_time: float | None, recovered: bool | None = True) -> ReferenceRecovery:
    return ReferenceRecovery(
        0, 0.0, "failure", "n1", 1, recovery_time=recovery_time, recovered=recovered
    )


def test_the_restricted_mean_caps_each_time_and_leaves_out_events_without_one():
    rows = [_row(2.0), _row(50.0), _row(10.0, recovered=False), _row(None, None)]
    assert restricted_mean_recovery(rows, 10.0) == pytest.approx(22.0 / 3)
    assert restricted_mean_recovery(rows, 4.0) == pytest.approx(10.0 / 3)


def test_the_restricted_mean_refuses_rows_that_cannot_give_it():
    with pytest.raises(ModelError, match=r"censored at 5\.0, before the horizon 10\.0"):
        restricted_mean_recovery([_row(5.0, recovered=False)], 10.0)
    with pytest.raises(ModelError, match="no event has a recovery time"):
        restricted_mean_recovery([_row(None, None)], 10.0)


def test_the_difference_of_the_restricted_means_is_in_percent_of_the_mean_gap():
    # The first run is censored at 10 and the second recovers after 2. At 0.5 arrivals per unit of
    # time the mean gap is 2, so the difference of 8 is 400% of it.
    first, second = _run([HIT]), _run([HIT, _settled(4.0)])

    def difference(a: OnlineResult, b: OnlineResult) -> float:
        return restricted_mean_recovery_difference(
            a, b, REFERENCE, horizon=10.0, tolerance=0.05, arrival_rate=0.5
        )

    assert difference(first, second) == pytest.approx(400.0)
    assert difference(second, first) == pytest.approx(-400.0)
    with pytest.raises(ModelError, match="arrival rate"):
        restricted_mean_recovery_difference(
            first, second, REFERENCE, horizon=10.0, tolerance=0.05, arrival_rate=0.0
        )


# ---------------------------------------------------------------- costs of passes

PASSES = [
    {"seed": 4, "built": 8, "assigned": 10},
    {"seed": 4, "built": 0, "assigned": 2},
    {"seed": 5, "built": 1, "assigned": 0},
]


@pytest.mark.parametrize(
    "passes", [PASSES, [SimpleNamespace(**row) for row in PASSES]], ids=["mappings", "objects"]
)
def test_the_costs_and_the_share_of_fields_over_the_passes(passes):
    assert pass_costs(passes, ["built", "assigned"]) == {
        "built": PassCost(median=1.0, total=9.0),
        "assigned": PassCost(median=2.0, total=12.0),
    }
    assert pass_cost_share(passes, "built", ["assigned"]) == pytest.approx(9 / 21)
    assert pass_cost_share(passes, "built", ["assigned", "seed"]) == pytest.approx(9 / 34)
    with pytest.raises(SerializationError, match="pass 0 has no field 'moves'"):
        pass_costs(passes, ["moves"])


@pytest.mark.parametrize("value", [None, "many", True])
def test_a_pass_cost_that_is_no_number_is_refused(value: object):
    passes = [{"built": 1}, {"built": value}]
    with pytest.raises(SerializationError, match="'built' of pass 1 is no number"):
        pass_costs(passes, ["built"])
    with pytest.raises(SerializationError, match="'built' of pass 1 is no number"):
        pass_cost_share(passes, "built", [])


def test_the_costs_accept_the_numbers_of_numpy():
    passes = [{"built": np.int64(3), "seconds": np.float64(0.5)}]
    assert pass_costs(passes, ["built", "seconds"]) == {
        "built": PassCost(median=3.0, total=3.0),
        "seconds": PassCost(median=0.5, total=0.5),
    }


def test_the_costs_of_a_run_are_those_of_its_summary():
    run = run_online(TwoNodes(), fork_trace(), OnlineEft(), clock=SLOW)
    costs = pass_costs(run.passes, ["placements"])
    assert costs["placements"].total == run.summary["pass_placements"]


def test_no_pass_has_no_median_and_no_share():
    assert pass_costs([], ["built"]) == {"built": PassCost(median=None, total=0.0)}
    assert pass_cost_share([], "built", ["assigned"]) is None
    assert pass_cost_share([{"built": 0, "assigned": 0}], "built", ["assigned"]) is None
