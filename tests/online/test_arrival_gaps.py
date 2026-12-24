"""The gaps between arrivals: hand cases, simple sums, and simulated Poisson processes."""

from __future__ import annotations

import json
import math
import random
import statistics
from itertools import pairwise
from typing import Any

import numpy as np
import pytest

from dispatchatlas.core.errors import ModelError
from dispatchatlas.online.arrival_gaps import arrival_gaps


def _column(rows: list[dict[str, Any]], name: str) -> list[Any]:
    return [row[name] for row in rows]


def _poisson(seed: int, rate: float, count: int) -> list[int]:
    """The arrivals of a Poisson process of ``rate`` per unit, cut to whole units."""
    rng = random.Random(seed)
    now, times = 0.0, []
    for _ in range(count):
        now += rng.expovariate(rate)
        times.append(math.floor(now))
    return times


def test_the_estimates_by_hand():
    # Sorted: 0, 0, 1, 3, 10, 11, 20, 30, with gaps 0, 1, 2, 7, 1, 9, 10.
    out = arrival_gaps(
        [11, 0, 0, 1, 3, 10, 20, 30], windows=(10, 15, 16), grid=(0, 1, 2, 3, 10, 11)
    )
    assert out["arrivals"] == 8
    assert out["mean_gap"] == pytest.approx(30 / 7)
    # Windows of 10 hold 4, 2 and 1 arrivals: mean 7 / 3 and sample variance 7 / 3. Windows of 15
    # hold 6 and 1: mean 3.5 and sample variance 12.5. Only one window of 16 is whole.
    assert _column(out["dispersion"], "window") == [10, 15, 16]
    assert _column(out["dispersion"], "index") == [
        pytest.approx(1.0),
        pytest.approx(12.5 / 3.5),
        None,
    ]
    assert _column(out["dispersion"], "poisson") == [1.0, 1.0, 1.0]
    # One gap of 0 among 7, two of 1 among 6, one of 2 among 4, none of 3 among 3, and the longest.
    assert _column(out["hazard"], "gap") == [0, 1, 2, 3, 10, 11]
    assert _column(out["hazard"], "gaps_at_least") == [7, 6, 4, 3, 1, 0]
    assert _column(out["hazard"], "hazard") == [
        pytest.approx(1 / 7),
        pytest.approx(2 / 6),
        pytest.approx(1 / 4),
        0.0,
        1.0,
        None,
    ]


def test_the_windows_begin_at_the_first_arrival():
    times = [2, 5, 6, 9, 14, 15, 22]
    assert arrival_gaps(times, (5,), (0, 3)) == arrival_gaps(
        [t + 1000 for t in times], (5,), (0, 3)
    )


def test_evenly_spaced_arrivals_have_no_dispersion_and_one_gap():
    out = arrival_gaps(range(0, 402, 2), windows=(20,), grid=(1, 2))
    assert out["mean_gap"] == pytest.approx(2.0)
    assert out["dispersion"] == [{"window": 20, "index": 0.0, "poisson": 1.0}]
    assert _column(out["hazard"], "hazard") == [0.0, 1.0]


def test_the_poisson_hazard_is_that_of_times_cut_to_whole_units():
    # With a mean gap of 2, an arrival at u within its unit is the last of the unit with
    # probability exp(-(1 - u) / 2), averaged here over u by the midpoint rule.
    steps = 20_000
    last = sum(math.exp(-(1 - (k + 0.5) / steps) / 2) for k in range(steps)) / steps
    out = arrival_gaps(range(0, 402, 2), windows=(), grid=range(5))
    poisson = _column(out["hazard"], "poisson")
    assert poisson[0] == pytest.approx(1.0 - last, rel=1e-6)
    assert poisson[1:] == pytest.approx([1.0 - math.exp(-0.5)] * 4)


@pytest.mark.parametrize("rate", [0.2, 1.0, 3.0])
def test_a_simulated_poisson_process_has_the_poisson_values(rate: float):
    out = arrival_gaps(_poisson(7, rate, 60_000), windows=(5, 40), grid=range(4))
    assert out["mean_gap"] == pytest.approx(1 / rate, rel=0.02)
    for row in out["dispersion"]:
        windows = 60_000 / rate / row["window"]
        assert row["index"] == pytest.approx(1.0, abs=5 * math.sqrt(2 / windows))
    for row in out["hazard"]:
        error = math.sqrt(row["poisson"] * (1 - row["poisson"]) / row["gaps_at_least"])
        assert row["hazard"] == pytest.approx(row["poisson"], abs=5 * error)


def test_bursts_raise_the_index_and_the_hazard_of_short_gaps():
    # Bursts of five arrivals, one per unit, every 100 units on average.
    rng = random.Random(3)
    times, start = [], 0
    for _ in range(2000):
        start += rng.randint(50, 150)
        times += [start + k for k in range(5)]
    out = arrival_gaps(times, windows=(50,), grid=(1,))
    assert out["dispersion"][0]["index"] > 1.5
    assert out["hazard"][0]["hazard"] == pytest.approx(4 * 2000 / len(times), abs=1e-3)
    assert out["hazard"][0]["poisson"] < 0.06


@pytest.mark.parametrize("seed", range(5))
def test_the_estimates_agree_with_plain_counting(seed: int):
    rng = random.Random(seed)
    times = [rng.randint(0, 300) for _ in range(120)]
    windows, grid = (7, 30, 100, 200), range(12)
    out = arrival_gaps(times, windows, grid)
    ordered = sorted(times)
    gaps = [b - a for a, b in pairwise(ordered)]
    first, last = ordered[0], ordered[-1]
    for row in out["dispersion"]:
        width = row["window"]
        counts = []
        low = first
        while low + width <= last:
            counts.append(sum(low <= t < low + width for t in times))
            low += width
        expected = None
        if len(counts) > 1:
            expected = pytest.approx(statistics.variance(counts) * len(counts) / sum(counts))
        assert row["index"] == expected
    for row in out["hazard"]:
        at_least = [gap for gap in gaps if gap >= row["gap"]]
        assert row["gaps_at_least"] == len(at_least)
        assert row["hazard"] == pytest.approx(gaps.count(row["gap"]) / len(at_least))


def test_whole_floats_are_whole_numbers_and_the_result_is_json_ready():
    times = [0, 3, 4, 9, 11]
    out = arrival_gaps([float(t) for t in times], (4.0,), (1.0, 2.0))
    assert out == arrival_gaps(iter(times), iter([4]), iter([1, 2]))
    assert json.loads(json.dumps(out)) == out
    assert [type(row["window"]) for row in out["dispersion"]] == [int]
    empty = arrival_gaps(times, (), ())
    assert (empty["dispersion"], empty["hazard"]) == ([], [])


def test_an_integer_array_of_numpy_is_given_as_a_list():
    times = np.array([0, 3, 4, 9, 11])
    with pytest.raises(ModelError, match="an arrival time must be a number"):
        arrival_gaps(times, (4,), (1,))
    assert arrival_gaps(times.tolist(), (4,), (1,)) == arrival_gaps([0, 3, 4, 9, 11], (4,), (1,))


@pytest.mark.parametrize("times", [[], [5], [5, 5]])
def test_arrivals_without_two_times_are_refused(times: list[int]):
    with pytest.raises(ModelError, match="two arrivals at different times"):
        arrival_gaps(times, (10,), (0,))


@pytest.mark.parametrize(
    ("times", "windows", "grid", "message"),
    [
        ([0, 1.5], (1,), (0,), r"an arrival time must be a whole number, got 1\.5"),
        ([0, math.nan], (1,), (0,), "an arrival time must be finite"),
        ([0, "1"], (1,), (0,), "an arrival time must be a number"),
        ([0, 2], (0,), (0,), "a window must be at least 1, got 0"),
        ([0, 2], (0.5,), (0,), r"a window must be a whole number, got 0\.5"),
        ([0, 2], (True,), (0,), "a window must be a number"),
        ([0, 2], (1,), (-1,), "a gap of the grid must be at least 0, got -1"),
        ([0, 2], (1,), (0.25,), r"a gap of the grid must be a whole number, got 0\.25"),
    ],
)
def test_values_that_are_not_whole_or_too_small_are_refused(
    times: list[Any], windows: tuple[Any, ...], grid: tuple[Any, ...], message: str
):
    with pytest.raises(ModelError, match=message):
        arrival_gaps(times, windows, grid)


def test_the_windows_and_the_grid_have_no_default():
    with pytest.raises(TypeError, match="'windows' and 'grid'"):
        arrival_gaps([0, 1])  # type: ignore[call-arg]
