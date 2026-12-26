"""Relative percentage deviation from reference values."""

from __future__ import annotations

import random
from fractions import Fraction

import numpy as np
import pytest

from dispatchatlas.analysis.config import AnalysisConfig
from dispatchatlas.analysis.deviation import (
    arpd,
    exact_median,
    exact_relative_deviation,
    relative_deviation,
)
from dispatchatlas.core.errors import ConfigError
from tests.analysis.analysis_data import make_dataset


def test_relative_deviation_is_positive_when_worse():
    assert relative_deviation(110.0, 100.0) == pytest.approx(10.0)
    assert relative_deviation(95.0, 100.0) == pytest.approx(-5.0)
    assert relative_deviation(90.0, 100.0, "max") == pytest.approx(10.0)
    assert relative_deviation(120.0, 100.0, "max") == pytest.approx(-20.0)
    with pytest.raises(ConfigError, match="positive reference"):
        relative_deviation(1.0, 0.0)
    with pytest.raises(ConfigError, match="finite"):
        relative_deviation(float("inf"), 1.0)


def test_arpd_is_the_joint_mean_over_problems_and_runs():
    dataset = make_dataset(
        {
            "a": {"p1": [110.0, 120.0], "p2": [200.0, "failed"]},
            "b": {"p1": [100.0, 95.0], "p2": [210.0, 220.0]},
        }
    )
    config = AnalysisConfig(references={"p1": 100.0, "p2": 200.0})
    a, b = arpd(dataset, config)
    # a: 10, 20, and 0 percent over three succeeded runs of four planned.
    assert (a.solver, a.problems, a.runs, a.planned) == ("a", 2, 3, 4)
    assert (a.arpd, a.rpd_min, a.rpd_max) == pytest.approx((10.0, 0.0, 20.0))
    # b: 0, -5, 5, and 10 percent.
    assert (b.arpd, b.rpd_min, b.rpd_max) == pytest.approx((2.5, -5.0, 10.0))


def test_arpd_fails_closed_without_references():
    dataset = make_dataset({"a": {"p1": [1.0], "p2": [2.0]}})
    with pytest.raises(ConfigError, match="needs reference values"):
        arpd(dataset, AnalysisConfig())
    with pytest.raises(ConfigError, match="p2"):
        arpd(dataset, AnalysisConfig(references={"p1": 1.0}))
    with pytest.raises(ConfigError, match="positive"):
        AnalysisConfig(references={"p1": -1.0})


def test_a_solver_without_succeeded_runs_has_no_deviation():
    dataset = make_dataset({"a": {"p1": ["failed"]}, "b": {"p1": [2.0]}})
    a, _ = arpd(dataset, AnalysisConfig(references={"p1": 1.0}))
    assert (a.runs, a.planned, a.arpd, a.rpd_min) == (0, 1, None, None)


def test_arpd_leaves_out_failures_and_follows_the_sense():
    dataset = make_dataset({"a": {"p1": [110.0, "infeasible", "failed", 130.0]}})
    (row,) = arpd(dataset, AnalysisConfig(references={"p1": 100.0}))
    assert (row.runs, row.planned) == (2, 4)
    assert (row.arpd, row.rpd_min, row.rpd_max) == pytest.approx((20.0, 10.0, 30.0))
    # A larger value is better for a maximised objective, so its deviation is negative.
    (row,) = arpd(dataset, AnalysisConfig(references={"p1": 100.0}, sense="max"))
    assert (row.arpd, row.rpd_min, row.rpd_max) == pytest.approx((-20.0, -30.0, -10.0))


def test_exact_relative_deviation_equals_the_float_one_after_conversion():
    generator = random.Random(3)
    for _ in range(2000):
        reference = generator.randint(1, 5000)
        value = generator.randint(0, 2 * reference)
        for sense in ("min", "max"):
            exact = exact_relative_deviation(value, reference, sense)
            assert isinstance(exact, Fraction)
            assert float(exact) == relative_deviation(float(value), float(reference), sense)
    assert exact_relative_deviation(1233, 1230) == Fraction(300, 1230)
    assert exact_relative_deviation(1230, 1230) == 0
    assert exact_relative_deviation(90, 100, "max") == 10
    assert exact_relative_deviation(np.int64(110), np.int64(100)) == 10


@pytest.mark.parametrize(
    ("value", "reference", "match"),
    [
        (110.0, 100, "integer value"),
        (110, 100.0, "integer reference"),
        (110, Fraction(100), "integer reference"),
        (True, 100, "integer value"),
        (110, True, "integer reference"),
        (110, 0, "positive reference"),
        (110, -100, "positive reference"),
    ],
)
def test_exact_relative_deviation_refuses_non_integers_and_non_positive_references(
    value, reference, match
):
    with pytest.raises(ConfigError, match=match):
        exact_relative_deviation(value, reference)


def test_exact_median_of_odd_and_even_counts():
    assert exact_median([Fraction(3), Fraction(1, 3), Fraction(2)]) == 2
    assert exact_median([Fraction(4), Fraction(1), Fraction(3), Fraction(2)]) == Fraction(5, 2)
    assert exact_median([Fraction(7, 9)]) == Fraction(7, 9)
    # Integers are exact too, and an even count of them can have a fractional median.
    median = exact_median([1, 2])
    assert isinstance(median, Fraction)
    assert median == Fraction(3, 2)


def test_a_tie_of_two_exact_medians_is_an_exact_zero():
    # The mean of the deviations of 1231 and 1233 from 1230 is that of 1232, exactly. The
    # floating-point route need not land on the same float.
    first = exact_median(
        [exact_relative_deviation(1231, 1230), exact_relative_deviation(1233, 1230)]
    )
    second = exact_median([exact_relative_deviation(1232, 1230)])
    difference = first - second
    assert isinstance(difference, Fraction)
    assert difference == 0


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([], "at least one value"),
        ([Fraction(1), 0.5], "fractions or integers"),
        ([True], "fractions or integers"),
    ],
)
def test_exact_median_refuses_empty_and_inexact_values(values, match):
    with pytest.raises(ConfigError, match=match):
        exact_median(values)
