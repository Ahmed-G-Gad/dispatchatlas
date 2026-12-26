"""Paired contrasts of a family: the level, the five decisions, the group medians, and Holm.

The expected p-values of the small samples are counted by hand: under the null hypothesis the
2^n assignments of signs to n ranks are equally likely, and n positive differences are the most
extreme one.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import FrozenInstanceError

import pytest

from dispatchatlas.analysis.stats.contrasts import (
    ContrastPValues,
    contrast_family,
    group_median_interval,
    interval_decision,
    paired_contrast,
    simultaneous_confidence,
)
from dispatchatlas.analysis.stats.equivalence import tost_signed_rank
from dispatchatlas.analysis.stats.location import signed_rank_interval
from dispatchatlas.analysis.stats.nonparametric import WILCOXON_EXACT_LIMIT, wilcoxon_signed_rank
from dispatchatlas.core.errors import ConfigError


def _spread(centre: float, width: float, count: int) -> list[float]:
    """Return distinct values evenly spread over ``centre +- width``."""
    return [centre - width + 2.0 * width * i / (count - 1) for i in range(count)]


def _grouped(values: list[float], size: int) -> dict[str, list[float]]:
    """Return the values in consecutive groups of ``size``."""
    return {f"g{k}": values[size * k : size * (k + 1)] for k in range(len(values) // size)}


# -------------------------------------------------------------------- the level


def test_the_confidence_shares_the_level_among_the_comparisons():
    assert simultaneous_confidence(0.05, 1) == pytest.approx(0.90)
    assert simultaneous_confidence(0.05, 4) == pytest.approx(0.975)
    assert simultaneous_confidence(0.10, 4) == pytest.approx(0.95)


@pytest.mark.parametrize("comparisons", [0, -1, 1.0, True])
def test_a_number_of_comparisons_that_is_not_a_positive_integer_is_refused(comparisons):
    with pytest.raises(ConfigError, match="positive integer"):
        simultaneous_confidence(0.05, comparisons)


@pytest.mark.parametrize("alpha", [0.0, 0.5, -0.1, math.nan, True])
def test_a_level_outside_its_range_is_refused(alpha):
    with pytest.raises(ConfigError, match="alpha"):
        simultaneous_confidence(alpha, 3)


# -------------------------------------------------------------------- the decision


@pytest.mark.parametrize(
    ("low", "high", "supported", "decision"),
    [
        (1.1, 2.0, True, "above-margin"),
        (1.1, 2.0, False, "direction"),
        (1.0, 2.0, True, "direction"),  # a bound equal to the margin is not above it
        (0.1, 1.0, True, "direction"),
        (0.1, 0.9, True, "equivalence"),  # positive and too small to matter
        (-0.9, 0.9, False, "equivalence"),
        (-0.9, -0.1, False, "equivalence"),  # equivalence comes before the opposite sign
        (-1.0, -0.1, False, "opposite"),
        (-math.inf, -2.0, False, "opposite"),
        (-1.0, 0.5, True, "inconclusive"),
        (0.0, 1.0, True, "inconclusive"),
        (-math.inf, math.inf, True, "inconclusive"),
    ],
)
def test_the_decision_of_an_interval_at_a_margin_of_one(low, high, supported, decision):
    assert interval_decision(low, high, 1.0, supported=supported) == decision


@pytest.mark.parametrize(
    ("low", "high"), [(math.nan, 1.0), (0.0, math.nan), (math.nan, math.nan), (2.0, 1.5)]
)
def test_bounds_that_form_no_interval_are_refused(low, high):
    with pytest.raises(ConfigError, match="no interval"):
        interval_decision(low, high, 1.0, supported=False)


@pytest.mark.parametrize("margin", [0.0, -1.0, math.inf, math.nan, True])
def test_a_margin_that_is_not_positive_and_finite_is_refused(margin):
    with pytest.raises(ConfigError, match="margin"):
        interval_decision(0.0, 1.0, margin, supported=False)
    with pytest.raises(ConfigError, match="margin"):
        group_median_interval({"a": [1.0]}, margin, 0.9)
    with pytest.raises(ConfigError, match="margin"):
        paired_contrast("x", [1.0], margin, 0.9)


# -------------------------------------------------------------------- one contrast


def test_a_contrast_holds_the_interval_and_the_tests_of_its_differences():
    values = _spread(1.3, 2.0, 25)
    read = paired_contrast("x", values, 1.0, 0.95)
    assert read.name == "x"
    assert read.margin == 1.0
    assert read.interval == signed_rank_interval(values, 0.95)
    assert read.p_values == ContrastPValues(
        above_margin=wilcoxon_signed_rank(
            [value - 1.0 for value in values], alternative="greater", zero_method="pratt"
        ).p_value,
        above_zero=wilcoxon_signed_rank(values, alternative="greater", zero_method="pratt").p_value,
        equivalence=tost_signed_rank(values, 1.0).p_value,
    )
    assert read.groups is None
    with pytest.raises(FrozenInstanceError):
        read.name = "y"  # type: ignore[misc]


def test_the_p_values_of_six_differences_above_the_margin():
    # All six differences are above 1, so W+ is the largest sum in both tests of a shift: one of
    # the 64 assignments. For equivalence the lower test gives 1/64 as well, and the upper test,
    # which looks for a small W+, gives 1.
    read = paired_contrast("x", [2.0, 2.5, 3.1, 3.6, 4.2, 4.9], 1.0, 0.9)
    assert read.p_values == ContrastPValues(1 / 64, 1 / 64, 1.0)


def test_the_tests_of_a_contrast_rank_zeros_by_pratt():
    # The three zeros hold the ranks 1 to 3, so 3 and 4 hold the ranks 6 and 7 and sum to 13. Of
    # the 16 subsets of the ranks 4 to 7, 6 sum to 13 or more. Dropping the zeros would give 5.
    contrast = paired_contrast("x", [0.0, 0.0, 0.0, -1.0, -2.0, 3.0, 4.0], 10.0, 0.9)
    assert contrast.p_values.above_zero == 6 / 16


def test_a_clear_gain_is_above_the_margin_only_with_the_support_of_the_group_medians():
    values = _spread(3.0, 0.5, 30)
    confidence = simultaneous_confidence(0.05, 3)
    without = paired_contrast("x", values, 1.0, confidence)
    grouped = paired_contrast("x", _grouped(values, 3), 1.0, confidence)
    assert without.decision == "direction"
    assert grouped.decision == "above-margin"
    assert grouped.interval == without.interval
    assert grouped.p_values == without.p_values
    assert grouped.p_values.above_margin < 0.05 / 3
    assert grouped.groups == group_median_interval(_grouped(values, 3), 1.0, confidence)
    assert grouped.groups is not None
    assert grouped.groups.supported


def test_a_gain_that_most_groups_do_not_share_is_not_above_the_margin():
    # Two groups of 40 clear gains outweigh eight groups of one loss each in the pooled interval,
    # and not among the ten medians.
    groups = {f"gain{k}": _spread(3.0, 0.5, 40) for k in range(2)}
    groups |= {f"loss{k}": [-1.0 - 0.1 * k] for k in range(8)}
    read = paired_contrast("x", groups, 1.0, 0.9)
    assert read.interval.low > 1.0
    assert read.groups is not None
    assert not read.groups.supported
    assert read.decision == "direction"


@pytest.mark.parametrize(
    ("centre", "width", "decision"),
    [
        (0.0, 0.3, "equivalence"),
        (-3.0, 0.5, "opposite"),
        (0.0, 5.0, "inconclusive"),
        (1.0, 0.8, "direction"),
    ],
)
def test_the_other_decisions(centre, width, decision):
    values = _spread(centre, width, 40)
    assert paired_contrast("x", values, 1.0, 0.95).decision == decision


@pytest.mark.parametrize("centre", [-1.4, -0.6, 0.0, 0.2, 0.7, 1.1, 1.6])
def test_the_p_values_agree_with_the_bounds(centre):
    level = 0.025
    read = paired_contrast("x", _spread(centre, 0.9, 40), 1.0, 1.0 - 2.0 * level)
    low, high = read.interval.low, read.interval.high
    assert (read.p_values.above_margin < level) == (low > 1.0)
    assert (read.p_values.above_zero < level) == (low > 0.0)
    assert (read.p_values.equivalence < level) == (low > -1.0 and high < 1.0)


def test_the_exact_null_reaches_every_part_past_the_limit():
    count = WILCOXON_EXACT_LIMIT + 30
    values = _spread(2.0, 3.0, count)
    exact = paired_contrast("x", {f"g{i}": [v] for i, v in enumerate(values)}, 1.0, 0.9, exact=True)
    normal = paired_contrast("x", values, 1.0, 0.9)
    assert exact.interval == signed_rank_interval(values, 0.9, exact=True)
    assert exact.interval.pairs == count
    assert exact.groups is not None
    assert exact.groups.interval == exact.interval
    assert 0.0 < exact.p_values.above_zero < 1.0
    for question in ("above_margin", "above_zero", "equivalence"):
        difference = getattr(exact.p_values, question) - getattr(normal.p_values, question)
        assert 0.0 < abs(difference) < 0.01, question


def test_a_contrast_without_a_difference_is_refused():
    with pytest.raises(ConfigError, match="contrast 'x' has no paired difference"):
        paired_contrast("x", [], 1.0, 0.9)
    with pytest.raises(ConfigError, match="at least one group"):
        paired_contrast("x", {}, 1.0, 0.9)
    with pytest.raises(ConfigError, match=r"\['b'\] have no paired difference"):
        paired_contrast("x", {"a": [1.0], "b": []}, 1.0, 0.9)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_a_difference_that_is_not_finite_is_refused(value):
    with pytest.raises(ConfigError):
        paired_contrast("x", [1.0, value], 1.0, 0.9)
    with pytest.raises(ConfigError):
        group_median_interval({"a": [value]}, 1.0, 0.9)


# -------------------------------------------------------------------- the group medians


def test_the_group_medians_keep_the_order_of_the_groups():
    groups = {"b": [5.0, 1.0, 3.0], "a": [2.0, 4.0], "c": [7.0]}
    read = group_median_interval(groups, 1.0, 0.5)
    assert read.medians == (3.0, 3.0, 7.0)
    assert read.medians == tuple(statistics.median(values) for values in groups.values())
    assert read.interval == signed_rank_interval([3.0, 3.0, 7.0], 0.5)


def test_support_needs_an_interval_above_zero_and_a_shift_above_the_margin():
    clear = {f"g{k}": [2.0 + 0.1 * k] for k in range(8)}
    assert group_median_interval(clear, 1.0, 0.9).supported
    assert not group_median_interval(clear, 3.0, 0.9).supported  # the shift is below the margin
    few = {name: clear[name] for name in ("g0", "g1", "g2")}
    unbounded = group_median_interval(few, 1.0, 0.9)
    assert unbounded.interval.low == -math.inf  # three pairs reject nothing at 0.05
    assert not unbounded.supported


def test_support_reads_the_hodges_lehmann_shift_of_the_group_medians():
    # The median of the medians 0.1, 0.2, 1.1, 5, 6 is 1.1. The median of their 15 Walsh averages
    # is 2.6, so a margin of 2 lies between the two estimators.
    groups = {name: [value] for name, value in zip("abcde", (0.1, 0.2, 1.1, 5.0, 6.0), strict=True)}
    read = group_median_interval(groups, 2.0, 0.9)
    assert read.interval.low > 0.0
    assert read.interval.shift == pytest.approx(2.6)
    assert read.supported
    # A shift equal to the margin is not above it.
    level = {name: [1.0] for name in "abcde"}
    assert group_median_interval(level, 1.0, 0.9).interval.shift == 1.0
    assert not group_median_interval(level, 1.0, 0.9).supported


# -------------------------------------------------------------------- the family


FAMILY = {
    "a": _spread(3.0, 0.5, 30),
    "b": _spread(0.0, 0.3, 30),
    "c": _spread(-3.0, 0.5, 30),
}


def test_a_family_reads_every_contrast_at_the_shared_confidence():
    read = contrast_family(FAMILY, 1.0, 0.05)
    assert read.alpha == 0.05
    assert read.confidence == simultaneous_confidence(0.05, 3)
    assert read.contrasts == tuple(
        paired_contrast(name, values, 1.0, read.confidence) for name, values in FAMILY.items()
    )
    assert [c.decision for c in read.contrasts] == ["direction", "equivalence", "opposite"]


@pytest.mark.parametrize("question", ["above_margin", "above_zero", "equivalence"])
def test_holm_steps_down_over_the_family_for_each_question(question):
    read = contrast_family(FAMILY, 1.0, 0.05)
    p = [getattr(c.p_values, question) for c in read.contrasts]
    expected = [0.0] * 3
    running = 0.0
    for rank, i in enumerate(sorted(range(3), key=lambda i: p[i])):
        running = max(running, min(1.0, (3 - rank) * p[i]))
        expected[i] = running
    assert [getattr(adjusted, question) for adjusted in read.holm] == pytest.approx(expected)


def test_a_family_passes_the_exact_null_to_every_contrast():
    values = [0.1 * step - 1.0 for step in range(1, 61)]
    family = contrast_family({"x": values, "y": values}, 1.0, 0.1, exact=True)
    confidence = simultaneous_confidence(0.1, 2)
    expected = paired_contrast("x", values, 1.0, confidence, exact=True)
    assert family.contrasts[0] == expected
    assert expected != paired_contrast("x", values, 1.0, confidence)


def test_the_decisions_do_not_use_the_adjusted_p_values():
    # Five positive differences have the p-value 1/32, between 0.05 / 2 and 0.05. Holm multiplies
    # the larger of the two p-values by 1, so the adjusted one is below 0.05. The interval at the
    # shared confidence 0.95 cannot reject any shift with five pairs, so it decides nothing.
    read = contrast_family({"clear": FAMILY["a"], "few": [0.5, 1.5, 2.5, 3.5, 4.5]}, 1.0, 0.05)
    few = read.contrasts[1]
    assert few.p_values.above_zero == 1 / 32
    assert read.holm[1].above_zero == 1 / 32
    assert few.interval.low == -math.inf
    assert few.decision == "inconclusive"


def test_an_empty_family_is_refused():
    with pytest.raises(ConfigError, match="at least one contrast"):
        contrast_family({}, 1.0, 0.05)
