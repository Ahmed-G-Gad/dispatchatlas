"""Spearman's rank correlation with midranks.

The expected values are counted by hand in the comments, or computed with the standard library's
Pearson correlation of the midranks, so no expected value comes from the function under test.
"""

from __future__ import annotations

import math
import random
import statistics
from fractions import Fraction

import pytest

from dispatchatlas.analysis.stats.correlation import spearman_correlation
from dispatchatlas.analysis.stats.ranks import midranks
from dispatchatlas.core.errors import ConfigError


def _shortcut(first: list[float], second: list[float]) -> float:
    """The untied formula 1 - 6 sum(d^2) / (n (n^2 - 1)) on the midranks."""
    count = len(first)
    squares = sum((a - b) ** 2 for a, b in zip(midranks(first), midranks(second), strict=True))
    return 1.0 - 6.0 * squares / (count * (count * count - 1))


def _ordinal(values: list[float]) -> list[int]:
    """Ranks from 1 that break ties by position, as a rank of the sort order does."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0] * len(values)
    for position, index in enumerate(order):
        ranks[index] = position + 1
    return ranks


def test_untied_samples_match_the_shortcut_formula():
    # Ranks 1..5 and 2, 1, 4, 3, 5: d = -1, 1, -1, 1, 0, sum(d^2) = 4, rho = 1 - 24 / 120 = 0.8.
    first = [1.0, 2.0, 3.0, 4.0, 5.0]
    second = [20.0, 10.0, 40.0, 30.0, 50.0]
    assert spearman_correlation(first, second) == pytest.approx(0.8, abs=1e-15)
    assert _shortcut(first, second) == pytest.approx(0.8, abs=1e-15)


def test_tied_samples_take_averaged_ranks_which_the_shortcuts_get_wrong():
    # x = 1, 2, 2, 3 has midranks 1, 2.5, 2.5, 4. y = 1, 3, 2, 4 has ranks 1, 3, 2, 4. Both
    # average 2.5. Deviations: x -1.5, 0, 0, 1.5 and y -1.5, 0.5, -0.5, 1.5. Cross products sum
    # to 2.25 + 2.25 = 4.5, and squares sum to 4.5 for x and 5 for y. So rho = 4.5 / sqrt(22.5),
    # which is 3 / sqrt(10).
    first = [1.0, 2.0, 2.0, 3.0]
    second = [1.0, 3.0, 2.0, 4.0]
    expected = 3.0 / math.sqrt(10.0)
    assert spearman_correlation(first, second) == pytest.approx(expected, abs=1e-15)
    # The untied formula gives 1 - 6 * 0.5 / 60 = 0.95.
    assert _shortcut(first, second) == pytest.approx(0.95)
    # Ranking the sort order, which breaks the tie by position, gives 1 - 6 * 2 / 60 = 0.8.
    assert statistics.correlation(_ordinal(first), _ordinal(second)) == pytest.approx(0.8)


def test_the_value_is_the_pearson_correlation_of_the_midranks():
    generator = random.Random(7)
    for _ in range(50):
        count = generator.randint(2, 30)
        first = [float(generator.randint(0, 6)) for _ in range(count)]
        second = [float(generator.randint(0, 6)) for _ in range(count)]
        if len(set(first)) == 1 or len(set(second)) == 1:
            continue
        expected = statistics.correlation(midranks(first), midranks(second))
        assert spearman_correlation(first, second) == pytest.approx(expected, abs=1e-12)


def test_the_correlation_is_symmetric_in_its_arguments():
    generator = random.Random(11)
    for _ in range(50):
        count = generator.randint(1, 25)
        first = [float(generator.randint(-3, 3)) for _ in range(count)]
        second = [generator.gauss(0.0, 1.0) for _ in range(count)]
        assert spearman_correlation(first, second) == spearman_correlation(second, first)


def test_monotone_samples_give_one_and_minus_one():
    first = [0.5, 1.0, 7.0, 100.0]
    assert spearman_correlation(first, [1.0, 2.0, 3.0, 4.0]) == 1.0
    assert spearman_correlation(first, [4.0, 3.0, 2.0, -9.0]) == -1.0
    assert spearman_correlation([1.0, math.inf], [0.0, 1.0]) == 1.0


def test_a_constant_side_gives_no_value():
    assert spearman_correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert spearman_correlation([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) is None
    assert spearman_correlation([2.0, 2.0], [3.0, 3.0]) is None
    # A single pair has nothing to rank against.
    assert spearman_correlation([1.0], [2.0]) is None


def test_exact_fractions_are_ranked():
    first = [Fraction(100, 1230), Fraction(300, 1230), Fraction(200, 1230)]
    second = [Fraction(1, 3), Fraction(2, 3), Fraction(2, 3)]
    # Ranks 1, 3, 2 and 1, 2.5, 2.5: deviations -1, 1, 0 and -1, 0.5, 0.5, so
    # rho = 1.5 / sqrt(2 * 1.5) = sqrt(3) / 2.
    assert spearman_correlation(first, second) == pytest.approx(math.sqrt(3.0) / 2.0)


@pytest.mark.parametrize(
    ("first", "second", "match"),
    [
        ([1.0, 2.0], [1.0], "paired samples"),
        ([], [], "at least one pair"),
        ([1.0, math.nan], [1.0, 2.0], "NaN"),
        ([1.0, "2"], [1.0, 2.0], "real numbers"),
        ([True, False], [1.0, 2.0], "real numbers"),
    ],
)
def test_invalid_samples_are_refused(first, second, match):
    with pytest.raises(ConfigError, match=match):
        spearman_correlation(first, second)
