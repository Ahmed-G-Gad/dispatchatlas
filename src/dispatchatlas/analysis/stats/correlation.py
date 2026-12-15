"""Rank correlation of paired observations.

:func:`spearman_correlation` measures how far two paired samples rise and fall together, for
example the results of two solvers that ran on the same problems with the same seeds. It is
Spearman's rank correlation coefficient: the Pearson correlation of the two samples' ranks, where
tied values share the mean of the positions they span (midranks). With midranks the coefficient
stays exact under ties, which the shortcut ``1 - 6 sum(d^2) / (n (n^2 - 1))`` over the rank
differences ``d`` does not: that shortcut holds only for untied ranks. Ties follow
:data:`~dispatchatlas.analysis.stats.ranks.TIE_TOLERANCE`, as in
:func:`~dispatchatlas.analysis.stats.ranks.midranks`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction
from numbers import Real

from dispatchatlas.analysis.stats.ranks import midranks
from dispatchatlas.core.errors import ConfigError

__all__ = ["spearman_correlation"]


def spearman_correlation(
    first: Iterable[float | Fraction], second: Iterable[float | Fraction]
) -> float | None:
    """Return Spearman's rank correlation of paired observations, or ``None`` if undefined.

    Each sample is replaced by its midranks, and the result is the Pearson correlation of the two
    rank sequences, in ``[-1, 1]``. Swapping the two samples gives the same value. A sample whose
    values all tie, a single pair included, has ranks without spread, and the correlation is then
    undefined: the function returns ``None`` rather than a number.

    Args:
        first: One value per pair. Any real numbers are accepted, exact fractions included; they
            are ranked as floats, so two values within the tie tolerance of each other tie.
            Infinite values rank above or below every finite one.
        second: The paired values, as many as ``first``.

    Returns:
        The correlation, or ``None`` when either sample is constant.

    Raises:
        ConfigError: If the samples are empty or differ in length, or a value is NaN or not a
            real number.
    """
    left = _reals(first)
    right = _reals(second)
    if len(left) != len(right):
        raise ConfigError(
            f"a rank correlation needs paired samples, got {len(left)} and {len(right)} values"
        )
    if not left:
        raise ConfigError("a rank correlation needs at least one pair")
    left_ranks = midranks(left)
    right_ranks = midranks(right)
    # Midranks average to (n + 1) / 2 exactly, and are multiples of one half.
    centre = (len(left) + 1) / 2.0
    left_spread = [rank - centre for rank in left_ranks]
    right_spread = [rank - centre for rank in right_ranks]
    left_square = math.fsum(value * value for value in left_spread)
    right_square = math.fsum(value * value for value in right_spread)
    if left_square == 0.0 or right_square == 0.0:
        return None
    product = math.fsum(a * b for a, b in zip(left_spread, right_spread, strict=True))
    correlation = product / math.sqrt(left_square * right_square)
    return max(-1.0, min(1.0, correlation))


def _reals(values: Iterable[float | Fraction]) -> list[float]:
    """Return real numbers as floats, refusing NaN and anything that is not a real number."""
    return [_real(value) for value in values]


def _real(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConfigError(f"a rank correlation needs real numbers, got {value!r}")
    number = float(value)
    if math.isnan(number):
        raise ConfigError("a rank correlation needs values that are not NaN")
    return number
