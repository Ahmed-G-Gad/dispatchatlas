"""Paired contrasts of a family, each read from its signed-rank interval against a margin.

A contrast compares two treatments by paired differences, oriented so that a positive difference
favours the first of them. The analyst fixes a margin, the largest difference too small to matter,
and the interval of the Hodges-Lehmann shift then answers three questions at once: whether the
shift lies above the margin, above zero, or inside the margin on both sides. The interval is
:func:`~dispatchatlas.analysis.stats.location.signed_rank_interval` with Pratt's treatment of
zeros, under which it agrees with the two one-sided tests of equivalence at the same level.

A family of ``m`` contrasts keeps its level ``alpha`` by Bonferroni's inequality (Dunn 1961): each
one-sided bound is taken at ``alpha / m``, so each interval has the confidence ``1 - 2 alpha / m``.

- :func:`simultaneous_confidence` returns that confidence.
- :func:`interval_decision` reads the two bounds of an interval against a margin as one of five
  decisions.
- :func:`group_median_interval` returns the interval of the medians of grouped differences, such as
  one median per problem instance, and whether it supports a shift above the margin.
- :func:`paired_contrast` returns the interval of one contrast, the p-values of the three one-sided
  questions, the interval of the group medians and the decision.
- :func:`contrast_family` reads every contrast of a family and returns p-values adjusted by Holm's
  correction (Holm 1979) beside the decisions, which do not use them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Literal

from dispatchatlas.analysis.stats._checks import check_level, check_margin
from dispatchatlas.analysis.stats.corrections import adjust_p_values
from dispatchatlas.analysis.stats.equivalence import tost_signed_rank
from dispatchatlas.analysis.stats.location import (
    SignedRankInterval,
    median_range,
    signed_rank_interval,
)
from dispatchatlas.analysis.stats.nonparametric import wilcoxon_signed_rank
from dispatchatlas.core.errors import ConfigError

__all__ = [
    "ContrastFamily",
    "ContrastPValues",
    "Differences",
    "GroupMedianInterval",
    "IntervalDecision",
    "PairedContrast",
    "contrast_family",
    "group_median_interval",
    "interval_decision",
    "paired_contrast",
    "simultaneous_confidence",
]

type IntervalDecision = Literal[
    "above-margin", "direction", "equivalence", "opposite", "inconclusive"
]
"""What an interval shows against a margin. See :func:`interval_decision` for each rule."""

type Differences = Sequence[float] | Mapping[str, Sequence[float]]
"""Paired differences, as one sequence or as one sequence per named group."""


@dataclass(frozen=True, slots=True)
class ContrastPValues:
    """The p-values of the three one-sided questions that a contrast asks.

    Attributes:
        above_margin: p-value of the signed-rank test whose null hypothesis is that the shift is
            at most the margin.
        above_zero: p-value of the signed-rank test whose null hypothesis is that the shift is at
            most zero.
        equivalence: p-value of the two one-sided signed-rank tests, whose null hypothesis is that
            the shift lies outside the margin on either side.
    """

    above_margin: float
    above_zero: float
    equivalence: float


@dataclass(frozen=True, slots=True)
class GroupMedianInterval:
    """The signed-rank interval of the medians of grouped differences.

    Attributes:
        medians: The median of each group's differences, in the order of the groups.
        interval: The Hodges-Lehmann shift of the medians and its interval.
        supported: Whether the interval lies above zero and the shift above the margin.
    """

    medians: tuple[float, ...]
    interval: SignedRankInterval
    supported: bool


@dataclass(frozen=True, slots=True)
class PairedContrast:
    """One contrast, read from the interval of its paired differences.

    Attributes:
        name: The label of the contrast.
        margin: The largest difference too small to matter, in the units of the differences.
        interval: The Hodges-Lehmann shift of all differences and its interval.
        p_values: The unadjusted p-values of the three one-sided questions.
        groups: The interval of the group medians, or ``None`` for differences without groups.
        decision: The reading of ``interval`` by :func:`interval_decision`.
    """

    name: str
    margin: float
    interval: SignedRankInterval
    p_values: ContrastPValues
    groups: GroupMedianInterval | None
    decision: IntervalDecision


@dataclass(frozen=True, slots=True)
class ContrastFamily:
    """The contrasts of a family, read at one simultaneous confidence.

    Attributes:
        alpha: The level of the family.
        confidence: The confidence of every interval, from :func:`simultaneous_confidence`.
        contrasts: The contrasts, in the order given.
        holm: The p-values of each contrast adjusted by Holm's correction, in the same order. Each
            of the three questions is corrected on its own over the contrasts of the family. The
            decisions do not use them.
    """

    alpha: float
    confidence: float
    contrasts: tuple[PairedContrast, ...]
    holm: tuple[ContrastPValues, ...]


def simultaneous_confidence(alpha: float, comparisons: int) -> float:
    """Return the confidence at which the intervals of a family keep its level.

    The confidence is ``1 - 2 alpha / comparisons``. Each of the two bounds of an interval is a
    one-sided confidence bound at the level ``alpha / comparisons``. By Bonferroni's inequality,
    the probability that some lower bound of the family lies above its true shift is then at most
    ``alpha``, and the same holds for the upper bounds (Dunn 1961).

    Args:
        alpha: The level of the family, strictly between 0 and 0.5.
        comparisons: Number of comparisons that share the level, at least 1.

    Returns:
        The confidence of each interval.

    Raises:
        ConfigError: If ``alpha`` is outside its range or ``comparisons`` is not a positive
            integer.
    """
    level = check_level(alpha, 0.5)
    if isinstance(comparisons, bool) or not isinstance(comparisons, int) or comparisons < 1:
        raise ConfigError(
            f"the number of comparisons must be a positive integer, got {comparisons!r}"
        )
    return 1.0 - 2.0 * level / comparisons


def interval_decision(
    low: float, high: float, margin: float, *, supported: bool
) -> IntervalDecision:
    """Return what an interval of a shift shows against a margin.

    The rules apply in this order:

    - ``"above-margin"``: ``low`` is above the margin and ``supported`` is true. The shift is
      shown to be too large to ignore.
    - ``"direction"``: ``low`` is above the margin without that support, or ``low`` is above zero
      and ``high`` is at least the margin. The shift is shown to be positive and may be too small
      to matter.
    - ``"equivalence"``: both bounds lie strictly inside ``(-margin, margin)``. The shift is shown
      to be too small to matter, whatever its sign, so an interval inside ``(-margin, 0)`` reads
      as equivalence and not as an opposite shift.
    - ``"opposite"``: ``high`` is below zero. The shift is shown to be negative and may be too
      large to ignore.
    - ``"inconclusive"``: none of the above.

    Args:
        low: The lower bound of the interval, possibly ``-inf``.
        high: The upper bound of the interval, possibly ``inf`` and at least ``low``.
        margin: The largest shift too small to matter, positive and finite.
        supported: Whether a second reading of the data supports a shift above the margin, such as
            :attr:`GroupMedianInterval.supported`. Without one, pass ``False`` to read the
            interval at most as ``"direction"``, or ``True`` to let the interval decide alone.

    Returns:
        The decision.

    Raises:
        ConfigError: If the margin is not positive and finite, a bound is NaN, or ``low`` is above
            ``high``.
    """
    bound = check_margin(margin)
    if not low <= high:
        raise ConfigError(f"the bounds {low!r} and {high!r} form no interval")
    if low > bound:
        return "above-margin" if supported else "direction"
    if low > 0.0 and high >= bound:
        return "direction"
    if -bound < low and high < bound:
        return "equivalence"
    if high < 0.0:
        return "opposite"
    return "inconclusive"


def group_median_interval(
    groups: Mapping[str, Sequence[float]],
    margin: float,
    confidence: float,
    *,
    exact: bool = False,
) -> GroupMedianInterval:
    """Return the signed-rank interval of the medians of grouped differences.

    Repeated runs on one problem instance are not independent evidence about other instances. The
    median of each group reduces them to one value per instance, and the interval of those medians
    describes the shift over instances. It supports a shift above the margin when its lower bound
    is above zero and its Hodges-Lehmann shift is above the margin.

    Args:
        groups: The finite paired differences of each group, at least one group and at least one
            difference in each.
        margin: The largest shift too small to matter, positive and finite.
        confidence: The confidence of the interval, strictly between 0 and 1.
        exact: Use the exact null at any number of groups, as in
            :func:`~dispatchatlas.analysis.stats.location.signed_rank_interval`.

    Returns:
        The medians, their interval, and whether it supports a shift above the margin.

    Raises:
        ConfigError: If there is no group, a group is empty, a difference is not a finite number,
            or the margin or the confidence is outside its range.
    """
    bound = check_margin(margin)
    if not groups:
        raise ConfigError("an interval of group medians needs at least one group")
    empty = [name for name, values in groups.items() if len(values) == 0]
    if empty:
        raise ConfigError(f"the groups {empty} have no paired difference")
    medians = tuple(median_range(values).median for values in groups.values())
    interval = signed_rank_interval(medians, confidence, exact=exact)
    return GroupMedianInterval(
        medians=medians,
        interval=interval,
        supported=interval.low > 0.0 and interval.shift > bound,
    )


def paired_contrast(
    name: str,
    differences: Differences,
    margin: float,
    confidence: float,
    *,
    exact: bool = False,
) -> PairedContrast:
    """Read one contrast from the signed-rank interval of its paired differences.

    The interval and the p-values are taken over all differences together. For grouped
    differences, :func:`group_median_interval` at the same confidence gives the support that the
    decision ``"above-margin"`` needs. Differences without groups have no such support, so their
    decision is at most ``"direction"``. All tests use Pratt's treatment of zeros. At
    ``confidence = 1 - 2 a``, the lower bound of the interval lies above zero, or above the margin,
    when the test of that question rejects at the level ``a``, and the interval lies inside the
    margin when the equivalence test does. A bound equal to zero or to the margin is the one
    exception, as :func:`~dispatchatlas.analysis.stats.location.signed_rank_interval` explains.

    Args:
        name: The label of the contrast.
        differences: One finite difference per pair, at least one, positive where the
            first treatment is better. A mapping holds them by group, such as the problem
            instance.
        margin: The largest shift too small to matter, positive and finite, in the units of the
            differences.
        confidence: The confidence of both intervals, strictly between 0 and 1. For a contrast of
            a family, see :func:`simultaneous_confidence`.
        exact: Use the exact null at any number of pairs, as in
            :func:`~dispatchatlas.analysis.stats.nonparametric.wilcoxon_signed_rank`.

    Returns:
        The interval, the p-values, the interval of the group medians, and the decision.

    Raises:
        ConfigError: If there is no difference, a group is empty, a difference is not a finite
            number, or the margin or the confidence is outside its range.
    """
    bound = check_margin(margin)
    groups: GroupMedianInterval | None = None
    if isinstance(differences, Mapping):
        groups = group_median_interval(differences, bound, confidence, exact=exact)
        values = list(chain.from_iterable(differences.values()))
    else:
        values = list(differences)
    if not values:
        raise ConfigError(f"the contrast {name!r} has no paired difference")
    interval = signed_rank_interval(values, confidence, exact=exact)
    return PairedContrast(
        name=name,
        margin=bound,
        interval=interval,
        p_values=ContrastPValues(
            above_margin=_above(values, bound, exact=exact),
            above_zero=_above(values, 0.0, exact=exact),
            equivalence=tost_signed_rank(values, bound, exact=exact).p_value,
        ),
        groups=groups,
        decision=interval_decision(
            interval.low,
            interval.high,
            bound,
            supported=groups is not None and groups.supported,
        ),
    )


def contrast_family(
    contrasts: Mapping[str, Differences],
    margin: float,
    alpha: float,
    *,
    exact: bool = False,
) -> ContrastFamily:
    """Read every contrast of a family at the confidence that keeps the level of the family.

    Each contrast is read by :func:`paired_contrast` at the confidence that
    :func:`simultaneous_confidence` gives for the number of contrasts. Holm's correction rejects
    at least as often as Bonferroni's at the same level, so the adjusted p-values returned beside
    can fall below ``alpha`` for a contrast whose interval does not decide.

    Args:
        contrasts: The paired differences of each contrast by its name, at least one contrast.
        margin: The largest shift too small to matter, positive and finite, the same for every
            contrast.
        alpha: The level of the family, strictly between 0 and 0.5.
        exact: Use the exact null at any number of pairs, as in :func:`paired_contrast`.

    Returns:
        The contrasts and their p-values adjusted by Holm's correction, in the order given.

    Raises:
        ConfigError: If there is no contrast, or a contrast, the margin, or the level is invalid.
    """
    if not contrasts:
        raise ConfigError("a family needs at least one contrast")
    confidence = simultaneous_confidence(alpha, len(contrasts))
    read = tuple(
        paired_contrast(name, differences, margin, confidence, exact=exact)
        for name, differences in contrasts.items()
    )
    above_margin = adjust_p_values([c.p_values.above_margin for c in read], method="holm")
    above_zero = adjust_p_values([c.p_values.above_zero for c in read], method="holm")
    equivalence = adjust_p_values([c.p_values.equivalence for c in read], method="holm")
    return ContrastFamily(
        alpha=float(alpha),
        confidence=confidence,
        contrasts=read,
        holm=tuple(
            ContrastPValues(*adjusted)
            for adjusted in zip(above_margin, above_zero, equivalence, strict=True)
        ),
    )


def _above(values: Sequence[float], shift: float, *, exact: bool) -> float:
    """Return the p-value of the one-sided test that the centre of the values is above a shift."""
    return wilcoxon_signed_rank(
        [value - shift for value in values],
        alternative="greater",
        zero_method="pratt",
        exact=exact,
    ).p_value
