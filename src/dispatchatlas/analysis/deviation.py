"""Relative percentage deviation from reference values.

Scheduling benchmarks usually publish a best-known or optimal value per
instance, and results are compared on the scale-free relative percentage
deviation (RPD) from it (Vallada, Ruiz and Framinan 2015):

- ``RPD = 100 (value - reference) / reference`` for a minimised objective and
  ``100 (reference - value) / reference`` for a maximised one, so a positive
  RPD is always worse than the reference and a negative one improves on it.
- the average RPD (ARPD) of a solver is the mean over all of its runs on all
  problems together.

Only succeeded runs have a value to deviate from. Each row reports how many
of the planned runs that is, so an ARPD over few surviving runs is visible as
such.

When values and references are integers, as makespans and their bounds
usually are, :func:`exact_relative_deviation` gives the deviation as a
:class:`~fractions.Fraction`, and :func:`exact_median` the median of such
fractions. Paired differences computed from them are exact, so two equal
medians differ by exactly zero, which stays an exact zero when the
differences are converted to floats for a rank test.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Rational
from typing import SupportsIndex

from dispatchatlas.analysis._scope import resolve_scope
from dispatchatlas.analysis.config import AnalysisConfig
from dispatchatlas.analysis.dataset import Dataset
from dispatchatlas.analysis.stats.ranks import Sense, check_sense
from dispatchatlas.core.errors import ConfigError

__all__ = [
    "DeviationRow",
    "arpd",
    "exact_median",
    "exact_relative_deviation",
    "relative_deviation",
]


@dataclass(frozen=True, slots=True)
class DeviationRow:
    """The average relative percentage deviation of one solver.

    Attributes:
        solver: Solver name.
        problems: Problems with at least one succeeded run.
        runs: Succeeded runs, whose deviations are averaged.
        planned: Planned runs.
        arpd: Mean deviation over the succeeded runs, in percent, or
            ``None`` without one.
        rpd_min: Smallest deviation.
        rpd_max: Largest deviation.
    """

    solver: str
    problems: int
    runs: int
    planned: int
    arpd: float | None
    rpd_min: float | None
    rpd_max: float | None


def relative_deviation(value: float, reference: float, sense: Sense = "min") -> float:
    """Return the relative percentage deviation of a value from a reference.

    Args:
        value: The objective value.
        reference: The reference value, such as the best known, positive.
        sense: Whether the objective is minimised or maximised.

    Returns:
        The deviation in percent, positive when worse than the reference.

    Raises:
        ConfigError: If the reference is not positive or a value is not finite.
    """
    orientation = check_sense(sense)
    if not (math.isfinite(value) and math.isfinite(reference)):
        raise ConfigError("a relative deviation needs finite values")
    if reference <= 0.0:
        raise ConfigError(f"a relative deviation needs a positive reference, got {reference!r}")
    difference = value - reference if orientation == "min" else reference - value
    return 100.0 * difference / reference


def exact_relative_deviation(
    value: SupportsIndex, reference: SupportsIndex, sense: Sense = "min"
) -> Fraction:
    """Return the relative percentage deviation of an integer from an integer reference, exactly.

    The deviation is that of :func:`relative_deviation`,
    ``100 (value - reference) / reference`` for a minimised objective and
    ``100 (reference - value) / reference`` for a maximised one, kept as a
    fraction of integers, so it carries no rounding. Converted to a float it
    equals :func:`relative_deviation` of the same arguments.

    Args:
        value: The objective value, an integer such as a makespan. NumPy
            integers are accepted.
        reference: The reference value, such as the best-known bound, a
            positive integer.
        sense: Whether the objective is minimised or maximised.

    Returns:
        The deviation in percent, positive when worse than the reference.

    Raises:
        ConfigError: If either value is not an integer (a bool is not one), or
            the reference is not positive.
    """
    orientation = check_sense(sense)
    number = _integer(value, "value")
    base = _integer(reference, "reference")
    if base < 1:
        raise ConfigError(f"a relative deviation needs a positive reference, got {base!r}")
    difference = number - base if orientation == "min" else base - number
    return Fraction(100 * difference, base)


def exact_median(values: Iterable[Fraction | int]) -> Fraction:
    """Return the median of exact values as a fraction.

    The median is the middle value of the sorted values, or the mean of the
    two middle ones when their number is even, computed in fractions, so it
    is exact. Two samples with the same median give medians whose difference
    is exactly zero.

    Args:
        values: Fractions or integers, at least one. Floats are refused,
            since they would make the median inexact.

    Returns:
        The median.

    Raises:
        ConfigError: If there is no value, or a value is not a fraction or an
            integer (a bool is not one).
    """
    exact: list[Fraction] = []
    for number in values:
        if isinstance(number, bool) or not isinstance(number, Rational):
            raise ConfigError(f"an exact median needs fractions or integers, got {number!r}")
        exact.append(Fraction(number.numerator, number.denominator))
    if not exact:
        raise ConfigError("a median needs at least one value")
    ordered = sorted(exact)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _integer(number: object, name: str) -> int:
    """Return an integer, refusing bools and anything that is not an integer."""
    if isinstance(number, bool) or not isinstance(number, Integral):
        raise ConfigError(f"an exact relative deviation needs an integer {name}, got {number!r}")
    return int(number)


def arpd(dataset: Dataset, config: AnalysisConfig) -> tuple[DeviationRow, ...]:
    """Return the average relative percentage deviation of every solver.

    Args:
        dataset: The experiment's runs.
        config: The analysis settings. ``references`` must give a value for
            every analysed problem.

    Returns:
        One row per analysed solver, in experiment order.

    Raises:
        ConfigError: If the configuration has no references or lacks one
            for an analysed problem, or the scope cannot be resolved.
    """
    if config.references is None:
        raise ConfigError("the relative percentage deviation needs reference values")
    scope = resolve_scope(dataset, config)
    missing = [
        problem.id for problem in scope.dataset.problems if problem.id not in config.references
    ]
    if missing:
        raise ConfigError("no reference value for problems: " + ", ".join(missing))
    rows = []
    for entry in scope.dataset.solvers:
        deviations: list[float] = []
        solved: set[str] = set()
        planned = 0
        for run in scope.dataset.runs:
            if run.solver != entry.name:
                continue
            planned += 1
            value = run.value(scope.objective)
            if not run.succeeded or value is None:
                continue
            deviations.append(
                relative_deviation(value, config.references[run.problem], scope.sense)
            )
            solved.add(run.problem)
        rows.append(
            DeviationRow(
                solver=entry.name,
                problems=len(solved),
                runs=len(deviations),
                planned=planned,
                arpd=math.fsum(deviations) / len(deviations) if deviations else None,
                rpd_min=min(deviations) if deviations else None,
                rpd_max=max(deviations) if deviations else None,
            )
        )
    return tuple(rows)
