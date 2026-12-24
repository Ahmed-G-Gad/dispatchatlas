"""Power of the paired Wilcoxon signed-rank test, and the sample size it needs.

The pairwise comparisons test one paired difference per problem, so their
sample size is the number of problems two solvers share, not the number of
runs. Two questions follow, one for reading an experiment and one for planning
it (Campelo and Takahashi 2019): which standardized effect can ``n`` pairs
detect, and how many pairs does an effect need?

Both are answered for the test this package applies, not for an asymptotic
approximation: :func:`wilcoxon_power` simulates paired differences drawn from a
normal distribution with mean ``effect`` and standard deviation 1, so the
effect is the paired Cohen's d_z, and counts how often the two-sided test
rejects at ``alpha``. It uses the exact null distribution up to
:data:`~dispatchatlas.analysis.stats.nonparametric.WILCOXON_EXACT_LIMIT`
pairs and the continuity-corrected normal approximation above, as
:func:`~dispatchatlas.analysis.stats.nonparametric.wilcoxon_signed_rank` does
by default (not with ``exact=True``). The draws come from
``numpy.random.default_rng(seed)``, so results are reproducible, and every
effect is evaluated on the same draws, which keeps the simulated power
monotone enough to search.

With ``n`` pairs, the smallest two-sided exact p-value is ``2 / 2^n``, so
below :func:`attainable_floor` no data can reach significance at ``alpha``,
whatever the effect. :func:`detectable_effect_size` refuses such counts
instead of reporting a detectable effect that does not exist.

:func:`paired_experiment_power` plans a whole paired experiment instead of one
test on normal differences. It simulates the runs of two variants on every
instance of one or more families, rounds each run to an integer value on the
grid of the instance's integer reference, as makespans are, and reads each
family's paired differences with the one-sided exact signed-rank test of a
difference and the two one-sided signed-rank tests of equivalence within a
margin, both with Pratt's treatment of zeros and Holm's correction over the
families. The rounding produces the ties and zeros that real integer results
have, and the exact conditional null distribution handles them.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import SupportsIndex

import numpy as np
from numpy.typing import NDArray

from dispatchatlas.analysis.stats.corrections import adjust_p_values
from dispatchatlas.analysis.stats.distributions import normal_ppf
from dispatchatlas.analysis.stats.equivalence import tost_signed_rank
from dispatchatlas.analysis.stats.nonparametric import (
    WILCOXON_EXACT_LIMIT,
    wilcoxon_signed_rank,
)
from dispatchatlas.analysis.stats.ranks import ties
from dispatchatlas.core.errors import ConfigError

__all__ = [
    "ExperimentPower",
    "PowerAssessment",
    "attainable_floor",
    "detectable_effect_size",
    "paired_experiment_power",
    "required_paired_count",
    "wilcoxon_power",
]

_BLOCK_ELEMENTS = 2_000_000
"""Simulated differences held in memory at once."""

_BISECTIONS = 20
"""Halvings of the effect interval when searching the detectable effect."""


@dataclass(frozen=True, slots=True)
class PowerAssessment:
    """The smallest standardized effect a paired design detects.

    Attributes:
        pairs: Number of paired observations, such as shared problems.
        alpha: Two-sided significance level.
        power: Target probability of rejecting the null hypothesis.
        effect: Smallest paired Cohen's d_z detected with that power.
        replicates: Simulated samples per power estimate.
        seed: Seed of the simulation.
    """

    pairs: int
    alpha: float
    power: float
    effect: float
    replicates: int
    seed: int


@dataclass(frozen=True, slots=True)
class ExperimentPower:
    """The simulated decisions of a paired experiment, as shares of the families tested.

    Every share is over all simulated experiments and all their families: each
    family of each experiment counts once. A test rejects when its p-value is
    strictly below ``alpha``.

    Attributes:
        difference: Share whose one-sided signed-rank test of a difference
            rejects, unadjusted.
        holm_difference: Share whose test of a difference rejects after
            Holm's correction over the families of the experiment.
        supported: Share whose Holm-adjusted test of a difference rejects and
            whose median paired difference is at least the margin.
        equivalence: Share whose two one-sided signed-rank tests find
            equivalence within the margin, unadjusted.
        holm_equivalence: Share that finds equivalence after Holm's
            correction of the equivalence p-values over the families.
        shift: Mean of the true per-instance differences.
        sd: Run-to-run standard deviation, in percent of the reference.
        margin: The equivalence margin and the bar of support, in percent.
        runs: Runs per variant and instance.
        instances: Instances per family.
        families: Families per experiment.
        alpha: Level of every test.
        replicates: Simulated experiments.
        seed: Seed of the simulation.
    """

    difference: float
    holm_difference: float
    supported: float
    equivalence: float
    holm_equivalence: float
    shift: float
    sd: float
    margin: float
    runs: int
    instances: int
    families: int
    alpha: float
    replicates: int
    seed: int


def attainable_floor(alpha: float = 0.05) -> int:
    """Return the fewest pairs with which a two-sided Wilcoxon test can reject at ``alpha``.

    With ``n`` pairs the smallest attainable p-value is ``2 / 2^n``, reached
    when every difference has the same sign. At ``alpha = 0.05`` the floor
    is 6 pairs (``2 / 64 = 0.031``), and 5 pairs cannot go below 0.0625.

    Raises:
        ConfigError: If ``alpha`` is not strictly between 0 and 1.
    """
    _rate(alpha, "alpha")
    pairs = 1
    while 2.0 / 2.0**pairs > alpha:
        pairs += 1
    return pairs


def wilcoxon_power(
    pairs: int,
    effect: float,
    *,
    alpha: float = 0.05,
    replicates: int = 10000,
    seed: int = 0,
) -> float:
    """Return the simulated power of the two-sided Wilcoxon signed-rank test.

    Args:
        pairs: Number of paired differences, at least 1.
        effect: Mean of the normal differences, in standard deviations.
        alpha: Two-sided significance level.
        replicates: Simulated samples, at least 1.
        seed: Seed of the simulation, at least 0.

    Returns:
        The share of simulated samples the test rejects.

    Raises:
        ConfigError: If an argument is out of range.
    """
    _counts(pairs, replicates, seed)
    _rate(alpha, "alpha")
    if not math.isfinite(effect):
        raise ConfigError(f"the effect must be finite, got {effect!r}")
    threshold = _rejection_threshold(pairs, alpha)
    if threshold is None:
        return 0.0
    rejections = 0
    for block in _draws(pairs, replicates, seed):
        rejections += _rejections(block + effect, threshold)
    return rejections / replicates


def detectable_effect_size(
    pairs: int,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    replicates: int = 10000,
    seed: int = 0,
) -> PowerAssessment:
    """Return the smallest paired d_z that ``pairs`` pairs detect with the given power.

    The effect is found by bisection on :func:`wilcoxon_power`, evaluated on
    one fixed set of simulated samples.

    Args:
        pairs: Number of paired observations.
        alpha: Two-sided significance level.
        power: Target power, strictly between 0 and 1.
        replicates: Simulated samples per power estimate.
        seed: Seed of the simulation.

    Raises:
        ConfigError: If ``pairs`` is below :func:`attainable_floor`, where no
            effect is detectable, or an argument is out of range.
    """
    _counts(pairs, replicates, seed)
    _rate(alpha, "alpha")
    _rate(power, "power")
    if _rejection_threshold(pairs, alpha) is None:
        raise ConfigError(
            f"with {pairs} pairs the smallest two-sided Wilcoxon p-value is "
            f"{2.0 / 2.0**pairs:.4g}, above alpha = {alpha:g}: no effect is detectable. "
            f"At least {attainable_floor(alpha)} pairs are needed"
        )

    def simulated(effect: float) -> float:
        return wilcoxon_power(pairs, effect, alpha=alpha, replicates=replicates, seed=seed)

    low, high = 0.0, 1.0
    while simulated(high) < power:
        low, high = high, 2.0 * high
    for _ in range(_BISECTIONS):
        middle = (low + high) / 2.0
        if simulated(middle) >= power:
            high = middle
        else:
            low = middle
    return PowerAssessment(pairs, float(alpha), float(power), high, replicates, seed)


def required_paired_count(
    effect: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    replicates: int = 10000,
    seed: int = 0,
) -> int:
    """Return the number of pairs that detects a paired d_z with the given power.

    Starting from :func:`attainable_floor`, the count doubles until the
    simulated power reaches the target, and bisection then finds the
    smallest count that reaches it.

    Args:
        effect: The paired Cohen's d_z to detect, positive.
        alpha: Two-sided significance level.
        power: Target power, strictly between 0 and 1.
        replicates: Simulated samples per power estimate.
        seed: Seed of the simulation.

    Raises:
        ConfigError: If an argument is out of range.
    """
    if not (math.isfinite(effect) and effect > 0.0):
        raise ConfigError(f"the effect must be positive and finite, got {effect!r}")
    _rate(alpha, "alpha")
    _rate(power, "power")
    _counts(1, replicates, seed)

    def reaches(pairs: int) -> bool:
        return wilcoxon_power(pairs, effect, alpha=alpha, replicates=replicates, seed=seed) >= power

    low = attainable_floor(alpha)
    if reaches(low):
        return low
    high = 2 * low
    while not reaches(high):
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        if reaches(middle):
            high = middle
        else:
            low = middle
    return high


def paired_experiment_power(
    references: Sequence[SupportsIndex],
    shift: float,
    sd: float,
    *,
    margin: float,
    runs: int,
    families: int = 1,
    heterogeneity: float = 0.0,
    sd_spread: float = 0.0,
    distance: float = 0.0,
    alpha: float = 0.05,
    replicates: int = 1000,
    seed: int = 0,
) -> ExperimentPower:
    """Return the simulated power of the paired signed-rank decisions of an experiment.

    **Model.** An experiment has ``families`` independent families, each with one
    instance per entry of ``references``, and two variants that each run
    ``runs`` times on every instance. On instance ``i`` of a family, with
    reference ``U_i``, the variants' relative deviations from the reference,
    in percent, are

    - first variant: ``g_i + s_i z``,
    - second variant: ``g_i + delta_i + s_i z'``,

    with independent standard normal ``z`` and ``z'`` for every run. The
    instance's run-to-run standard deviation is
    ``s_i = sd exp(sd_spread N - sd_spread^2 / 2)``, lognormal with mean
    ``sd``. The instance's true difference is ``delta_i = shift + heterogeneity N'``,
    and the first variant's distance from the reference is
    ``g_i = distance s_i``. Each run's value is the integer nearest to
    ``U_i (1 + deviation / 100)``, halves rounded to even, so the values lie
    on the integer grid that the references set, and the instance's paired
    difference is ``D_i = 100 (m2 - m1) / U_i``, where ``m1`` and ``m2`` are
    the medians of the two variants' runs. A positive ``shift`` makes the
    second variant worse on a minimised objective. The draws come from
    ``numpy.random.default_rng(seed)`` in an order that does not depend on
    ``shift``, so experiments at different shifts share their noise.

    **Decisions.** In every family the ``D_i`` are read with:

    - the one-sided test of a difference,
      :func:`~dispatchatlas.analysis.stats.nonparametric.wilcoxon_signed_rank`
      with the alternative ``"greater"``.
    - the two one-sided tests of equivalence within ``margin``,
      :func:`~dispatchatlas.analysis.stats.equivalence.tost_signed_rank`.

    Both use Pratt's treatment of zeros and the exact (conditional) null at
    any number of instances. The p-values of each kind are adjusted over the
    families with Holm's correction
    (:func:`~dispatchatlas.analysis.stats.corrections.adjust_p_values`). A
    family *supports* a difference of at least the margin when its adjusted
    test of a difference rejects and the median of its ``D_i`` is at least
    ``margin``. Every test rejects when its p-value is strictly below
    ``alpha``.

    Each simulated experiment runs three exact tests per family, so the time
    grows with ``replicates * families`` and, through the exact null, with the
    square of the number of instances.

    Args:
        references: One positive integer reference per instance, such as the
            best-known makespan. Their number is the number of instances.
        shift: Mean of the true per-instance differences, in percent.
        sd: Mean run-to-run standard deviation, in percent, at least 0.
        margin: Equivalence margin and bar of support, in percent, positive.
        runs: Runs per variant and instance, at least 1.
        families: Independent families per experiment, at least 1.
        heterogeneity: Standard deviation of the true differences across
            instances, at least 0.
        sd_spread: Standard deviation of the logarithm of the per-instance
            run-to-run standard deviation, at least 0.
        distance: The first variant's mean deviation from the reference, in
            multiples of the instance's run-to-run standard deviation.
        alpha: Level of every test, strictly between 0 and 1.
        replicates: Simulated experiments, at least 1.
        seed: Seed of the simulation, at least 0.

    Returns:
        The shares of families whose tests reject, find equivalence, or
        support a difference, with the settings that produced them.

    Raises:
        ConfigError: If an argument is out of range.
    """
    grid = _references(references)
    _counts(1, replicates, seed)
    for what, count in (("runs", runs), ("families", families)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ConfigError(f"{what} must be an integer of at least 1, got {count!r}")
    _rate(alpha, "alpha")
    for what, value in (("the shift", shift), ("the distance", distance)):
        if not _finite_number(value):
            raise ConfigError(f"{what} must be a finite number, got {value!r}")
    for what, value in (
        ("sd", sd),
        ("heterogeneity", heterogeneity),
        ("sd_spread", sd_spread),
    ):
        if not (_finite_number(value) and value >= 0.0):
            raise ConfigError(f"{what} must be a finite number of at least 0, got {value!r}")
    if not (_finite_number(margin) and margin > 0.0):
        raise ConfigError(f"the margin must be positive and finite, got {margin!r}")

    tallies = np.zeros(5, dtype=np.int64)
    for block in _experiments(
        grid, shift, sd, runs, families, heterogeneity, sd_spread, distance, replicates, seed
    ):
        for experiment in block:
            tallies += _decisions(experiment, margin, alpha)
    total = replicates * families
    difference, holm_difference, supported, equivalence, holm_equivalence = (
        int(count) / total for count in tallies
    )
    return ExperimentPower(
        difference=difference,
        holm_difference=holm_difference,
        supported=supported,
        equivalence=equivalence,
        holm_equivalence=holm_equivalence,
        shift=float(shift),
        sd=float(sd),
        margin=float(margin),
        runs=runs,
        instances=len(grid),
        families=families,
        alpha=float(alpha),
        replicates=replicates,
        seed=seed,
    )


def _experiments(
    references: NDArray[np.float64],
    shift: float,
    sd: float,
    runs: int,
    families: int,
    heterogeneity: float,
    sd_spread: float,
    distance: float,
    replicates: int,
    seed: int,
) -> Iterator[NDArray[np.float64]]:
    """Yield the paired differences of simulated experiments.

    The shape of a block is (experiments, families, instances).

    Each block draws, in this order, the instances' standard normal effects,
    the standard normal logarithms of their spreads, and the two variants'
    standard normal run noise, so the stream does not depend on ``shift``.
    """
    generator = np.random.default_rng(seed)
    instances = len(references)
    per_experiment = families * instances * (2 * runs + 2)
    rows = max(1, _BLOCK_ELEMENTS // per_experiment)
    reference = references[None, None, :]
    for start in range(0, replicates, rows):
        count = min(rows, replicates - start)
        effects = shift + heterogeneity * generator.standard_normal((count, families, instances))
        spreads = sd * np.exp(
            sd_spread * generator.standard_normal((count, families, instances))
            - sd_spread * sd_spread / 2.0
        )
        first_noise = generator.standard_normal((count, families, instances, runs))
        second_noise = generator.standard_normal((count, families, instances, runs))
        offsets = distance * spreads
        first = np.rint(
            reference[..., None]
            * (1.0 + (offsets[..., None] + spreads[..., None] * first_noise) / 100.0)
        )
        second = np.rint(
            reference[..., None]
            * (1.0 + ((offsets + effects)[..., None] + spreads[..., None] * second_noise) / 100.0)
        )
        yield 100.0 * (np.median(second, axis=3) - np.median(first, axis=3)) / reference


def _decisions(experiment: NDArray[np.float64], margin: float, alpha: float) -> NDArray[np.int64]:
    """Count one experiment's families that reject, support, and find equivalence.

    Args:
        experiment: The paired differences, one row per family.
        margin: The equivalence margin and bar of support.
        alpha: Level of every test.

    Returns:
        The counts of unadjusted and Holm-adjusted rejections of the test of
        a difference, of support, and of unadjusted and Holm-adjusted
        equivalence, in the order of :class:`ExperimentPower`.
    """
    difference, equivalence, medians = _family_p_values(experiment, margin)
    holm_difference = adjust_p_values(difference, "holm")
    holm_equivalence = adjust_p_values(equivalence, "holm")
    supported = [
        adjusted < alpha and (median >= margin or ties(median, margin))
        for adjusted, median in zip(holm_difference, medians, strict=True)
    ]
    return np.array(
        [
            sum(p_value < alpha for p_value in difference),
            sum(p_value < alpha for p_value in holm_difference),
            sum(supported),
            sum(p_value < alpha for p_value in equivalence),
            sum(p_value < alpha for p_value in holm_equivalence),
        ],
        dtype=np.int64,
    )


def _family_p_values(
    experiment: NDArray[np.float64], margin: float
) -> tuple[list[float], list[float], list[float]]:
    """Return each family's p-values of a difference and of equivalence, and its median difference.

    The test of a difference is the one-sided exact signed-rank test with the
    alternative ``"greater"``, and the test of equivalence the two one-sided
    exact signed-rank tests within ``margin``, both with Pratt's zeros.
    """
    difference: list[float] = []
    equivalence: list[float] = []
    medians: list[float] = []
    for row in experiment:
        values = [float(value) for value in row]
        difference.append(
            wilcoxon_signed_rank(
                values, alternative="greater", zero_method="pratt", exact=True
            ).p_value
        )
        equivalence.append(
            tost_signed_rank(values, margin, zero_method="pratt", exact=True).p_value
        )
        medians.append(float(np.median(row)))
    return difference, equivalence, medians


def _references(references: Sequence[SupportsIndex]) -> NDArray[np.float64]:
    """Return the references as floats after checking that they are positive integers."""
    grid = [float(_positive_integer(value)) for value in references]
    if not grid:
        raise ConfigError("an experiment needs at least one instance, so at least one reference")
    return np.array(grid, dtype=np.float64)


def _positive_integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise ConfigError(f"every reference must be a positive integer, got {value!r}")
    return int(value)


def _finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _rejection_threshold(pairs: int, alpha: float) -> float | None:
    """Return the largest ``min(W+, W-)`` the two-sided test rejects, or ``None`` if none.

    Up to the exact limit it is the largest integer ``c`` whose exact
    two-sided p-value ``2 P(W <= c)`` is at most ``alpha``. Above, it is the
    statistic at which the continuity-corrected normal p-value equals
    ``alpha``, when that statistic is attainable.
    """
    if pairs <= WILCOXON_EXACT_LIMIT:
        counts = [0] * (pairs * (pairs + 1) // 2 + 1)
        counts[0] = 1
        for rank in range(1, pairs + 1):
            for total in range(len(counts) - 1, rank - 1, -1):
                counts[total] += counts[total - rank]
        threshold = None
        cumulative = 0
        for value, count in enumerate(counts):
            cumulative += count
            if 2.0 * cumulative / (1 << pairs) > alpha:
                break
            threshold = float(value)
        return threshold
    mean = pairs * (pairs + 1) / 4.0
    deviation = math.sqrt(pairs * (pairs + 1) * (2 * pairs + 1) / 24.0)
    threshold = mean - 0.5 - normal_ppf(1.0 - alpha / 2.0) * deviation
    return threshold if threshold >= 0.0 else None


def _draws(pairs: int, replicates: int, seed: int) -> Iterator[NDArray[np.float64]]:
    """Yield the standard normal samples in blocks of rows that bound the memory."""
    generator = np.random.default_rng(seed)
    rows = max(1, _BLOCK_ELEMENTS // pairs)
    for start in range(0, replicates, rows):
        yield generator.standard_normal((min(rows, replicates - start), pairs))


def _rejections(differences: NDArray[np.float64], threshold: float) -> int:
    """Count the rows whose ``min(W+, W-)`` is at most ``threshold``."""
    count = differences.shape[1]
    ranks = np.argsort(np.argsort(np.abs(differences), axis=1), axis=1) + 1
    positive = np.sum(np.where(differences > 0.0, ranks, 0), axis=1)
    statistic = np.minimum(positive, count * (count + 1) // 2 - positive)
    return int(np.count_nonzero(statistic <= threshold + 1e-9))


def _rate(value: float, what: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < value < 1.0:
        raise ConfigError(f"{what} must lie strictly between 0 and 1, got {value!r}")


def _counts(pairs: int, replicates: int, seed: int) -> None:
    for what, value, minimum in (("pairs", pairs, 1), ("replicates", replicates, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ConfigError(f"{what} must be an integer of at least {minimum}, got {value!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigError(f"the seed must be a non-negative integer, got {seed!r}")
