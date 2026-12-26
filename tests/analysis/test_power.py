"""Power of the Wilcoxon signed-rank test: floors, an analytic case, and monotonicity.

The power of a paired experiment is checked against an independent count: its p-values are compared
with a full enumeration of the sign assignments, written here without the library's ranks.
"""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest

from dispatchatlas.analysis.stats.equivalence import tost_signed_rank
from dispatchatlas.analysis.stats.nonparametric import (
    WILCOXON_EXACT_LIMIT,
    wilcoxon_signed_rank,
)
from dispatchatlas.analysis.stats.power import (
    ExperimentPower,
    _decisions,
    _experiments,
    _family_p_values,
    _rejection_threshold,
    attainable_floor,
    detectable_effect_size,
    paired_experiment_power,
    required_paired_count,
    wilcoxon_power,
)
from dispatchatlas.core.errors import ConfigError

REPLICATES = 4000


def test_attainable_floor_is_the_smallest_count_that_can_reject():
    assert attainable_floor(0.05) == 6
    assert attainable_floor(0.10) == 5
    assert attainable_floor(0.01) == 8
    assert 2.0 / 2**6 <= 0.05 < 2.0 / 2**5


@pytest.mark.parametrize("pairs", [1, 2, 5])
def test_counts_below_the_floor_are_refused(pairs):
    with pytest.raises(ConfigError, match="no effect is detectable"):
        detectable_effect_size(pairs, replicates=REPLICATES)
    assert wilcoxon_power(pairs, 5.0, replicates=REPLICATES) == 0.0


def test_six_pairs_match_the_analytic_power():
    # With six pairs the test rejects only when every difference has one sign.
    normal = NormalDist()
    for effect in (1.0, 1.8, 2.5):
        exact = normal.cdf(effect) ** 6 + normal.cdf(-effect) ** 6
        assert wilcoxon_power(6, effect, replicates=20000) == pytest.approx(exact, abs=0.01)


def test_detectable_effect_shrinks_as_problems_accumulate():
    effects = [
        detectable_effect_size(pairs, replicates=REPLICATES).effect for pairs in (6, 8, 12, 30)
    ]
    assert effects == sorted(effects, reverse=True)
    # The analytic value at six pairs solves Phi(d)^6 + Phi(-d)^6 = 0.8.
    assert effects[0] == pytest.approx(1.7907, abs=0.05)


def test_detectable_effect_and_required_count_are_consistent():
    assessment = detectable_effect_size(12, replicates=REPLICATES, seed=4)
    assert (assessment.pairs, assessment.alpha, assessment.power) == (12, 0.05, 0.8)
    assert wilcoxon_power(12, assessment.effect, replicates=REPLICATES, seed=4) >= 0.8
    needed = required_paired_count(assessment.effect, replicates=REPLICATES, seed=4)
    assert needed <= 12
    assert required_paired_count(10.0, replicates=REPLICATES) == 6


def test_the_simulation_is_seeded():
    first = wilcoxon_power(10, 0.9, replicates=REPLICATES, seed=1)
    assert wilcoxon_power(10, 0.9, replicates=REPLICATES, seed=1) == first
    assert wilcoxon_power(40, 0.0, replicates=REPLICATES) == pytest.approx(0.05, abs=0.015)


def _attained_size(pairs: int, alpha: float = 0.05) -> float:
    """Return the rejection probability under the null of the exact two-sided test.

    The count of sign assignments by rank sum is the coefficient list of the product of
    ``1 + x^r`` over the ranks, formed by convolution, and the test rejects when the smaller
    rank sum has a two-sided tail of at most ``alpha``.
    """
    counts = np.ones(1, dtype=np.int64)
    for rank in range(1, pairs + 1):
        factor = np.zeros(rank + 1, dtype=np.int64)
        factor[0] = factor[rank] = 1
        counts = np.convolve(counts, factor)
    cumulative = [int(total) for total in np.cumsum(counts)]
    rejecting = [
        value for value, tail in enumerate(cumulative) if 2.0 * tail / (1 << pairs) <= alpha
    ]
    return 2.0 * cumulative[max(rejecting)] / (1 << pairs)


def _greedy_negatives(pairs: int, target: int) -> list[float]:
    """Return the differences ``1..pairs`` whose negative magnitudes sum to ``target``."""
    differences: list[float] = []
    remaining = target
    for magnitude in range(pairs, 0, -1):
        if magnitude <= remaining:
            remaining -= magnitude
            differences.append(-float(magnitude))
        else:
            differences.append(float(magnitude))
    assert remaining == 0
    return differences


@pytest.mark.parametrize("pairs", [25, 26, 32, 50])
def test_the_rejection_threshold_is_the_largest_statistic_the_exact_test_rejects(pairs):
    threshold = _rejection_threshold(pairs, 0.05)
    assert threshold is not None
    assert threshold == int(threshold)
    rejected = wilcoxon_signed_rank(_greedy_negatives(pairs, int(threshold)))
    assert (rejected.method, rejected.statistic) == ("exact", threshold)
    assert rejected.p_value <= 0.05
    kept = wilcoxon_signed_rank(_greedy_negatives(pairs, int(threshold) + 1))
    assert (kept.method, kept.statistic) == ("exact", threshold + 1)
    assert kept.p_value > 0.05


def test_the_threshold_reads_the_exact_null_up_to_the_limit_and_the_normal_one_above():
    # 32 untied pairs reject at a smaller rank sum of 159 (p = 0.04977) and not at 160. The
    # continuity-corrected normal reading puts the threshold at 158.68, so it rejects only to 158.
    assert _rejection_threshold(32, 0.05) == 159.0
    assert _rejection_threshold(WILCOXON_EXACT_LIMIT, 0.05) == 434.0
    above = _rejection_threshold(WILCOXON_EXACT_LIMIT + 1, 0.05)
    mean = 51 * 52 / 4.0
    deviation = math.sqrt(51 * 52 * 103 / 24.0)
    assert above is not None
    assert above == pytest.approx(mean - 0.5 - NormalDist().inv_cdf(0.975) * deviation, abs=1e-4)
    assert above != int(above)


@pytest.mark.parametrize("pairs", [26, 32, 50])
def test_the_simulated_size_at_26_to_50_pairs_is_the_attained_size_of_the_exact_test(pairs):
    attained = _attained_size(pairs)
    assert 0.04 < attained <= 0.05
    size = wilcoxon_power(pairs, 0.0, replicates=40000, seed=7)
    assert size == pytest.approx(attained, abs=0.006)


def test_power_is_continuous_across_the_exact_limit():
    at_limit = wilcoxon_power(WILCOXON_EXACT_LIMIT, 0.4, replicates=REPLICATES, seed=3)
    above = wilcoxon_power(WILCOXON_EXACT_LIMIT + 1, 0.4, replicates=REPLICATES, seed=3)
    assert 0.5 < at_limit < 1.0
    assert above == pytest.approx(at_limit, abs=0.05)


def test_the_detectable_effect_at_32_pairs_is_searched_on_the_exact_test():
    assessment = detectable_effect_size(32, replicates=REPLICATES, seed=5)
    assert wilcoxon_power(32, assessment.effect, replicates=REPLICATES, seed=5) >= 0.8
    # The paired t-test needs a d_z of about 0.51 for 80% power at 32 pairs, and the signed-rank
    # test on normal differences is nearly as efficient.
    assert assessment.effect == pytest.approx(0.51, abs=0.06)
    assert required_paired_count(assessment.effect, replicates=REPLICATES, seed=5) <= 32


@pytest.mark.parametrize(
    ("call", "arguments"),
    [
        (detectable_effect_size, {"pairs": 10, "alpha": 1.0}),
        (detectable_effect_size, {"pairs": 10, "power": 0.0}),
        (detectable_effect_size, {"pairs": 0}),
        (wilcoxon_power, {"pairs": 10, "effect": math.nan}),
        (wilcoxon_power, {"pairs": 10, "effect": 0.5, "replicates": 0}),
        (required_paired_count, {"effect": 0.0}),
        (required_paired_count, {"effect": 0.5, "alpha": 0.0}),
        (attainable_floor, {"alpha": 1.5}),
    ],
)
def test_invalid_arguments_are_refused(call, arguments):
    with pytest.raises(ConfigError):
        call(**arguments)


# Twelve differences in quarters, exact in binary: tied magnitudes, zeros of the test of a
# difference (0), and zeros of each equivalence test (-0.5 and 0.5 against a margin of 0.5).
_TIED = [0.0, 0.25, -0.25, 0.5, 0.5, -0.5, 0.0, 1.25, 0.75, -1.0, 2.0, 0.25]
_EXPERIMENT_REFERENCES = [97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151]


def _enumerated_p_value(values: list[float], alternative: str) -> float:
    """Return the exact one-sided signed-rank p-value with Pratt's zeros, by enumeration.

    The magnitudes are ranked with the zeros, tied magnitudes taking the mean of their positions,
    and every assignment of signs to the non-zero ones is counted.
    """
    magnitudes = [abs(value) for value in values]
    ordered = sorted(magnitudes)
    ranks = [(ordered.index(m) + 1 + len(ordered) - ordered[::-1].index(m)) / 2 for m in magnitudes]
    signed = [(rank, value > 0) for rank, value in zip(ranks, values, strict=True) if value != 0]
    observed = sum(rank for rank, positive in signed if positive)
    sums = [
        sum(rank for (rank, _), sign in zip(signed, signs, strict=True) if sign)
        for signs in itertools.product((False, True), repeat=len(signed))
    ]
    if alternative == "greater":
        hits = sum(total >= observed for total in sums)
    else:
        hits = sum(total <= observed for total in sums)
    return hits / len(sums)


def test_experiment_p_values_equal_the_library_tests_and_an_enumeration():
    margin = 0.5
    shuffled = _TIED[::-1]
    experiment = np.array([_TIED, shuffled])
    difference, equivalence, medians = _family_p_values(experiment, margin)
    for values, p_difference, p_equivalence, median in zip(
        (_TIED, shuffled), difference, equivalence, medians, strict=True
    ):
        library = wilcoxon_signed_rank(values, alternative="greater", zero_method="pratt")
        assert library.method == "exact-conditional"
        assert p_difference == library.p_value
        assert p_difference == _enumerated_p_value(values, "greater")
        tost = tost_signed_rank(values, margin, zero_method="pratt")
        assert p_equivalence == tost.p_value
        enumerated = max(
            _enumerated_p_value([value + margin for value in values], "greater"),
            _enumerated_p_value([value - margin for value in values], "less"),
        )
        assert p_equivalence == enumerated
        assert median == 0.25


def test_experiment_differences_lie_on_the_grid_of_the_references():
    references = np.array(_EXPERIMENT_REFERENCES, dtype=float)
    for runs in (3, 4):
        (block,) = _experiments(references, 0.4, 2.0, runs, 2, 0.5, 0.5, 5.0, 6, 9)
        assert block.shape == (6, 2, len(references))
        # The medians of integer runs are integers or, for an even count, half-integers.
        steps = block * references / 100.0 * 2.0
        assert np.allclose(steps, np.rint(steps), atol=1e-9)
    assert any(
        np.any(block == 0.0)
        for block in _experiments(references, 0.0, 1.0, 3, 1, 0.0, 0.0, 5.0, 40, 3)
    )


def test_experiment_decisions_count_every_documented_rule():
    # All eight differences are positive, so each family has the p-value 1/256 and rejects before
    # and after Holm.
    # The median of the first family lies below the margin of 0.5, the second one's lies on it.
    # Shifted by the margin, only the first family is inside: the second has eight zeros.
    supported = np.array([[0.25] * 8, [0.5] * 8])
    assert _decisions(supported, 0.5, 0.05).tolist() == [2, 2, 1, 1, 1]
    # Five positive differences give 1/32. Two such families pass alone and fail after Holm.
    assert _decisions(np.ones((2, 5)), 0.5, 0.05).tolist() == [2, 0, 0, 0, 0]
    # A p-value equal to alpha does not reject.
    assert _decisions(np.ones((1, 5)), 0.5, 1 / 32).tolist() == [0, 0, 0, 0, 0]
    # The equivalence p-values are 1/64 and 2/64. Holm's are both 2/64, Bonferroni's second is 4/64.
    inside = np.array([[0.0] * 6, [0.51, 0.0, 0.0, 0.0, 0.0, 0.0]])
    assert _decisions(inside, 0.5, 0.05).tolist() == [0, 0, 0, 2, 2]
    # Beyond the exact limit of 50 instances the null stays exact.
    difference, equivalence, _ = _family_p_values(np.full((1, 60), 0.25), 0.5)
    assert difference == [2.0**-60]
    assert equivalence == [2.0**-60]


def test_experiment_differences_have_the_documented_mean_and_variance():
    # At a large reference the grid is negligible, and one run per variant leaves
    # D = delta + s (z' - z): mean shift, variance heterogeneity^2 + 2 E[s^2], where a lognormal
    # s of mean sd has E[s^2] = sd^2 exp(sd_spread^2).
    references = np.full(50, 1e9)
    blocks = list(_experiments(references, 0.4, 1.0, 1, 1, 1.5, 0.5, 5.0, 8000, 3))
    draws = np.concatenate([block.ravel() for block in blocks])
    assert np.mean(draws) == pytest.approx(0.4, abs=0.02)
    assert np.var(draws) == pytest.approx(1.5**2 + 2.0 * math.exp(0.25), rel=0.02)
    # Without noise every run is the integer nearest to its value: 101.6 becomes 102.
    (block,) = _experiments(np.array([100.0]), 1.6, 0.0, 3, 1, 0.0, 0.0, 0.0, 1, 0)
    assert block.tolist() == [[[2.0]]]


def test_experiment_power_is_seeded_and_monotone_in_the_shift():
    settings: dict[str, Any] = {
        "margin": 0.5,
        "runs": 5,
        "families": 2,
        "heterogeneity": 0.25,
        "sd_spread": 0.5,
        "distance": 5.0,
        "replicates": 120,
        "seed": 21,
    }
    results = [
        paired_experiment_power(_EXPERIMENT_REFERENCES, shift, 1.0, **settings)
        for shift in (0.0, 0.5, 1.0, 2.0)
    ]
    for field in ("difference", "holm_difference", "supported"):
        shares = [getattr(result, field) for result in results]
        assert shares == sorted(shares), field
    assert results[0].holm_difference <= 0.1
    assert results[-1].supported == 1.0
    for result in results:
        assert result.supported <= result.holm_difference <= result.difference
        assert result.holm_equivalence <= result.equivalence
    # Equivalence is likelier at no shift than at four margins away.
    assert results[0].equivalence > results[-1].equivalence
    again = paired_experiment_power(_EXPERIMENT_REFERENCES, 1.0, 1.0, **settings)
    assert again == results[2]
    assert isinstance(again, ExperimentPower)
    assert (again.instances, again.families, again.runs, again.replicates) == (12, 2, 5, 120)


def test_a_single_family_is_not_adjusted():
    result = paired_experiment_power(
        _EXPERIMENT_REFERENCES, 0.5, 1.0, margin=0.5, runs=3, replicates=40, seed=2
    )
    assert result.families == 1
    assert result.holm_difference == result.difference
    assert result.holm_equivalence == result.equivalence


@pytest.mark.parametrize(
    "arguments",
    [
        {"references": []},
        {"references": [100, 0]},
        {"references": [100.0, 120.0]},
        {"references": [True, 120]},
        {"shift": math.inf},
        {"sd": -1.0},
        {"margin": 0.0},
        {"runs": 0},
        {"families": 0},
        {"heterogeneity": -0.1},
        {"sd_spread": math.nan},
        {"distance": math.nan},
        {"alpha": 1.0},
        {"replicates": 0},
        {"seed": -1},
    ],
)
def test_invalid_experiment_arguments_are_refused(arguments):
    call = {
        "references": [100, 120],
        "shift": 0.0,
        "sd": 1.0,
        "margin": 0.5,
        "runs": 3,
        "replicates": 2,
    } | arguments
    with pytest.raises(ConfigError):
        paired_experiment_power(**call)
