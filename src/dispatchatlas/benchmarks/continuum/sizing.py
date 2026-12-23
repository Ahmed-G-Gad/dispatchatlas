"""Numbers of nodes per tier, platforms matched to a workflow, and restricted eligibility.

A platform described by the share of its nodes in each tier can have any
number of nodes. :func:`tier_counts` splits a number of nodes by the shares,
and :func:`equivalent_cores` gives the throughput of the resulting platform,
counted in cores of its fastest tier.

:func:`balanced_node_count` matches the number of nodes to a workflow. No
schedule is shorter than the critical path of the workflow, nor shorter than
its total work divided by the throughput of the platform. The two bounds are
equal when the throughput, in fastest cores, equals the average parallelism of
the workflow (:func:`average_parallelism`). A smaller platform is limited by
its throughput alone and a larger one by the critical path alone.

:func:`restrict_eligibility` limits every task to a random part of the nodes.
"""

from __future__ import annotations

import dataclasses
import math
import random
from collections.abc import Mapping

from dispatchatlas.benchmarks._common import ceil_tolerant, check_int, check_number, check_seed
from dispatchatlas.benchmarks.continuum.platform import TIERS, NodeSpec
from dispatchatlas.core.errors import ConfigError
from dispatchatlas.core.model import Problem
from dispatchatlas.solvers.priorities import longest_tails

__all__ = [
    "average_parallelism",
    "balanced_node_count",
    "equivalent_cores",
    "restrict_eligibility",
    "tier_counts",
]


def tier_counts(total: int, shares: Mapping[str, float]) -> dict[str, int]:
    """Split ``total`` nodes over tiers in proportion to ``shares``.

    Every tier first receives the whole part of its share of the nodes, and at
    least one node. Nodes that remain go one at a time to the tier whose share
    exceeds its count the most. When the minimum of one node makes the counts
    exceed ``total``, nodes are taken one at a time from the tier whose count
    exceeds its share the most, among the tiers with more than one node. Of
    two tiers that are equal by these rules, the one whose name comes last in
    the alphabet is chosen. The products of the shares and ``total`` are
    rounded to nine decimals, so rounding error decides no such tie.

    Args:
        total: Number of nodes, at least one per tier.
        shares: Positive share of the nodes by tier, with a sum of 1. The
            tiers are those of
            :data:`~dispatchatlas.benchmarks.continuum.platform.TIERS`.

    Returns:
        The number of nodes of each tier, in the order of ``TIERS``.

    Raises:
        ConfigError: If ``shares`` is empty, names an unknown tier, holds a
            share that is not positive, or does not sum to 1, or if ``total``
            is not an integer of at least one node per tier.
    """
    unknown = sorted(set(shares) - set(TIERS))
    if unknown:
        raise ConfigError(f"unknown tier {unknown[0]!r}. Tiers: {', '.join(TIERS)}")
    tiers = [tier for tier in TIERS if tier in shares]
    try:
        for tier in tiers:
            check_number(f"the share of {tier}", shares[tier], positive=True)
        if not math.isclose(sum(shares.values()), 1.0):
            raise ValueError(f"the shares must sum to 1, got {sum(shares.values())!r}")
        check_int("the number of nodes", total, len(tiers))
    except ValueError as error:
        raise ConfigError(str(error)) from error
    exact = {tier: round(shares[tier] * total, 9) for tier in tiers}
    counts = {tier: max(1, math.floor(exact[tier])) for tier in tiers}
    while sum(counts.values()) < total:
        counts[max(tiers, key=lambda tier: (round(exact[tier] - counts[tier], 9), tier))] += 1
    while sum(counts.values()) > total:
        several = [tier for tier in tiers if counts[tier] > 1]
        counts[max(several, key=lambda tier: (round(counts[tier] - exact[tier], 9), tier))] -= 1
    return counts


def equivalent_cores(
    total: int, shares: Mapping[str, float], hardware: Mapping[str, NodeSpec]
) -> float:
    """Return the throughput of a platform, counted in cores of its fastest tier.

    The value follows from the nominal speeds. The durations of a problem are
    rounded to microseconds, so the modes of a problem can give a slightly
    larger throughput. A lower bound that must hold for every schedule needs
    the one that
    :func:`~dispatchatlas.solvers.lower_bounds.platform_throughput` reads from
    the modes, which is the default of
    :func:`~dispatchatlas.solvers.lower_bounds.makespan_bounds`.

    Args:
        total: Number of nodes, split over the tiers by :func:`tier_counts`.
        shares: Share of the nodes by tier.
        hardware: Hardware of the nodes by tier. It names every tier of
            ``shares``.

    Returns:
        The summed speed of all cores divided by the speed of the fastest
        core: the number of fastest cores that complete the same work per
        second. It describes a problem only when every task may run on the
        fastest tier.

    Raises:
        ConfigError: If :func:`tier_counts` refuses the arguments, or
            ``hardware`` lacks a tier.
    """
    counts = tier_counts(total, shares)
    for tier in counts:
        if tier not in hardware:
            raise ConfigError(f"no hardware is given for tier {tier!r}")
    speed = sum(counts[tier] * hardware[tier].cores * hardware[tier].speed for tier in counts)
    return speed / max(hardware[tier].speed for tier in counts)


def average_parallelism(problem: Problem) -> float:
    """Return the total work of ``problem`` divided by the length of its critical path.

    Both count every task at its shortest duration, and transfers are left
    out. When every task may run on the fastest cores of the platform, the
    value belongs to the workflow and is the same on every platform with the
    same speeds. Up to rounding it is the feature ``parallelism`` of
    :func:`~dispatchatlas.benchmarks.characterize.features`, without the cost
    of the other features.

    Raises:
        ConfigError: If the critical path has no length.
    """
    path = max(longest_tails(problem), default=0.0)
    if path <= 0.0:
        raise ConfigError("a workflow whose critical path is empty has no average parallelism")
    return math.fsum(task.min_duration for task in problem.tasks) / path


def balanced_node_count(
    parallelism: float, shares: Mapping[str, float], hardware: Mapping[str, NodeSpec]
) -> int:
    """Return the number of nodes whose throughput matches ``parallelism``.

    The search starts at one node per tier and adds nodes until
    :func:`equivalent_cores` reaches ``parallelism``. It then compares that
    number of nodes with the one before.

    Args:
        parallelism: Average parallelism of a workflow, as
            :func:`average_parallelism` gives it.
        shares: Share of the nodes by tier.
        hardware: Hardware of the nodes by tier.

    Returns:
        Of the two numbers of nodes, the one whose throughput is nearer to
        ``parallelism``, or the smaller one when both are equally near. The
        result is at least one node per tier.

    Raises:
        ConfigError: If ``parallelism`` is not a positive number, or
            :func:`equivalent_cores` refuses the other arguments.
    """
    try:
        check_number("parallelism", parallelism, positive=True)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    fewest = len(shares)
    nodes = fewest
    while equivalent_cores(nodes, shares, hardware) < parallelism:
        nodes += 1
    if nodes == fewest:
        return nodes
    below = parallelism - equivalent_cores(nodes - 1, shares, hardware)
    above = equivalent_cores(nodes, shares, hardware) - parallelism
    return nodes - 1 if below <= above else nodes


def restrict_eligibility(
    problem: Problem,
    fraction: float,
    seed: int,
    *,
    required_tier: str | None = None,
    min_modes: int = 1,
) -> Problem:
    """Return ``problem`` with every task allowed on a random part of its modes.

    A task keeps ``ceil(fraction * n)`` of its ``n`` modes, and at least
    ``min_modes`` when it has that many. A product just above an integer by
    rounding error counts as that integer. The kept modes are drawn without
    replacement from ``random.Random(seed)``, task by task in the order of the
    problem, and keep their order. With one mode per node, as the readers of
    workflow files build them, the fraction is that of the nodes a task may
    use.

    With ``required_tier``, the draw of a task is repeated until it holds a
    mode that uses a node of that tier. A task without such a mode keeps its
    first draw. Every task then remains executable while all nodes of the
    other tiers are down.

    Args:
        problem: The problem.
        fraction: Part of the modes that a task keeps, above 0 and at most 1.
            The value 1 returns the problem itself.
        seed: Seed of the draws, a non-negative integer.
        required_tier: Tier of which every task keeps a node, or ``None``.
        min_modes: Fewest modes a task keeps.

    Returns:
        The restricted problem. Its metadata records ``fraction`` under
        ``"eligibility_fraction"``.

    Raises:
        ConfigError: If an argument is out of range, or no resource of the
            problem belongs to ``required_tier``.
    """
    try:
        check_number("fraction", fraction, maximum=1.0, positive=True)
        check_seed(seed)
        check_int("min_modes", min_modes)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    required = frozenset(
        r.id for r in problem.resources if required_tier is not None and r.tier == required_tier
    )
    if required_tier is not None and not required:
        raise ConfigError(f"the problem has no resource of tier {required_tier!r}")
    if fraction == 1.0:
        return problem
    rng = random.Random(seed)
    tasks = []
    for task in problem.tasks:
        count = len(task.modes)
        keep = min(count, max(min_modes, ceil_tolerant(fraction * count)))
        wanted = {i for i, mode in enumerate(task.modes) if not required.isdisjoint(mode.demands)}
        chosen = rng.sample(range(count), keep)
        while wanted and wanted.isdisjoint(chosen):
            chosen = rng.sample(range(count), keep)
        modes = tuple(task.modes[i] for i in sorted(chosen))
        tasks.append(dataclasses.replace(task, modes=modes))
    metadata = {**problem.metadata, "eligibility_fraction": fraction}
    return dataclasses.replace(problem, tasks=tuple(tasks), metadata=metadata)
