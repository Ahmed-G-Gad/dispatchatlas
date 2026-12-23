"""The Azure platform, its numbers of nodes, and restricted eligibility."""

from __future__ import annotations

import dataclasses
import math

import pytest

from dispatchatlas.benchmarks import features
from dispatchatlas.benchmarks.continuum.azure import (
    AZURE_HARDWARE,
    AZURE_LINKS,
    AZURE_TIERS,
    azure_platform,
)
from dispatchatlas.benchmarks.continuum.platform import NodeSpec
from dispatchatlas.benchmarks.continuum.sizing import (
    average_parallelism,
    balanced_node_count,
    equivalent_cores,
    restrict_eligibility,
    tier_counts,
)
from dispatchatlas.core import Dependency, Link, Problem, Task
from dispatchatlas.core.errors import ConfigError

SHARES = {"device": 0.6, "fog": 0.3, "cloud": 0.1}


def _cores(nodes: int) -> float:
    return equivalent_cores(nodes, SHARES, AZURE_HARDWARE)


def _balanced(parallelism: float) -> int:
    return balanced_node_count(parallelism, SHARES, AZURE_HARDWARE)


def _chain(tasks: int = 6, nodes: int = 20) -> Problem:
    """Tasks in a row, each allowed on every node."""
    platform = azure_platform(nodes, SHARES)
    return Problem(
        "chain",
        tuple(Task(f"t{i}", platform.modes(10.0 + i, platform.resources)) for i in range(tasks)),
        platform.resources,
        tuple(Dependency(f"t{i}", f"t{i + 1}") for i in range(tasks - 1)),
        network=platform.network,
    )


def _fork(width: int, nodes: int) -> Problem:
    """One task, then ``width`` tasks after it, all of one duration."""
    platform = azure_platform(nodes, SHARES)
    return Problem(
        "fork",
        tuple(Task(f"t{i}", platform.modes(10.0, platform.resources)) for i in range(width + 1)),
        platform.resources,
        tuple(Dependency("t0", f"t{i}") for i in range(1, width + 1)),
        network=platform.network,
    )


# ---------------------------------------------------------------- numbers of nodes


@pytest.mark.parametrize("total", [3, 4, 20, 21, 64, 250])
def test_a_platform_has_the_nodes_of_its_tier_counts(total: int):
    platform = azure_platform(total, SHARES)
    counts = tier_counts(total, SHARES)
    assert len(platform.resources) == sum(counts.values()) == total
    assert tuple(counts) == platform.tiers == AZURE_TIERS
    assert all(len(platform.nodes(tier)) == counts[tier] >= 1 for tier in AZURE_TIERS)


def test_remaining_nodes_go_to_the_largest_remainder():
    assert tier_counts(50, SHARES) == {"device": 30, "fog": 15, "cloud": 5}
    # shares of 21 nodes: 12.6, 6.3 and 2.1
    assert tier_counts(21, SHARES) == {"device": 13, "fog": 6, "cloud": 2}
    # equal remainders: the last name of the alphabet comes first
    # shares of 24 nodes: 14.4, 7.2 and 2.4, where 0.6 * 24 is 14.399999999999999
    assert tier_counts(24, SHARES) == {"device": 15, "fog": 7, "cloud": 2}
    third = dict.fromkeys(AZURE_TIERS, 1 / 3)
    assert tier_counts(4, third) == {"device": 1, "fog": 2, "cloud": 1}
    assert tier_counts(5, {"edge": 0.5, "cloud": 0.5}) == {"edge": 3, "cloud": 2}


def test_every_tier_keeps_a_node_under_extreme_shares():
    shares = {"device": 0.98, "fog": 0.01, "cloud": 0.01}
    for total in range(3, 120):
        counts = tier_counts(total, shares)
        assert sum(counts.values()) == total
        assert min(counts.values()) >= 1


@pytest.mark.parametrize(
    ("total", "shares", "message"),
    [
        (2, SHARES, "number of nodes"),
        (20.0, SHARES, "number of nodes"),
        (20, dict.fromkeys(AZURE_TIERS, 0.5), "sum to 1"),
        (20, {"device": 1.5, "cloud": -0.5}, "share of cloud"),
        (20, {"device": 0.5, "moon": 0.5}, "unknown tier 'moon'"),
        (20, {}, "sum to 1"),
    ],
)
def test_tier_counts_refuse_bad_arguments(total, shares, message):
    with pytest.raises(ConfigError, match=message):
        tier_counts(total, shares)


# ---------------------------------------------------------------- the platform


def test_a_core_is_twice_as_fast_as_one_of_the_tier_before():
    platform = azure_platform(20, SHARES)
    device, fog, cloud = (platform.nodes(tier)[0].id for tier in AZURE_TIERS)
    assert platform.duration(100.0, device) == 100.0
    assert platform.duration(100.0, fog) == 50.0
    assert platform.duration(100.0, cloud) == 25.0
    assert [platform.nodes(tier)[0].capacity for tier in AZURE_TIERS] == [2.0, 4.0, 8.0]


def test_the_links_follow_from_the_hosts():
    # bandwidth in MB/s and layer of the two hosts of a link
    hosts = {"device": (1000.0, "edge"), "fog": (1000.0, "edge"), "cloud": (2500.0, "cloud")}
    network = azure_platform(20, SHARES).network
    assert len(AZURE_LINKS) == 6
    for link in AZURE_LINKS:
        (width_a, layer_a), (width_b, layer_b) = hosts[link.a], hosts[link.b]
        assert link.bandwidth == min(width_a, width_b)
        assert link.latency == (0.0 if layer_a == layer_b else 0.076)
        assert network.link(link.a, link.b) == link


def test_a_given_link_replaces_the_one_of_its_pair_in_either_order():
    slow = Link("cloud", "device", bandwidth=10.0, latency=0.5)
    network = azure_platform(20, SHARES, links=[slow]).network
    plain = azure_platform(20, SHARES).network
    assert network.link("device", "cloud") == slow
    assert network.link("fog", "cloud") == plain.link("fog", "cloud")
    assert len(network.links) == len(plain.links)


def test_the_time_scale_multiplies_durations_and_transfers():
    plain, scaled = azure_platform(20, SHARES), azure_platform(20, SHARES, time_scale=0.5)
    assert azure_platform(20, SHARES, time_scale=1.0) == plain
    for tier in AZURE_TIERS:
        node = plain.nodes(tier)[0].id
        assert scaled.duration(64.0, node) == pytest.approx(0.5 * plain.duration(64.0, node))
    for source, target in (("device-0", "cloud-0"), ("device-0", "fog-0"), ("cloud-0", "cloud-1")):
        whole = plain.transfer_time(300.0, source, target)
        assert whole > 0.0
        assert scaled.transfer_time(300.0, source, target) == pytest.approx(0.5 * whole)


@pytest.mark.parametrize("time_scale", [0.0, -1.0, math.inf, math.nan])
def test_a_time_scale_is_positive_and_finite(time_scale: float):
    with pytest.raises(ConfigError, match="time_scale"):
        azure_platform(20, SHARES, time_scale=time_scale)


def test_other_hardware_replaces_the_default():
    slow = {tier: dataclasses.replace(spec, speed=1.0) for tier, spec in AZURE_HARDWARE.items()}
    platform = azure_platform(20, SHARES, hardware=slow, time_scale=0.5)
    nodes = [platform.nodes(tier)[0] for tier in AZURE_TIERS]
    # half the time scale halves every duration, on each tier alike
    assert [platform.duration(100.0, node.id) for node in nodes] == [50.0, 50.0, 50.0]
    assert [node.capacity for node in nodes] == [2.0, 4.0, 8.0]
    assert azure_platform(20, SHARES, hardware=AZURE_HARDWARE) == azure_platform(20, SHARES)


@pytest.mark.parametrize("tiers", [("device", "fog"), ("device", "fog", "cloud", "edge")])
def test_the_hardware_names_exactly_the_three_tiers(tiers):
    with pytest.raises(ConfigError, match="the hardware must name exactly the tiers"):
        azure_platform(20, SHARES, hardware=dict.fromkeys(tiers, NodeSpec(cores=2)))


def test_the_platform_refuses_other_tiers():
    with pytest.raises(ConfigError, match="exactly the tiers"):
        azure_platform(20, {"device": 0.5, "cloud": 0.5})
    with pytest.raises(ConfigError, match="names a tier outside"):
        azure_platform(20, SHARES, links=[Link("edge", "cloud", bandwidth=1.0)])


# ---------------------------------------------------------------- throughput and parallelism


def test_throughput_counts_cores_of_the_fastest_tier():
    # 50 nodes: 30 x 2 x 1, 15 x 4 x 2 and 5 x 8 x 4 device cores, over the speed 4
    assert _cores(50) == (60 + 120 + 160) / 4 == 85.0
    assert (_cores(3), _cores(20), _cores(21)) == (10.5, 34.0, 34.5)
    assert all(_cores(nodes) < _cores(nodes + 1) for nodes in range(3, 600))
    with pytest.raises(ConfigError, match="no hardware is given for tier 'fog'"):
        equivalent_cores(20, SHARES, {"device": AZURE_HARDWARE["device"]})


def test_parallelism_is_work_over_critical_path_on_every_platform():
    assert math.isclose(average_parallelism(_chain(1)), 1.0)
    assert math.isclose(average_parallelism(_chain(6, nodes=3)), 1.0)
    small, large = (average_parallelism(_fork(8, nodes)) for nodes in (3, 77))
    assert small == large
    assert math.isclose(small, 9 / 2)  # nine equal tasks, two of them on the longest path
    assert math.isclose(small, features(_fork(8, 3))["parallelism"])


def test_a_critical_path_without_length_has_no_parallelism():
    platform = azure_platform(3, SHARES)
    idle = Problem(
        "idle", (Task("t", platform.modes(0.0, platform.resources)),), platform.resources
    )
    with pytest.raises(ConfigError, match="critical path"):
        average_parallelism(idle)


@pytest.mark.parametrize(
    ("parallelism", "nodes"),
    [
        # 3 nodes have 10.5 fastest cores, 4 have 11.0, 20 have 34.0 and 21 have 34.5
        (0.5, 3),
        (10.5, 3),
        (10.7, 3),
        (10.8, 4),
        (34.0, 20),
        (34.2, 20),
        (34.25, 20),  # halfway, so the smaller number
        (34.3, 21),
    ],
)
def test_the_balanced_node_count_is_the_nearest(parallelism: float, nodes: int):
    assert _balanced(parallelism) == nodes


@pytest.mark.parametrize("parallelism", [0.0, -1.0, math.inf, math.nan])
def test_a_parallelism_is_positive_and_finite(parallelism: float):
    with pytest.raises(ConfigError, match="parallelism"):
        _balanced(parallelism)


# ---------------------------------------------------------------- eligibility


@pytest.mark.parametrize(
    ("nodes", "fraction", "kept_modes"),
    [
        (20, 0.3, 6),
        (20, 0.31, 7),  # 6.2 modes
        # 0.14 * 50 and 0.28 * 25 are 7.000000000000001 in floating point
        (50, 0.14, 7),
        (25, 0.28, 7),
    ],
)
def test_a_task_keeps_its_fraction_of_the_modes(nodes: int, fraction: float, kept_modes: int):
    problem = _chain(nodes=nodes)
    restricted = restrict_eligibility(problem, fraction, 3, required_tier="cloud")
    for before, after in zip(problem.tasks, restricted.tasks, strict=True):
        assert (len(before.modes), len(after.modes)) == (nodes, kept_modes)
        kept = [before.modes.index(mode) for mode in after.modes]
        assert kept == sorted(kept)
        assert any(node.startswith("cloud-") for mode in after.modes for node in mode.demands)
    assert restricted.metadata["eligibility_fraction"] == fraction
    assert restricted == restrict_eligibility(problem, fraction, 3, required_tier="cloud")
    assert restricted != restrict_eligibility(problem, fraction, 4, required_tier="cloud")


def test_the_whole_fraction_returns_the_problem():
    problem = _chain()
    assert restrict_eligibility(problem, 1.0, 3) is problem


@pytest.mark.parametrize("nodes", [3, 8, 11])
def test_a_task_keeps_at_least_the_fewest_modes(nodes: int):
    problem = _chain(nodes=nodes)
    for fewest in (1, 2, 50):
        restricted = restrict_eligibility(problem, 0.01, 3, min_modes=fewest)
        assert {len(task.modes) for task in restricted.tasks} == {min(fewest, nodes)}


def test_a_task_without_a_mode_on_the_required_tier_keeps_its_first_draw():
    problem = _chain(2, nodes=20)
    fog = tuple(m for m in problem.tasks[0].modes if "fog-" in next(iter(m.demands)))
    limited = dataclasses.replace(
        problem, tasks=(dataclasses.replace(problem.tasks[0], modes=fog), problem.tasks[1])
    )
    restricted = restrict_eligibility(limited, 0.5, 1, required_tier="cloud")
    assert (len(fog), len(restricted.tasks[0].modes)) == (6, 3)
    assert set(restricted.tasks[0].modes) <= set(fog)


@pytest.mark.parametrize(
    ("fraction", "seed", "options", "message"),
    [
        (0.0, 1, {}, "fraction"),
        (-0.1, 1, {}, "fraction"),
        (1.5, 1, {}, "fraction"),
        (math.nan, 1, {}, "fraction"),
        (0.5, -1, {}, "seed"),
        (0.5, 1, {"min_modes": 0}, "min_modes"),
        (0.5, 1, {"required_tier": "edge"}, "no resource of tier 'edge'"),
        (1.0, 1, {"required_tier": "edge"}, "no resource of tier 'edge'"),
    ],
)
def test_eligibility_refuses_bad_arguments(fraction, seed, options, message):
    with pytest.raises(ConfigError, match=message):
        restrict_eligibility(_chain(), fraction, seed, **options)
