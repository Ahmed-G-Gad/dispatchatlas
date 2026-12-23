"""A platform of devices, fog nodes, and cloud nodes with the values of Azure machines.

:func:`azure_platform` builds a platform of any number of nodes from a share
of the nodes per tier. The three tiers stand for the Azure virtual machines
B2s (device), B4ms (fog), and B8ms (cloud), which two published testbeds use
as edge and cloud hosts:

- Tuli, Casale and Jennings (2021) print the cores and the speeds of the
  machines in their Section 6.1, measured with ``perf stat``.
- Tuli et al. (2022) print the cores, speeds, network bandwidths, and ping
  times of the hosts in their Table 3.

The sources determine the numbers of cores in :data:`AZURE_HARDWARE` and most
values of :data:`AZURE_LINKS`. The rest follows from rules that the
descriptions of the constants state, because no source prints a value per pair
of tiers. The speeds per core are a choice of this module, which
:data:`AZURE_HARDWARE` explains, and a caller can give others. The machines
are proxies: the values describe data-centre hosts and not measured devices or
fog hardware.

The platform uses the units of
:mod:`~dispatchatlas.benchmarks.continuum.platform`: seconds, megabytes, and
work units of one second on a device core. Its nodes have no power and no
cost rate.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from types import MappingProxyType

from dispatchatlas.benchmarks._common import check_number
from dispatchatlas.benchmarks.continuum.platform import NodeSpec, Platform, three_tier_platform
from dispatchatlas.benchmarks.continuum.sizing import tier_counts
from dispatchatlas.core.errors import ConfigError
from dispatchatlas.core.model import Link

__all__ = [
    "AZURE_HARDWARE",
    "AZURE_LINKS",
    "AZURE_TIERS",
    "azure_platform",
]

AZURE_TIERS: tuple[str, ...] = ("device", "fog", "cloud")
"""The tiers of :func:`azure_platform`, nearest to the data first."""

AZURE_HARDWARE: Mapping[str, NodeSpec] = MappingProxyType(
    {
        "device": NodeSpec(cores=2, speed=1.0),
        "fog": NodeSpec(cores=4, speed=2.0),
        "cloud": NodeSpec(cores=8, speed=4.0),
    }
)
"""Hardware per tier: 2, 4, and 8 cores, with speeds of 1, 2, and 4.

The numbers of cores are those both sources print. The speeds are relative to
a device core. They double from tier to tier, which is a choice and not a
measurement. Both sources measure whole machines whose cores are of one kind,
and print 4029 million instructions per second for the B2s and 8102 for the
B4ms. Divided by the 2 and 4 cores, the two values are nearly equal, 2014.5
and 2025.5. For the B8ms the first source prints 1601 and the second 2000,
which would make the largest machine the slowest.
"""

AZURE_LINKS: tuple[Link, ...] = (
    Link("device", "device", bandwidth=1000.0, latency=0.0),
    Link("device", "fog", bandwidth=1000.0, latency=0.0),
    Link("device", "cloud", bandwidth=1000.0, latency=0.076),
    Link("fog", "fog", bandwidth=1000.0, latency=0.0),
    Link("fog", "cloud", bandwidth=1000.0, latency=0.076),
    Link("cloud", "cloud", bandwidth=2500.0, latency=0.0),
)
"""Links between every pair of tiers, in megabytes per second and seconds.

Table 3 of the second source prints a network bandwidth and a ping time per
host: 1000 MB/s for the B2s and the B4ms, 2500 MB/s for the B8ms, and 76 ms
for a host of the cloud layer. The bandwidth of a pair of tiers is the smaller
of the bandwidths of the two hosts. Devices and fog nodes form the edge layer.
As in the simulator of that source, a transfer within one layer has no
latency, and a transfer between the layers has the ping time of the cloud.
"""


def azure_platform(
    total: int,
    shares: Mapping[str, float],
    *,
    hardware: Mapping[str, NodeSpec] = AZURE_HARDWARE,
    links: Iterable[Link] = (),
    time_scale: float = 1.0,
) -> Platform:
    """Return a platform of ``total`` nodes over devices, fog nodes, and cloud nodes.

    Nodes are named ``<tier>-<index>``, and the platform has no edge nodes. No
    random number is drawn. Devices are ordinary nodes of the platform, so a
    reader of workflow files places tasks on them when it is given
    ``tiers=AZURE_TIERS``.

    Args:
        total: Number of nodes, at least three.
        shares: Share of the nodes by tier, for exactly the tiers of
            :data:`AZURE_TIERS`.
            :func:`~dispatchatlas.benchmarks.continuum.sizing.tier_counts`
            turns the shares into numbers of nodes.
        hardware: Hardware of one node by tier, for exactly the tiers of
            :data:`AZURE_TIERS`. Another table gives other speeds, for example
            equal ones.
        links: Links replacing the :data:`AZURE_LINKS` entry that joins the
            same pair of tiers.
        time_scale: Factor on every time of the platform. It divides the
            speeds and the bandwidths and multiplies the latencies, so every
            task duration and every transfer takes ``time_scale`` times as
            long.

    Returns:
        The platform.

    Raises:
        ConfigError: If ``shares`` or ``hardware`` does not name exactly the
            three tiers, if
            :func:`~dispatchatlas.benchmarks.continuum.sizing.tier_counts`
            refuses the shares, if a link names another tier, or if ``time_scale`` is
            not a positive number.
    """
    if set(shares) != set(AZURE_TIERS):
        raise ConfigError(f"the shares must name exactly the tiers {', '.join(AZURE_TIERS)}")
    if set(hardware) != set(AZURE_TIERS):
        raise ConfigError(f"the hardware must name exactly the tiers {', '.join(AZURE_TIERS)}")
    try:
        check_number("time_scale", time_scale, positive=True)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    counts = tier_counts(total, shares)
    table = {frozenset((link.a, link.b)): link for link in AZURE_LINKS}
    for link in links:
        pair = frozenset((link.a, link.b))
        if pair not in table:
            raise ConfigError(
                f"link {link.a!r} <-> {link.b!r} names a tier outside {', '.join(AZURE_TIERS)}"
            )
        table[pair] = link
    return three_tier_platform(
        devices=counts["device"],
        edge=0,
        fog=counts["fog"],
        cloud=counts["cloud"],
        nodes={
            tier: dataclasses.replace(hardware[tier], speed=hardware[tier].speed / time_scale)
            for tier in AZURE_TIERS
        },
        links=[
            dataclasses.replace(
                link, bandwidth=link.bandwidth / time_scale, latency=link.latency * time_scale
            )
            for link in table.values()
        ],
    )
