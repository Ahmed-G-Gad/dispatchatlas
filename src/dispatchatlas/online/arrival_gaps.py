"""The gaps between arrivals, beside those of a Poisson process.

A generated stream often has Poisson arrivals, as those of
:func:`~dispatchatlas.online.generators.poisson_arrivals` are. :func:`arrival_gaps` shows how far
recorded arrival times are from that model. It gives two estimates, each beside its value for a
Poisson process of the same rate.

**Dispersion index.** The index of the counts in windows of one length is the variance of the number
of arrivals in a window over its mean. The estimate is the sample variance of the counts, with the
divisor ``n - 1`` for ``n`` windows, over their mean (Rajdl, Lansky and Kostal 2020, Eqs. 8 and 20,
who call it the Fano factor). It is 1 for a Poisson process at every window length (Section 4
there). A larger index means that the counts vary more than those of a Poisson process of the same
rate, and a smaller one that they vary less. The source counts repeated trials of one window. Here
the counts come from the whole windows that follow each other from the first arrival, a choice of
this library, which takes the arrival rate as constant. A rate that changes over the record raises
the index as well. The first window holds the first arrival by construction, an effect that vanishes
as the number of windows grows.

**Hazard.** The discrete hazard at a gap ``g`` is the probability that a gap lasts ``g`` given that
it lasts at least ``g`` (Berger and Schmid 2018, Eq. 2.1 of arXiv:1704.04087). The estimate is the
share ``d / r`` of the ``r`` gaps of at least ``g`` that last exactly ``g``. It is the complement of
the estimate ``(r - d) / r`` of the probability to last longer (Wang, Li and Reddy 2019, Eq. 6 of
arXiv:1708.04649). Every gap is observed whole, so none is censored.

**Whole units.** The times are whole numbers of one time unit, such as the seconds of a cluster
trace, and so are the windows and the grid. A Poisson process whose times are cut to whole units
puts a Poisson number of arrivals into each unit, independently and with the same mean ``q``, its
rate per unit. Its counts in windows of whole units keep the index 1. Its hazard follows from two
steps:

- A gap is at least 1 for the last arrival of each unit that holds one. A unit holds an arrival with
  probability ``1 - exp(-q)`` and has ``q`` arrivals on average, so the hazard at 0 is
  ``1 - (1 - exp(-q)) / q``.
- Each later unit holds an arrival with probability ``1 - exp(-q)`` whatever came before, so this is
  the hazard at every gap from 1 on.

The rate ``q`` is the number of gaps over the time from the first to the last arrival.
"""

from __future__ import annotations

import math
import statistics
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import pairwise
from typing import Any

from dispatchatlas.core.errors import ModelError
from dispatchatlas.online._common import finite

__all__ = ["arrival_gaps"]


def arrival_gaps(
    times: Iterable[float], windows: Iterable[float], grid: Iterable[float]
) -> dict[str, Any]:
    """Return the dispersion of the counts and the hazard of the gaps of some arrival times.

    Args:
        times: The arrival times in any order, whole numbers of one time unit, given as Python
            numbers. Convert an integer array of NumPy with its ``tolist`` method first. Cut times
            with a fraction with :func:`math.floor` first, after a change to a finer unit if needed.
        windows: Lengths of the counting windows in time units, whole numbers from 1 on.
        grid: The gaps at which the hazard is estimated, in time units, whole numbers from 0 on.

    Returns:
        A JSON-ready mapping. ``arrivals`` is the number of arrivals and ``mean_gap`` the mean gap
        between them. ``dispersion`` holds one mapping per window in the given order: the
        ``window``, the ``index``, or ``None`` when fewer than two whole windows fit into the
        record, and ``poisson``, the value 1 of a Poisson process. ``hazard`` holds one mapping per
        gap of the grid in the given order: the ``gap``, ``gaps_at_least``, the number of gaps that
        last at least as long, the ``hazard``, or ``None`` without such a gap, and ``poisson``, the
        value of a Poisson process of the same rate whose times are cut to whole units.

    Raises:
        ModelError: If a time, a window or a gap of the grid is not a whole number, a window is
            below 1, a gap of the grid is below 0, or the times do not hold two different values.
    """
    ordered = sorted(_whole(time, "an arrival time") for time in times)
    lengths = [_whole(window, "a window", least=1) for window in windows]
    points = [_whole(gap, "a gap of the grid", least=0) for gap in grid]
    if not ordered or ordered[0] == ordered[-1]:
        raise ModelError("the gaps need two arrivals at different times")
    gaps = sorted(after - before for before, after in pairwise(ordered))
    rate = len(gaps) / (ordered[-1] - ordered[0])
    occupied = -math.expm1(-rate)
    hazard = []
    for gap in points:
        shorter = bisect_left(gaps, gap)
        at_least = len(gaps) - shorter
        exactly = bisect_right(gaps, gap) - shorter
        hazard.append(
            {
                "gap": gap,
                "gaps_at_least": at_least,
                "hazard": exactly / at_least if at_least else None,
                "poisson": occupied if gap else 1.0 - occupied / rate,
            }
        )
    return {
        "arrivals": len(ordered),
        "mean_gap": 1.0 / rate,
        "dispersion": [
            {"window": length, "index": _dispersion(ordered, length), "poisson": 1.0}
            for length in lengths
        ],
        "hazard": hazard,
    }


def _whole(value: float, what: str, least: int | None = None) -> int:
    """Return a whole number as an integer, refusing any other value and one below ``least``."""
    if not finite(value, what).is_integer():
        raise ModelError(f"{what} must be a whole number, got {value!r}")
    if least is not None and value < least:
        raise ModelError(f"{what} must be at least {least}, got {value!r}")
    return int(value)


def _dispersion(ordered: Sequence[int], window: int) -> float | None:
    """Return the index of the sorted times, or ``None`` with fewer than two whole windows."""
    first = ordered[0]
    whole = (ordered[-1] - first) // window
    if whole < 2:
        return None
    filled = Counter((time - first) // window for time in ordered)
    counts = [filled[k] for k in range(whole)]
    return statistics.variance(counts) / statistics.fmean(counts)
