"""Checks of the arguments that several statistical modules share.

Each check returns the value as a float and refuses anything else with
:class:`~dispatchatlas.core.errors.ConfigError`.
"""

from __future__ import annotations

import math

from dispatchatlas.core.errors import ConfigError

__all__ = ["check_level", "check_margin"]


def check_margin(margin: float) -> float:
    """Return the margin as a float, refusing anything but a positive finite number."""
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        raise ConfigError(f"the equivalence margin must be a number, got {margin!r}")
    value = float(margin)
    if not (math.isfinite(value) and value > 0.0):
        raise ConfigError(f"the equivalence margin must be positive and finite, got {margin!r}")
    return value


def check_level(alpha: float, upper: float) -> float:
    """Return ``alpha`` as a float, refusing anything outside ``(0, upper)``."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ConfigError(f"alpha must be a number, got {alpha!r}")
    value = float(alpha)
    if not 0.0 < value < upper:
        raise ConfigError(f"alpha must be strictly between 0 and {upper:g}, got {alpha!r}")
    return value
