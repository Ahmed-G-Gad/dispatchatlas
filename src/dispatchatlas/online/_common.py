"""Helpers shared by the modules of the online loop.

- **Numbers** given as arguments are refused with
  :class:`~dispatchatlas.core.errors.ModelError` when they are out of range: :func:`finite`,
  :func:`non_negative` and :func:`positive`.
- **Records** are read field by field, and a pass without a readable field is refused with
  :class:`~dispatchatlas.core.errors.SerializationError`, which names the pass and the field:
  :func:`pass_field` and :func:`pass_number`.
- **The planning window** after a decision time is a share of the mean gap between the decision
  times so far: :func:`planning_window`.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

from dispatchatlas.core.errors import ModelError, SerializationError

__all__ = [
    "finite",
    "non_negative",
    "pass_field",
    "pass_number",
    "planning_window",
    "positive",
]


def _number(value: object, what: str) -> float:
    """Return a value as a float, refusing anything but an integer or a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(f"{what} must be a number, got {value!r}")
    return float(value)


def finite(value: float, what: str) -> float:
    """Return a value as a float, refusing anything but a finite number."""
    number = _number(value, what)
    if not math.isfinite(number):
        raise ModelError(f"{what} must be finite, got {value!r}")
    return number


def non_negative(value: float, what: str) -> float:
    """Return a value as a float, refusing anything but a finite non-negative number."""
    number = _number(value, what)
    if not (math.isfinite(number) and number >= 0.0):
        raise ModelError(f"{what} must be finite and non-negative, got {value!r}")
    return number


def positive(value: float, what: str) -> float:
    """Return a value as a float, refusing anything but a positive finite number."""
    number = _number(value, what)
    if not (math.isfinite(number) and number > 0.0):
        raise ModelError(f"{what} must be positive and finite, got {value!r}")
    return number


def _read(row: object, position: int, name: str) -> Any:
    """Return a field of a pass record, a mapping or an object with the fields as attributes."""
    try:
        return row[name] if isinstance(row, Mapping) else getattr(row, name)
    except (KeyError, AttributeError) as error:
        raise SerializationError(f"pass {position} has no field {name!r}") from error


def pass_field[T](row: object, position: int, name: str, kind: type[T]) -> T:
    """Return a field of a pass record that is an instance of ``kind``.

    Args:
        row: The record, a mapping or an object with the fields as attributes.
        position: The position of the pass in the run, for the error message.
        name: The name of the field.
        kind: The type of the value. A boolean is no integer here.

    Raises:
        SerializationError: If the record has no such field, or its value has another type.
    """
    value = _read(row, position, name)
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        raise SerializationError(
            f"the field {name!r} of pass {position} is no {kind.__name__}: {value!r}"
        )
    return value


def pass_number(row: object, position: int, name: str) -> float:
    """Return a numeric field of a pass record as a float.

    The numbers of NumPy count as well, because a planner can keep records of its own.

    Raises:
        SerializationError: If the record has no such field, or its value is no number.
    """
    value = _read(row, position, name)
    if isinstance(value, bool) or not isinstance(value, Real):
        raise SerializationError(f"the field {name!r} of pass {position} is no number: {value!r}")
    return float(value)


def planning_window(times: Sequence[float], at: float, gain: float) -> float:
    """Return ``gain`` times the mean gap between the ascending ``times`` up to ``at``.

    The window is zero before the second of the times.
    """
    seen = bisect_right(times, at)
    if seen < 2:
        return 0.0
    return gain * (times[seen - 1] - times[0]) / (seen - 1)
