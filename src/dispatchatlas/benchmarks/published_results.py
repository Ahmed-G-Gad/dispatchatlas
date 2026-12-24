"""Makespans that articles print for their own methods on the instances of a suite.

A published result is a value for comparison and not a best-known bound: the average or the
best makespan that one method reached over the runs of its article, on that article's machine
and under its stop rule. This module reads the results recorded for a suite in
``dispatchatlas/data/results`` as :class:`PublishedResult` objects. Best-known bounds are in
:mod:`dispatchatlas.benchmarks.bounds` and :mod:`dispatchatlas.benchmarks.bound_lists`.

The file of a suite is ``<suite id>.toml``. Each result has a table with ``source``, a key of
the bibliography (:mod:`dispatchatlas.references`), ``method``, ``statistic``, ``runs`` and
``where``, the table, pages and column that print it, and a table ``makespans`` with one value
per instance::

    [peng2015tabu]
    source = "peng2015tabu"
    method = "tabu search with path relinking"
    statistic = "mean"
    runs = 10
    where = "Table 8, p. 160, column Mav under TS/PR"

    [peng2015tabu.makespans]
    ta01 = 1231.0

The recorded results are:

- for ``"taillard-job-shop"``, ta01 to ta50, the average makespans of the biased random-key
  genetic algorithm with local search of Gonçalves and Resende (2014) and of the tabu search
  with path relinking of Peng, Lü and Cheng (2015), each over ten runs, and
- for ``"demirkol-job-shop"``, dmu66 to dmu80, the best makespans of the tabu search of Zhang
  et al. (2007) over three runs. The article's table prints only the instances of this suite on
  which it improved the upper bound known at the time. All fifteen of dmu66 to dmu80 are among
  them, and its other 36 instances are not recorded.

Example::

    from dispatchatlas.benchmarks.published_results import published_results

    result = published_results("taillard-job-shop")["peng2015tabu"]
    print(result.method, result.statistic, result.runs, result.makespans["ta21"])
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from types import MappingProxyType
from typing import Any, Literal

from dispatchatlas.benchmarks.suites import suite
from dispatchatlas.core.errors import ConfigError
from dispatchatlas.references import bibliography

__all__ = ["PublishedResult", "Statistic", "published_results"]

type Statistic = Literal["mean", "best"]
"""What a printed makespan is over the runs of its article: their average or their smallest."""

_KEYS = ("source", "method", "statistic", "runs", "where", "makespans")


@dataclass(frozen=True, slots=True)
class PublishedResult:
    """The makespans that one article prints for one method.

    Attributes:
        id: Identifier of the result in the file of its suite.
        source: Key of the article in the bibliography.
        method: Name of the method.
        statistic: ``"mean"`` for the average makespan of the runs, ``"best"`` for the smallest.
        runs: Number of runs per instance.
        where: The table, pages and column that print the values.
        makespans: The printed makespan of each instance that has a recorded value, in the order
            of the suite. An instance without one is no key.
    """

    id: str
    source: str
    method: str
    statistic: Statistic
    runs: int
    where: str
    makespans: Mapping[str, float]


def published_results(suite_id: str) -> Mapping[str, PublishedResult]:
    """Return the published results recorded for a suite, by id.

    The file is checked as a whole. It is refused when a result lacks a key or has an unknown
    one, when its source is not a key of the bibliography, when it names an instance that the
    suite does not have, or when a value has the wrong form.

    Args:
        suite_id: Id of a suite, for example ``"taillard-job-shop"``.

    Returns:
        A read-only mapping from the id of a result to the result. A result can hold a part of
        the suite only (see above).

    Raises:
        ConfigError: If the suite is unknown, no results are recorded for it, or its file is
            refused.
    """
    return _read(suite_id)


@cache
def _read(suite_id: str) -> Mapping[str, PublishedResult]:
    instances = suite(suite_id).instances
    folder = files("dispatchatlas.data").joinpath("results")
    path = folder.joinpath(f"{suite_id}.toml")
    if not path.is_file():
        recorded = sorted(
            item.name.removesuffix(".toml")
            for item in folder.iterdir()
            if item.name.endswith(".toml")
        )
        raise ConfigError(
            f"no published results are recorded for suite {suite_id!r}. Recorded: {recorded}"
        )
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(
            f"the published results of suite {suite_id!r} are not valid TOML: {error}"
        ) from error
    return _parse(suite_id, document, instances)


def _parse(
    suite_id: str, document: Mapping[str, Any], instances: Collection[str]
) -> Mapping[str, PublishedResult]:
    """Check a document of published results and build its results."""
    return MappingProxyType(
        {
            name: _result(
                f"published results of suite {suite_id!r}, {name!r}", name, table, instances
            )
            for name, table in document.items()
        }
    )


def _result(where: str, name: str, table: object, instances: Collection[str]) -> PublishedResult:
    """Check the table of one result and build it."""
    if not isinstance(table, Mapping):
        raise ConfigError(f"{where}: must be a table, got {table!r}")
    absent = [key for key in _KEYS if key not in table]
    if absent:
        raise ConfigError(f"{where}: missing {absent}")
    unknown = sorted(set(table) - set(_KEYS))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")
    source = _text(where, "source", table["source"])
    if source not in bibliography():
        raise ConfigError(
            f"{where}: unknown source {source!r}. A source is a key of the bibliography"
        )
    runs = table["runs"]
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ConfigError(f"{where}: runs must be a positive integer, got {runs!r}")
    return PublishedResult(
        id=name,
        source=source,
        method=_text(where, "method", table["method"]),
        statistic=_statistic(where, table["statistic"]),
        runs=runs,
        where=_text(where, "where", table["where"]),
        makespans=_makespans(where, table["makespans"], instances),
    )


def _makespans(where: str, values: object, instances: Collection[str]) -> Mapping[str, float]:
    """Return the makespans in the order of the suite, refusing an unknown instance or value."""
    if not isinstance(values, Mapping) or not values:
        raise ConfigError(f"{where}: makespans must be a table with at least one instance")
    unknown = [name for name in values if name not in instances]
    if unknown:
        raise ConfigError(f"{where}: the suite has no instances {unknown}")
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ConfigError(
                f"{where}: the makespan of {name} must be a positive number, got {value!r}"
            )
    return MappingProxyType({name: float(values[name]) for name in instances if name in values})


def _statistic(where: str, value: object) -> Statistic:
    if value == "mean":
        return "mean"
    if value == "best":
        return "best"
    raise ConfigError(f"{where}: statistic must be 'mean' or 'best', got {value!r}")


def _text(where: str, name: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ConfigError(f"{where}: {name} must be a text without outer blanks, got {value!r}")
    return value
