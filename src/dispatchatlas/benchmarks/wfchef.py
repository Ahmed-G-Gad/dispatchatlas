"""Generating workflow instances with the WfChef recipes of WfCommons.

WfChef (Coleman, Casanova and Ferreira da Silva 2021) analyses recorded
executions of one application and builds a recipe from them. The recipe holds
the repeated substructures of the recorded task graphs and the distributions
fitted to their runtimes and file sizes. It generates a graph of a requested
size by repeating the substructures, then draws the runtimes and the file
sizes. The optional package ``wfcommons`` provides the recipes. The
``wfcommons`` extra of DispatchAtlas installs it.

:func:`generate_workflow` runs one recipe and returns a
:class:`GeneratedWorkflow`, whose document
:func:`~dispatchatlas.benchmarks.wfcommons.read_wfcommons` reads onto a
platform::

    from dispatchatlas.benchmarks import read_wfcommons
    from dispatchatlas.benchmarks.wfchef import generate_workflow

    generated = generate_workflow("Montage", 500, seed=1)
    generated.save("montage-500.json")
    problem = read_wfcommons("montage-500.json", platform)

A recipe draws from the global generators of :mod:`random` and NumPy and takes
no seed. :func:`generate_workflow` therefore seeds both generators before the
draw and gives them their former states back afterwards. A recipe also writes
values that come from neither generator: random file identifiers, the time,
and the name of the user. :func:`reproducible_document` replaces them by fixed
values. Equal arguments then give equal bytes in every process, as long as the
versions of ``wfcommons``, NumPy, SciPy and networkx are the same: the recipes
draw runtimes and file sizes with the distributions of SciPy and copy graphs of
networkx. A record of an instance names these versions, as
``generator_versions(["wfcommons", "scipy", "networkx"])`` of
:mod:`~dispatchatlas.benchmarks.manifest` returns them.
"""

from __future__ import annotations

import importlib
import json
import random
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from dispatchatlas.benchmarks._common import check_int, check_seed
from dispatchatlas.core.errors import ConfigError, MissingDependencyError
from dispatchatlas.core.io import atomic_write_text, sha256

__all__ = [
    "SMALLEST_REQUESTS",
    "GeneratedWorkflow",
    "feasible_request",
    "generate_workflow",
    "reproducible_document",
    "wfcommons_version",
]

SMALLEST_REQUESTS: Mapping[str, int] = MappingProxyType(
    {
        "Montage": 60,
        "Epigenomics": 43,
        "Genome": 54,
        "Seismology": 103,
        "Soykb": 98,
        "Blast": 45,
        "Srasearch": 24,
        "Cycles": 69,
        "Bwa": 106,
    }
)
"""Recipes of wfcommons 1.6, each with the smallest number of tasks it accepts.

``Genome`` is the 1000Genome workflow. The numbers are measurements: every
recipe refuses the request one below its entry. At its entry a recipe generates
two tasks fewer than requested, because it counts a source and a sink that the
instance does not hold. The recipe ``Rnaseq`` of that version is left out,
because the tasks it generates have no dependencies.
"""

_PACKAGE = "wfcommons"
_FEATURE = "Generating workflows with WfChef recipes"

_REQUESTS_TRIED = 30
"""Consecutive requests that :func:`generate_workflow` tries before it gives up."""

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

_EPOCH = "1970-01-01T00:00:00+00:00"
"""The time stamp of every reproducible document."""


def wfcommons_version() -> str:
    """Return the version of the installed ``wfcommons`` package.

    Raises:
        MissingDependencyError: If the package is not installed.
    """
    try:
        return metadata.version(_PACKAGE)
    except metadata.PackageNotFoundError as error:
        raise MissingDependencyError(_PACKAGE, _PACKAGE, _FEATURE) from error


@dataclass(frozen=True)
class GeneratedWorkflow:
    """One workflow instance that a WfChef recipe generated.

    Attributes:
        recipe: Name of the recipe, a key of :data:`SMALLEST_REQUESTS`.
        size: Number of tasks the caller asked for.
        requested: Number of tasks the recipe was asked for. It exceeds
            ``size`` when the recipe accepts no request that small.
        generated: Number of tasks of the instance, at most ``requested``.
        seed: Seed of the draw.
        document: The instance in the WfFormat JSON format, as
            :func:`reproducible_document` returns it.
    """

    recipe: str
    size: int
    requested: int
    generated: int
    seed: int
    document: dict[str, Any] = field(hash=False)

    def dumps(self) -> str:
        """Return the document as the JSON text that :meth:`save` writes."""
        return json.dumps(self.document, indent=1, ensure_ascii=False) + "\n"

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of the file that :meth:`save` writes."""
        return sha256(self.dumps().encode("utf-8"))

    def save(self, path: str | Path) -> Path:
        """Write the document to ``path`` atomically, as UTF-8 text. Returns the path."""
        return atomic_write_text(Path(path), self.dumps())


def feasible_request(recipe: str, size: int) -> int:
    """Return the request to make of ``recipe`` for an instance of about ``size`` tasks.

    Args:
        recipe: Name of a recipe, a key of :data:`SMALLEST_REQUESTS`.
        size: The number of tasks wanted.

    Returns:
        ``size``, or the smallest request the recipe accepts when that is
        larger.

    Raises:
        ConfigError: If the recipe is unknown or ``size`` is not a positive
            integer.
    """
    if recipe not in SMALLEST_REQUESTS:
        raise ConfigError(f"unknown recipe {recipe!r}. Recipes: {', '.join(SMALLEST_REQUESTS)}")
    try:
        check_int("size", size)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    return max(size, SMALLEST_REQUESTS[recipe])


def generate_workflow(
    recipe: str, size: int, seed: int, *, author: str = "unknown"
) -> GeneratedWorkflow:
    """Generate one workflow instance of about ``size`` tasks.

    The recipe is asked for :func:`feasible_request` tasks. When it refuses
    that number, the next larger one is tried, up to 30 numbers in all, and
    every attempt starts from the same seeded generators.

    Args:
        recipe: Name of a recipe, a key of :data:`SMALLEST_REQUESTS`.
        size: The number of tasks wanted.
        seed: Seed of the draw, a non-negative integer. :mod:`random` receives
            the seed itself and NumPy the seed modulo ``2**32``.
        author: Name written as the author of the document.

    Returns:
        The instance.

    Raises:
        ConfigError: If an argument is invalid, or the recipe refuses every
            number of tasks that is tried.
        MissingDependencyError: If ``wfcommons`` is not installed.
    """
    request = feasible_request(recipe, size)
    try:
        check_seed(seed)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    generator, recipe_class = _wfcommons(recipe)
    for requested in range(request, request + _REQUESTS_TRIED):
        with _seeded(seed):
            try:
                workflow = generator(recipe_class.from_num_tasks(requested)).build_workflow()
            except ValueError:
                continue
            workflow.generate_json()
        document = reproducible_document(workflow.workflow_json, author=author)
        generated = len(document["workflow"]["specification"]["tasks"])
        return GeneratedWorkflow(recipe, size, requested, generated, seed, document)
    raise ConfigError(
        f"the recipe {recipe} refuses every request from {request} to "
        f"{request + _REQUESTS_TRIED - 1} tasks"
    )


def reproducible_document(
    document: Mapping[str, Any], *, author: str = "unknown"
) -> dict[str, Any]:
    """Return a copy of a WfFormat document without the values that differ between runs.

    The creation and execution times become the start of 1970, the author
    becomes ``author`` with an unknown address, and every UUID, which WfChef
    uses in file identifiers, becomes ``f`` and a number of seven digits. The
    numbers follow the order in which the identifiers first appear, so an
    identifier keeps one name throughout the document.

    Args:
        document: The document. It is not modified.
        author: Name written as the author.

    Returns:
        The new document.
    """
    names: dict[str, str] = {}

    def rename(match: re.Match[str]) -> str:
        return names.setdefault(match.group(0), f"f{len(names):07d}")

    fixed: dict[str, Any] = json.loads(_UUID.sub(rename, json.dumps(document)))
    fixed["createdAt"] = _EPOCH
    fixed["author"] = {"name": author, "email": "unknown"}
    execution = fixed.get("workflow", {}).get("execution", {})
    if "executedAt" in execution:
        execution["executedAt"] = _EPOCH
    return fixed


@contextmanager
def _seeded(seed: int) -> Iterator[None]:
    """Seed the global generators of ``random`` and NumPy, and restore them afterwards."""
    state, legacy_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed % 2**32)
    try:
        yield
    finally:
        random.setstate(state)
        np.random.set_state(legacy_state)


def _wfcommons(recipe: str) -> tuple[Any, Any]:
    """Return the workflow generator of ``wfcommons`` and the class of ``recipe``."""
    try:
        package = importlib.import_module(_PACKAGE)
        recipes = importlib.import_module(f"{_PACKAGE}.wfchef.recipes")
    except ModuleNotFoundError as error:
        if (error.name or "").partition(".")[0] != _PACKAGE:
            raise
        raise MissingDependencyError(_PACKAGE, _PACKAGE, _FEATURE) from error
    return package.WorkflowGenerator, getattr(recipes, f"{recipe}Recipe")
