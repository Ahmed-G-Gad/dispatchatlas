"""Exception hierarchy shared by every SchedEval package.

Every error raised on purpose by the library derives from
:class:`SchedEvalError`, so callers can catch the whole family with one
clause. The concrete classes also derive from the matching built-in exception
(``ValueError``, ``RuntimeError``, ``ImportError``), so generic handlers keep
working.
"""

from __future__ import annotations

__all__ = [
    "ConfigError",
    "MissingDependencyError",
    "ModelError",
    "SchedEvalError",
    "SerializationError",
    "SolverError",
    "UnsupportedProblemError",
]


class SchedEvalError(Exception):
    """Base class of every error raised on purpose by SchedEval."""


class ModelError(SchedEvalError, ValueError):
    """A problem, task, resource, or schedule violates the data model.

    Attributes:
        issues: One human-readable line per detected defect. A problem that
            fails several checks reports all of them at once.
    """

    def __init__(self, message: str, issues: tuple[str, ...] = ()) -> None:
        self.issues = issues
        if issues:
            message = message + "\n" + "\n".join(f"  - {issue}" for issue in issues)
        super().__init__(message)


class SerializationError(SchedEvalError, ValueError):
    """A document cannot be read or written in a SchedEval format."""


class ConfigError(SchedEvalError, ValueError):
    """A configuration file or parameter set is invalid."""


class SolverError(SchedEvalError, RuntimeError):
    """A solver cannot run as requested, for example with unbounded stop criteria."""


class UnsupportedProblemError(SolverError):
    """A solver was asked to solve a problem with features it does not model."""


class MissingDependencyError(SchedEvalError, ImportError):
    """An optional third-party package required by a feature is not installed.

    The message names the package and the extra of SchedEval that
    provides it, for example ``exact`` for OR-Tools.
    """

    def __init__(self, package: str, extra: str, feature: str) -> None:
        self.package = package
        self.extra = extra
        super().__init__(
            f"{feature} requires the optional package '{package}'. "
            f"Install the '{extra}' extra of schedeval, which provides it."
        )
