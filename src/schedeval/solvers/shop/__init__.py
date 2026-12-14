"""Solvers for the job shop.

A job shop is a problem whose tasks form chains, the jobs, and whose tasks each
have one mode that runs them on one machine, the shape ``"job-shop"`` of
:data:`~schedeval.core.model.SHAPES`. A solver of this package names the
shape in :attr:`~schedeval.core.solver.SolverInfo.shape`, so the search
raises :class:`~schedeval.core.errors.UnsupportedProblemError` for a
problem without it, and a campaign excludes the pairing and records the
missing shape.

:func:`register` adds the solvers of the package to a registry.
"""

from __future__ import annotations

from collections.abc import Callable

from schedeval.core.solver import Solver
from schedeval.solvers.registry import SolverRegistry
from schedeval.solvers.shop.annealing import ShopAnnealing
from schedeval.solvers.shop.brkga import ShopBrkga
from schedeval.solvers.shop.genetic import ShopSteadyStateGa
from schedeval.solvers.shop.insertion import WernerWinklerInsertion
from schedeval.solvers.shop.rules import GtMostWorkRemaining, GtShortestProcessingTime
from schedeval.solvers.shop.sampling import ShopRandomSampling
from schedeval.solvers.shop.swarm import ShopParticleSwarm
from schedeval.solvers.shop.tabu import ShopTabuSearch

__all__ = ["register"]

# The solver classes of the package, in the order they register.
_SOLVERS: tuple[Callable[..., Solver], ...] = (
    ShopRandomSampling,
    ShopAnnealing,
    ShopSteadyStateGa,
    ShopParticleSwarm,
    GtShortestProcessingTime,
    GtMostWorkRemaining,
    WernerWinklerInsertion,
    ShopTabuSearch,
    ShopBrkga,
)


def register(registry: SolverRegistry) -> None:
    """Add the job-shop solvers to ``registry``."""
    for factory in _SOLVERS:
        registry.register(factory)
