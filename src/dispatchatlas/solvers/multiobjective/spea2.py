"""SPEA2: strength fitness, nearest-neighbour density, and archive truncation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from dispatchatlas.core.solver import SolverInfo
from dispatchatlas.solvers.multiobjective._loop import (
    Evolution,
    GenerationalSelection,
    Individual,
    MultiObjectiveEvolution,
    feasible_first,
    keep,
    tournament,
)
from dispatchatlas.solvers.multiobjective.selection import spea2_survival

__all__ = ["Spea2"]


class _StrengthSelection(GenerationalSelection):
    """Binary tournaments on SPEA2 fitness and the SPEA2 archive update."""

    def prepare(self, population: list[Individual]) -> list[Individual]:
        return self.survive([], population)

    def parents(
        self, population: Sequence[Individual], index: int
    ) -> tuple[Individual, Individual]:
        del index
        return tournament(population, self.rng), tournament(population, self.rng)

    def survive(
        self, population: list[Individual], offspring: list[Individual]
    ) -> list[Individual]:
        return feasible_first([*population, *offspring], self.size, _strength)


def _strength(individuals: list[Individual], size: int) -> list[Individual]:
    return keep(
        individuals, spea2_survival([individual.vector for individual in individuals], size)
    )


@dataclass(frozen=True)
class Spea2(MultiObjectiveEvolution):
    """The improved strength Pareto evolutionary algorithm of Zitzler, Laumanns and Thiele (2001).

    The population is the archive, of ``population_size`` individuals, and each
    generation breeds as many children from parents chosen by binary
    tournaments on fitness. Every individual of the archive and the children
    receives the SPEA2 fitness: the summed strengths of the individuals that
    dominate it, the strength being the number of individuals an individual dominates,
    plus a density ``1 / (sigma + 2)`` from the distance to the k-th nearest
    individual, ``k`` the square root of their number. All non-dominated individuals
    enter the next archive. A shortfall is filled with the dominated individuals of
    best fitness, and a surplus is removed one individual at a time, always the one
    closest to its nearest remaining neighbour, ties by the next nearest.
    Distances are measured after scaling each objective to the range of the
    individuals, so that they do not depend on the objectives' units. The paper
    uses raw objective values. Deadline overruns are handled by constrained
    domination.

    With one objective the fitness orders individuals by value, and the method
    keeps the best individuals.
    """

    info: ClassVar[SolverInfo] = SolverInfo(
        id="spea2",
        name="SPEA2",
        family="multi-objective",
        summary="Breeds task sequences and modes by binary tournaments on strength fitness, the "
        "summed strengths of dominating individuals plus a nearest-neighbour density, and keeps "
        "an archive of the non-dominated individuals, truncated by distance to the nearest "
        "neighbours.",
        references=("zitzler2001spea2", "deb2002fast", "davis1985applying"),
        multi_objective=True,
    )

    def selection(self, evolution: Evolution) -> GenerationalSelection:
        """Return the strength-fitness selection for one run."""
        return _StrengthSelection(evolution, self.population_size)
