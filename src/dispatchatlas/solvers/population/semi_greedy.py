"""A genetic algorithm over task orders, level by level, with a semi-greedy start."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from dispatchatlas.core.solver import SolveResult, SolverInfo, StopCriteria
from dispatchatlas.solvers.priorities import upward_ranks
from dispatchatlas.solvers.search import Search

if TYPE_CHECKING:
    from dispatchatlas.core.model import Problem
    from dispatchatlas.solvers.evaluation import Score

__all__ = [
    "SemiGreedyGeneticAlgorithm",
    "exchange_crossover",
    "exchange_mutation",
    "precedence_levels",
    "semi_greedy_order",
]


def precedence_levels(problem: Problem) -> list[int]:
    """Level of each task: 0 without predecessors, else one more than its highest predecessor."""
    levels = [0] * problem.size
    for task in problem.topological_order:
        for before in problem.predecessors[task]:
            levels[task] = max(levels[task], levels[before] + 1)
    return levels


def semi_greedy_order(
    levels: Sequence[int], weights: Sequence[float], rng: random.Random
) -> list[int]:
    """Draw an order that lists the tasks level by level.

    Within a level the tasks are drawn one at a time without replacement, each
    with a probability proportional to its weight among those left, or
    uniformly when the weights left are all zero.
    """
    members: dict[int, list[int]] = {}
    for task, level in enumerate(levels):
        members.setdefault(level, []).append(task)
    order: list[int] = []
    for level in sorted(members):
        left = members[level]
        while left:
            total = sum(weights[task] for task in left)
            if total > 0.0:
                chosen = rng.choices(range(len(left)), [weights[task] for task in left])[0]
            else:
                chosen = rng.randrange(len(left))
            order.append(left.pop(chosen))
    return order


def exchange_crossover(
    first: Sequence[int], second: Sequence[int], levels: Sequence[int], rng: random.Random
) -> tuple[list[int], list[int]]:
    """Exchange the parents' tasks at the positions of a random binary mask.

    At each masked position whose two tasks share a level the children
    exchange them. The exchange would leave each child with one task twice, so
    the second copy takes the task that was given away: each child swaps two of
    its own tasks of one level and stays a permutation that respects precedence.
    """
    one, two = list(first), list(second)
    at_one = {task: position for position, task in enumerate(one)}
    at_two = {task: position for position, task in enumerate(two)}
    for position in range(len(one)):
        if rng.random() >= 0.5:
            continue
        a, b = one[position], two[position]
        if a == b or levels[a] != levels[b]:
            continue
        for order, where, old, new in ((one, at_one, a, b), (two, at_two, b, a)):
            other = where[new]
            order[position], order[other] = new, old
            where[new], where[old] = position, other
    return one, two


def exchange_mutation(order: Sequence[int], levels: Sequence[int], rng: random.Random) -> list[int]:
    """Exchange the tasks at two random positions if they share a level."""
    result = list(order)
    if len(result) > 1:
        i, j = rng.sample(range(len(result)), 2)
        if levels[result[i]] == levels[result[j]]:
            result[i], result[j] = result[j], result[i]
    return result


type _Individual = tuple[Score, list[int]]


@dataclass(frozen=True)
class SemiGreedyGeneticAlgorithm:
    """SG-NSGA-II of Karami, Azizi and Ahmadizar (2024) for one objective.

    The method searches the order of the tasks only. The schedule builder walks
    an order and gives each task the mode that finishes it earliest. Orders
    list the tasks by their level in the precedence graph
    (:func:`precedence_levels`), so every order respects precedence. The run
    is:

    1. **start**: ``population_size`` orders drawn by
       :func:`semi_greedy_order` with the upward ranks of HEFT as weights.
    2. **selection**: each parent is the better of two individuals drawn uniformly
       with replacement, one of the two at random on a tie.
    3. **crossover**: with probability ``crossover_rate``, two parents give two
       children by :func:`exchange_crossover`, otherwise the children copy them.
    4. **mutation**: with probability ``mutation_rate`` per child, one
       :func:`exchange_mutation`, which changes nothing when the two tasks
       drawn lie on different levels.
    5. **survival**: the best ``population_size`` of the individuals and the
       ``offspring_size`` children form the next population, individuals before
       children on ties.

    One generation is one iteration, and every child costs one evaluation. A
    problem with one task per level has a single order, so the run ends after it.

    The source minimises makespan and energy. This solver minimises the
    problem's primary objective, so it differs from the source as follows:

    - a task goes to the mode that finishes it first, where the source takes
      the lowest weighted sum of normalised finish time and normalised energy.
    - selection and survival read the objective, which is what non-dominated
      rank reduces to with one objective, and use no crowding distance.
    - the builder may fill an idle gap on a resource, as it does for every
      solver of this package, where the source starts a task after the last one
      on its machine.

    The source leaves three points open, settled here as follows:

    - it gives no crossover probability. Its pseudocode always crosses, so
      ``crossover_rate`` defaults to 1.
    - its number of children per generation is ambiguous. ``offspring_size``
      defaults to ``population_size``, as in NSGA-II (Deb et al. 2002).
    - its formula for the roulette wheel does not define a probability. The
      wheel here is proportional to the upward rank.

    Attributes:
        population_size: Individuals per generation, at least 2.
        crossover_rate: Probability that two parents are crossed.
        mutation_rate: Probability that a child is mutated.
        offspring_size: Children per generation, at least 1, or ``None`` for
            ``population_size``.
    """

    population_size: int = 100
    crossover_rate: float = 1.0
    mutation_rate: float = 0.2
    offspring_size: int | None = None

    info: ClassVar[SolverInfo] = SolverInfo(
        id="semi-greedy-genetic-algorithm",
        name="Semi-greedy genetic algorithm",
        family="population",
        summary="Evolves task orders that list the precedence graph level by level, drawn at "
        "first by a roulette wheel on upward ranks, by exchanging tasks of one level, and "
        "lets the schedule builder pick each task's earliest-finishing mode.",
        references=("karami2024biobjective", "deb2002fast", "topcuoglu2002performance"),
    )

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must lie in [0, 1]")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must lie in [0, 1]")
        if self.offspring_size is not None and self.offspring_size < 1:
            raise ValueError("offspring_size must be at least 1")

    def solve(self, problem: Problem, stop: StopCriteria, seed: int = 0) -> SolveResult:
        """Evolve the orders until a stop criterion fires."""
        search = Search(problem, stop, seed, self.info)
        with search:
            levels = precedence_levels(problem)
            if len(set(levels)) == problem.size:
                # One task per level: a single order exists.
                search.evaluate(sorted(range(problem.size), key=levels.__getitem__))
                return search.result()
            weights = upward_ranks(problem)
            population = [
                self._individual(search, semi_greedy_order(levels, weights, search.rng))
                for _ in range(self.population_size)
            ]
            while True:
                search.next_iteration()
                children = self._children(search, population, levels)
                population = sorted([*population, *children], key=lambda individual: individual[0])[
                    : self.population_size
                ]
        return search.result()

    @staticmethod
    def _individual(search: Search, order: list[int]) -> _Individual:
        return search.evaluate(order), order

    def _children(
        self, search: Search, population: Sequence[_Individual], levels: Sequence[int]
    ) -> list[_Individual]:
        rng = search.rng
        size = self.population_size if self.offspring_size is None else self.offspring_size
        children: list[_Individual] = []
        while len(children) < size:
            first, second = self._select(population, rng), self._select(population, rng)
            pair: tuple[Sequence[int], Sequence[int]] = (first, second)
            if rng.random() < self.crossover_rate:
                pair = exchange_crossover(first, second, levels, rng)
            for order in pair[: size - len(children)]:
                mutate = rng.random() < self.mutation_rate
                child = exchange_mutation(order, levels, rng) if mutate else list(order)
                children.append(self._individual(search, child))
        return children

    @staticmethod
    def _select(population: Sequence[_Individual], rng: random.Random) -> list[int]:
        """Return the better of two individuals drawn with replacement, either one on a tie."""
        one = population[rng.randrange(len(population))]
        two = population[rng.randrange(len(population))]
        # Both draws are uniform, so taking the first on a tie is a random choice.
        return two[1] if two[0] < one[0] else one[1]
