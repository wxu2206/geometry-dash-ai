"""Bounded obstacle-subset minimization for reproduced synthetic failures."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import ceil
from typing import Generic, TypeVar

from geometry_dash_ai.evaluation.scenarios import (
    EvaluationScenario,
    _difficulty_factors,
    _gap_intervals,
    _has_blocking_wall,
    classify_difficulty,
)

MAX_MINIMIZATION_EVALUATIONS = 128
MAX_MINIMIZATION_OBSTACLES = 24
Failure = TypeVar("Failure", bound=str)


@dataclass(frozen=True, slots=True)
class ObstacleSubset:
    """Original block and spike indices retained in a derived case."""

    blocks: tuple[int, ...]
    spikes: tuple[int, ...]

    def apply(self, scenario: EvaluationScenario) -> EvaluationScenario:
        """Recreate the derivative while keeping seed, spawn, and visual profile."""
        world = scenario.level
        _validate_indices(self.blocks, len(world.blocks))
        _validate_indices(self.spikes, len(world.spikes))
        level = replace(
            world,
            blocks=tuple(world.blocks[index] for index in self.blocks),
            spikes=tuple(world.spikes[index] for index in self.spikes),
        )
        if level == world:
            return scenario
        gaps = _gap_intervals(level)
        factors = _difficulty_factors(
            level, scenario.start, scenario.config, scenario.geometry_uncertainty, gaps,
        )
        impossible = _has_blocking_wall(level)
        return replace(
            scenario,
            level=level,
            gap_intervals=gaps,
            difficulty_factors=factors,
            difficulty=classify_difficulty(factors, proven_impossible=impossible),
            proven_impossible=impossible,
        )


@dataclass(frozen=True, slots=True)
class MinimizationResult(Generic[Failure]):
    original: EvaluationScenario
    reduced: EvaluationScenario
    subset: ObstacleSubset
    failure: Failure
    evaluations: int
    locally_minimal: bool


def minimize_scenario(
    scenario: EvaluationScenario,
    failure: Callable[[EvaluationScenario], Failure | None],
    *,
    maximum_evaluations: int = 64,
) -> MinimizationResult[Failure] | None:
    """Delete chunks, then single obstacles, while reproducing the original failure label.

    The callback may include collision metadata in its label to preserve a more
    specific symptom. The result's subset is relative to the original case ID.
    """
    if type(maximum_evaluations) is not int or not (
        1 <= maximum_evaluations <= MAX_MINIMIZATION_EVALUATIONS
    ):
        raise ValueError("minimization evaluation limit is outside bounds")
    block_count = len(scenario.level.blocks)
    obstacle_count = block_count + len(scenario.level.spikes)
    if obstacle_count > MAX_MINIMIZATION_OBSTACLES:
        raise ValueError("too many obstacles to minimize")
    baseline = failure(scenario)
    if baseline is None:
        return None

    kept = tuple(range(obstacle_count))
    preserves: dict[tuple[int, ...], bool] = {kept: True}
    reduced = scenario
    subset = _subset(kept, block_count)
    partitions = 1
    while kept:
        chunk_size = ceil(len(kept) / partitions)
        for start in range(0, len(kept), chunk_size):
            trial = kept[:start] + kept[start + chunk_size :]
            candidate_subset = _subset(trial, block_count)
            if trial not in preserves:
                if len(preserves) == maximum_evaluations:
                    return MinimizationResult(
                        scenario, reduced, subset, baseline, len(preserves), locally_minimal=False,
                    )
                candidate = candidate_subset.apply(scenario)
                preserves[trial] = failure(candidate) == baseline
            if preserves[trial]:
                kept, subset = trial, candidate_subset
                reduced = subset.apply(scenario)
                partitions = max(1, partitions - 1)
                break
        else:
            if chunk_size == 1:
                break
            partitions = min(len(kept), partitions * 2)
    return MinimizationResult(
        scenario, reduced, subset, baseline, len(preserves), locally_minimal=True,
    )


def _subset(indices: tuple[int, ...], block_count: int) -> ObstacleSubset:
    return ObstacleSubset(
        tuple(index for index in indices if index < block_count),
        tuple(index - block_count for index in indices if index >= block_count),
    )


def _validate_indices(indices: tuple[int, ...], size: int) -> None:
    if (
        not isinstance(indices, tuple)
        or len(indices) > MAX_MINIMIZATION_OBSTACLES
        or any(type(index) is not int or not 0 <= index < size for index in indices)
        or indices != tuple(sorted(set(indices)))
    ):
        raise ValueError("invalid obstacle subset")
