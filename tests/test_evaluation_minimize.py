from __future__ import annotations

from dataclasses import replace

import pytest

from geometry_dash_ai.evaluation.minimize import ObstacleSubset, minimize_scenario
from geometry_dash_ai.evaluation.reference import ReferenceSimulator
from geometry_dash_ai.evaluation.scenarios import (
    Difficulty,
    EvaluationScenario,
    ScenarioCategory,
    ScenarioSplit,
    generate_scenario,
    replay_scenario,
)
from geometry_dash_ai.simulation.models import (
    Action,
    Block,
    SimulationStatus,
    Spike,
)


def _collision_label(scenario: EvaluationScenario) -> str | None:
    simulator = ReferenceSimulator(
        scenario.level, scenario.config, scenario.initial_state, measure_clearance=False,
    )
    for _ in range(300):
        result = simulator.step(Action.RELEASE)
        if result.collision:
            return result.collision.kind
        if result.status is SimulationStatus.COMPLETE:
            return None
    return "timeout"


def test_minimization_preserves_a_real_reference_failure_and_its_original_case() -> None:
    original = generate_scenario(27, ScenarioSplit.VALIDATION, ScenarioCategory.BLOCKED_CUBE, 4)
    wall = original.level.blocks[0]
    level = replace(
        original.level, spikes=(Spike(wall.bounds.right + 10.0, 0.0, 20.0, 20.0),),
    )
    trial = replace(original, level=level)
    result = minimize_scenario(trial, _collision_label)
    assert result is not None and result.locally_minimal
    assert result.failure == "block"
    assert result.original == trial
    assert result.reduced == original
    assert result.subset == ObstacleSubset((0,), ())
    assert result.subset.apply(trial) == result.reduced
    assert _collision_label(result.reduced) == result.failure
    assert _collision_label(ObstacleSubset((), (0,)).apply(trial)) == "spike"
    assert result == minimize_scenario(trial, _collision_label)


def test_minimization_replays_a_seeded_derivative_and_keeps_both_required_obstacles() -> None:
    original = generate_scenario(13, ScenarioSplit.DEVELOPMENT, ScenarioCategory.MIXED, 0)
    needed = original.level.blocks[0], original.level.spikes[1]

    def failure(case: EvaluationScenario) -> str | None:
        block, spike = needed
        if block in case.level.blocks and spike in case.level.spikes:
            return "mixed failure"
        return None

    result = minimize_scenario(original, failure)
    assert result is not None and result.locally_minimal
    assert result.subset == ObstacleSubset((0,), (1,))
    assert result.subset.apply(replay_scenario(original.case_id)) == result.reduced
    assert result.reduced.case_id == original.case_id
    assert result.reduced.case_seed == original.case_seed
    assert result.reduced.level.floor == original.level.floor
    assert result.reduced.level.portals == original.level.portals


def test_removed_block_recomputes_impossibility_and_retains_original_metadata() -> None:
    original = generate_scenario(4, ScenarioSplit.HOLDOUT, ScenarioCategory.BLOCKED_SHIP, 0)
    minimized = minimize_scenario(original, lambda case: f"seed-{case.seed}")
    assert minimized is not None and minimized.locally_minimal
    assert minimized.original.proven_impossible
    assert minimized.original.difficulty is Difficulty.POTENTIALLY_IMPOSSIBLE
    assert not minimized.reduced.proven_impossible
    assert minimized.reduced.difficulty is not Difficulty.POTENTIALLY_IMPOSSIBLE
    assert minimized.reduced.level.blocks == ()


def test_budget_is_an_exact_callback_bound_and_success_is_not_minimized() -> None:
    original = generate_scenario(1, ScenarioSplit.DEVELOPMENT, ScenarioCategory.WIDE_SPIKES, 0)
    calls = 0

    def failure(case: EvaluationScenario) -> str | None:
        nonlocal calls
        calls += 1
        return "collision" if case.level.spikes else None

    limited = minimize_scenario(original, failure, maximum_evaluations=1)
    assert limited is not None
    assert not limited.locally_minimal
    assert limited.evaluations == calls == 1
    assert limited.reduced == original
    assert minimize_scenario(original, lambda _: None) is None
    with pytest.raises(ValueError, match="evaluation limit"):
        minimize_scenario(original, failure, maximum_evaluations=True)
    with pytest.raises(ValueError, match="obstacle subset"):
        ObstacleSubset((), (2, 0)).apply(original)
    with pytest.raises(ValueError, match="obstacle subset"):
        ObstacleSubset((), (1, 1)).apply(original)


def test_minimization_rejects_oversized_custom_geometry_before_evaluation() -> None:
    original = generate_scenario(4, ScenarioSplit.DEVELOPMENT, ScenarioCategory.BLOCKED_CUBE, 0)
    blocks: tuple[Block, ...] = original.level.blocks * 25
    malformed = replace(original, level=replace(original.level, blocks=blocks))
    with pytest.raises(ValueError, match="too many obstacles"):
        minimize_scenario(malformed, lambda _: pytest.fail("called on oversized geometry"))
