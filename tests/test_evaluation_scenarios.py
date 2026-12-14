from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from math import nan
from unittest.mock import patch

import pytest

from geometry_dash_ai.evaluation.reference import ReferenceSimulator, has_surviving_route
from geometry_dash_ai.evaluation.scenarios import (
    MAX_CASE_INDEX,
    MAX_GENERATION_ATTEMPTS,
    MAX_SEED,
    Difficulty,
    DifficultyFactors,
    ScenarioCategory,
    ScenarioGroup,
    ScenarioSplit,
    ScenarioUnavailable,
    VisualProfile,
    _difficulty_factors,
    _gap_intervals,
    categories_for_group,
    classify_difficulty,
    generate_scenario,
    replay_scenario,
)
from geometry_dash_ai.simulation.models import Action, GameMode, SimulationStatus


@pytest.mark.parametrize("category", tuple(ScenarioCategory))
def test_all_mechanics_are_certified_or_intentionally_blocked(category: ScenarioCategory) -> None:
    scenario = generate_scenario(1001, ScenarioSplit.VALIDATION, category, 0)
    level = scenario.level
    player = scenario.initial_state
    assert scenario.category.group in (
        ScenarioGroup.CUBE,
        ScenarioGroup.SHIP,
        ScenarioGroup.TRANSITION,
    )
    assert 240.0 <= level.length <= 1200.0
    assert 88.0 <= level.ceiling_y <= 176.0
    assert 150.0 <= player.vx == scenario.config.horizontal_speed <= 210.0
    assert 48.0 <= player.x <= 72.0
    assert len(level.floor) + len(level.blocks) + len(level.spikes) <= 24
    assert 0.0 <= scenario.geometry_uncertainty <= 0.4
    assert 0.0 <= scenario.case_seed < 2**53
    assert scenario.transitions == tuple(portal.mode for portal in level.portals)
    assert scenario.proven_impossible is (scenario.difficulty is Difficulty.POTENTIALLY_IMPOSSIBLE)
    assert replay_scenario(scenario.case_id) == scenario
    if scenario.proven_impossible:
        assert not has_surviving_route(level, scenario.config, player)


def test_replay_uses_original_draft_if_certification_changes() -> None:
    target = "geometry_dash_ai.evaluation.reference.has_surviving_route"
    with patch(target, side_effect=(False, False, True)) as cert:
        accepted = generate_scenario(MAX_SEED, "development", "single-spike", MAX_CASE_INDEX)
        assert cert.call_count == 3
    with patch(target, return_value=True) as cert:
        earlier = generate_scenario(MAX_SEED, "development", "single-spike", MAX_CASE_INDEX)
        assert earlier.case_id != accepted.case_id
        assert earlier.level != accepted.level
        assert replay_scenario(accepted.case_id) == accepted
        assert cert.call_count == 1
    detached_state = accepted.initial_state
    detached_state.x = 1.0
    assert accepted.initial_state.x != detached_state.x


def test_split_namespaces_and_canonical_geometry_are_distinct() -> None:
    cases = [
        generate_scenario(34591, split, category, index)
        for split in ScenarioSplit
        for category in (
            ScenarioCategory.FLAT,
            ScenarioCategory.SHORT_GAP,
            ScenarioCategory.ROUND_TRIP,
        )
        for index in range(5)
    ]
    assert len({case.case_id for case in cases}) == len(cases)
    assert len({case.case_seed for case in cases}) == len(cases)
    assert len({case.level for case in cases}) == len(cases)
    by_group = [
        set(categories_for_group(group))
        for group in ScenarioGroup
        if group is not ScenarioGroup.ALL
    ]
    assert sum(map(len, by_group)) == len(set.union(*by_group)) == len(ScenarioCategory)


@pytest.mark.parametrize(
    ("field", "values"),
    (
        ("reaction_seconds", (1.0, 0.55, 0.31, 0.13)),
        ("timing_window_seconds", (0.50, 0.36, 0.20, 0.04)),
        ("landing_margin", (40.0, 18.0, 8.0, 2.0)),
        ("corridor_slack", (120.0, 79.0, 56.0, 20.0)),
        ("forward_speed", (150.0, 180.0, 195.0, 210.0)),
        ("geometry_uncertainty", (0.0, 0.11, 0.27, 0.40)),
    ),
)
def test_restricting_a_factor_cannot_make_case_easier(
    field: str, values: tuple[float, ...]
) -> None:
    ranks = [
        classify_difficulty(replace(DifficultyFactors(), **{field: value})).rank for value in values
    ]
    assert ranks == sorted(ranks)
    if field != "forward_speed":
        assert ranks[0] < ranks[-1]


def test_scenario_metadata_matches_mechanics() -> None:
    before = generate_scenario(99, "development", "spike-before-gap", 3)
    after = generate_scenario(99, "development", "spike-after-gap", 3)
    assert before.level.spikes[0].bounds.right < before.gap_intervals[0][0]
    assert after.level.spikes[0].x > after.gap_intervals[0][1]
    platform = generate_scenario(99, "development", "narrow-platform", 3)
    bounds = platform.level.blocks[0].bounds
    assert platform.gap_intervals[0][1] == bounds.x
    assert platform.gap_intervals[1][0] == bounds.right
    assert platform.difficulty_factors.landing_margin == pytest.approx((bounds.width - 24.0) / 2)
    tight = generate_scenario(99, "development", "tight-clearance", 3)
    broad = generate_scenario(99, "development", "wide-corridor", 3)
    assert tight.difficulty.rank > broad.difficulty.rank
    for name, profile in (
        ("transition-occlusion", VisualProfile.OCCLUSION),
        ("transition-decoy", VisualProfile.DECOY),
    ):
        transition = generate_scenario(99, "development", name, 3)
        assert transition.visual_profile is profile
        assert transition.transitions == (GameMode.SHIP, GameMode.CUBE)


def test_narrowing_a_generated_corridor_cannot_lower_its_difficulty() -> None:
    broad = generate_scenario(41, "development", "wide-corridor", 0)
    lower_ceiling = broad.start.y + broad.config.player_height + 8.0
    narrow = replace(broad.level, ceiling_y=lower_ceiling)
    factors = _difficulty_factors(
        narrow, broad.start, broad.config, broad.geometry_uncertainty, _gap_intervals(narrow)
    )
    assert broad.difficulty_factors.corridor_slack is not None
    assert factors.corridor_slack is not None
    assert factors.corridor_slack < broad.difficulty_factors.corridor_slack
    assert classify_difficulty(factors).rank >= broad.difficulty.rank


def test_rapid_portals_release_held_ship_input_before_reentry() -> None:
    scenario = generate_scenario(41, "development", "rapid-transitions", 0)
    assert scenario.transitions == (GameMode.SHIP, GameMode.CUBE, GameMode.SHIP, GameMode.CUBE)
    assert all(24.0 <= right.x - left.x <= 48.0 for left, right in pairwise(scenario.level.portals))
    simulator = ReferenceSimulator(scenario.level, scenario.config, scenario.initial_state)
    result = simulator.reset()
    transitions: list[GameMode] = []
    for _ in range(600):
        previous_mode = result.state.mode
        action = Action.HOLD if previous_mode is GameMode.SHIP else Action.RELEASE
        result = simulator.step(action)
        if result.transitions:
            assert not result.state.input_held
            transitions.extend(result.transitions)
        if result.status is not SimulationStatus.RUNNING:
            break
    assert tuple(transitions) == scenario.transitions
    assert result.status is SimulationStatus.COMPLETE


def test_invalid_arguments_replay_and_exhaustion() -> None:
    for seed in (-1, MAX_SEED + 1, True, 1.5):
        with pytest.raises(ValueError, match="seed"):
            generate_scenario(seed, "validation", "long-gap", 0)
    for index in (-1, MAX_CASE_INDEX + 1, True):
        with pytest.raises(ValueError, match="index"):
            generate_scenario(0, "validation", "long-gap", index)
    for split, category in (("other", "long-gap"), ("validation", "../files")):
        with pytest.raises(ValueError):
            generate_scenario(0, split, category, 0)
    real_id = generate_scenario(0, "validation", "long-gap", 0).case_id
    invalid_ids = ("", "../files", "x" * 1024, real_id[:-2] + "xx", real_id.replace("v1", "v2"))
    for case_id in invalid_ids:
        with pytest.raises(ValueError, match="scenario identifier"):
            replay_scenario(case_id)
    with pytest.raises(ValueError, match="finite"):
        DifficultyFactors(timing_window_seconds=nan)
    with (
        patch(
            "geometry_dash_ai.evaluation.reference.has_surviving_route", return_value=False
        ) as cert,
        pytest.raises(ScenarioUnavailable, match="no route certified"),
    ):
        generate_scenario(0, "development", "single-spike", 0)
    assert cert.call_count == MAX_GENERATION_ATTEMPTS
