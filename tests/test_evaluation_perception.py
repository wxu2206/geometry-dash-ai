from dataclasses import replace

import numpy as np
import pytest

from geometry_dash_ai.config.settings import AppConfig
from geometry_dash_ai.evaluation.perception import (
    ConfidenceDiagnostics,
    PerceptionEvaluator,
    to_planner_observation,
)
from geometry_dash_ai.evaluation.reference import ReferenceSimulator
from geometry_dash_ai.evaluation.render import (
    RenderProfile,
    profile_for_scenario,
    render_observation,
)
from geometry_dash_ai.evaluation.scenarios import generate_scenario
from geometry_dash_ai.simulation.models import (
    Block,
    FloorSegment,
    GameMode,
    Level,
    PlayerState,
    Rect,
    SimulationStatus,
    Spike,
    StepResult,
)
from geometry_dash_ai.vision.models import GeometryDetection, PlayerMode, ScreenBox
from geometry_dash_ai.vision.pipeline import build_pipeline


def _scene() -> tuple[Level, StepResult]:
    level = Level(
        420.0,
        (FloorSegment(0.0, 120.0), FloorSegment(180.0, 420.0)),
        ceiling_y=112.0,
        blocks=(Block(Rect(210.0, 40.0, 40.0, 20.0)),),
        spikes=(Spike(90.0, 0.0),),
    )
    result = StepResult(PlayerState(x=25.0), SimulationStatus.RUNNING, 0.0, 0.0, None)
    return level, result


def test_renderer_projects_physical_heights_deterministically() -> None:
    level, result = _scene()
    first = render_observation(result, level, 1, 10)
    repeated = render_observation(result, level, 1, 10)
    assert np.array_equal(first.frame.image, repeated.frame.image)
    assert first.truth == repeated.truth
    assert first.truth.solids == (ScreenBox(158.0, 100.0, 30.0, 15.0),)
    assert first.truth.ceiling == ScreenBox(0.0, 57.0, 320.0, 4.0)
    assert tuple(first.frame.image[105, 170]) == (220, 220, 220)
    assert tuple(first.frame.image[135, 170]) == (18, 24, 40)
    assert tuple(first.frame.image[58, 250]) == (210, 210, 210)
    assert tuple(first.frame.image[20, 250]) == (18, 24, 40)


def test_renderer_clips_visible_objects_and_labels_occluded_player() -> None:
    level, result = _scene()
    visible = render_observation(result, level, 0, 10)
    occluded = render_observation(result, level, 0, 10, profile=RenderProfile(occlusion_x=(20, 30)))
    clipped = render_observation(replace(result, camera_x=102.0), level, 1, 20)
    assert visible.truth.player == occluded.truth.player
    assert visible.truth.player_visible
    assert occluded.truth.player_occluded and not occluded.truth.player_visible
    assert not np.array_equal(occluded.frame.image, visible.frame.image)
    assert clipped.truth.player is None
    assert clipped.truth.spikes == (ScreenBox(0.0, 127.0, 9.0, 18.0),)
    assert clipped.truth.floors[0].x == 0.0


def test_profiles_are_bounded() -> None:
    for kwargs in (
        {"contrast": float("nan")},
        {"decoy_offset": 1_000},
        {"occlusion_x": (10.0, 5.0)},
        {"decoy_x": (20.0, float("inf"))},
    ):
        with pytest.raises(ValueError):
            RenderProfile(**kwargs)


def test_geometry_uncertainty_changes_geometry_pixels_independently() -> None:
    level, result = _scene()
    nominal = render_observation(result, level, 1, 10)
    dimmed = render_observation(result, level, 1, 10, profile=RenderProfile(geometry_contrast=0.85))
    assert dimmed.truth == nominal.truth
    assert tuple(dimmed.frame.image[132, 25]) == tuple(nominal.frame.image[132, 25])
    assert np.all(dimmed.frame.image[146, 25] < nominal.frame.image[146, 25])


def test_production_perception_and_held_track_are_scored_separately() -> None:
    level, result = _scene()
    evaluator = PerceptionEvaluator()
    pipeline = build_pipeline(AppConfig())
    on = RenderProfile()
    off = RenderProfile(occlusion_x=(20, 30))
    for tick, profile in enumerate((on, off, off, on)):
        rendered = render_observation(result, level, tick, (tick + 1) * 16_666_667, profile=profile)
        snapshot = pipeline.process(rendered.frame)
        assessment = evaluator.add(rendered.truth, snapshot)
        assert not assessment.player_missing
        assert not assessment.false_player
        assert not assessment.track_lost
        observed = to_planner_observation(snapshot)
        if profile == off:
            assert observed is None
        else:
            assert observed is not None
            assert observed.mode is GameMode.CUBE
            assert observed.grounded
            assert abs(observed.width - 24.0) <= 1.5
            assert any(floor.height == 0.0 for floor in observed.geometry.floors)
    report = evaluator.report()
    assert report["player_detection"]["matches"] == 2
    assert report["tracking"]["continuity"] == 1.0
    assert report["confidence"]["occlusion"]["episodes"] == 1
    assert report["confidence"]["occlusion"]["mean_confidence_drop"] > 0.0
    assert report["confidence"]["occlusion"]["mean_recovery_frames"] == 0


def test_geometry_comparison_flags_missed_gaps_and_false_spikes() -> None:
    level, result = _scene()
    observation = render_observation(result, level, 1, 10)
    original = build_pipeline(AppConfig()).process(observation.frame)
    inaccurate = GeometryDetection(
        floors=(ScreenBox(0.0, 145.0, 320.0, 2.0),),
        spikes=(ScreenBox(240.0, 127.0, 18.0, 18.0),),
        confidence=0.9,
    )
    evaluator = PerceptionEvaluator()
    assessment = evaluator.add(observation.truth, replace(original, fused_geometry=inaccurate))
    assert assessment.gap_missed
    assert assessment.spike_false_positive and assessment.spike_missed
    assert assessment.floor_mismatch
    report = evaluator.report()
    assert report["gaps"] == {"visible": 1, "missed": 1}
    assert report["fused_geometry"]["spike"]["matches"] == 0


def test_adapter_withholds_planning_when_fresh_and_tracked_modes_disagree() -> None:
    level, result = _scene()
    rendered = render_observation(result, level, 1, 10)
    observed = build_pipeline(AppConfig()).process(rendered.frame)
    assert observed.raw_player is not None
    assert to_planner_observation(observed) is not None
    disagreement = replace(observed, raw_player=replace(observed.raw_player, mode=PlayerMode.SHIP))
    assert to_planner_observation(disagreement) is None


def test_detector_recovers_surface_edges_without_duplicate_solids() -> None:
    level, result = _scene()
    observation = render_observation(result, level, 1, 10)
    snapshot = build_pipeline(AppConfig()).process(observation.frame)
    assert snapshot.raw_geometry.floors == observation.truth.floors
    assert snapshot.raw_geometry.ceiling == observation.truth.ceiling
    assert snapshot.raw_geometry.solids == observation.truth.solids


@pytest.mark.parametrize("seed", [71, 73])
def test_unequal_touching_spikes_keep_individual_boxes(seed: int) -> None:
    scenario = generate_scenario(seed, "development", "spike-cluster", 0)
    result = ReferenceSimulator(scenario.level, scenario.config, scenario.initial_state).reset()
    rendered = render_observation(
        result,
        scenario.level,
        0,
        10,
        config=scenario.config,
        profile=profile_for_scenario(scenario),
    )
    raw = build_pipeline(AppConfig()).process(rendered.frame).raw_geometry
    assert len(raw.spikes) == 3
    for detected, expected in zip(raw.spikes, rendered.truth.spikes, strict=True):
        assert abs(detected.x - expected.x) <= 1
        assert abs(detected.width - expected.width) <= 1
        assert abs(detected.height - expected.height) <= 1
        assert detected.bottom == expected.bottom


@pytest.mark.parametrize("ceiling_attached", [True, False])
def test_adjacent_geometric_steps_keep_each_clearance(ceiling_attached: bool) -> None:
    level, result = _scene()
    blocks = tuple(
        Block(Rect(170.0 + index * 32.0, 112.0 - height if ceiling_attached else 0.0, 32.0, height))
        for index, height in enumerate((16.0, 24.0, 40.0))
    )
    modified = replace(level, blocks=blocks, floor=(FloorSegment(0.0, level.length),))
    rendered = render_observation(result, modified, 1, 10)
    detected = build_pipeline(AppConfig()).process(rendered.frame).raw_geometry
    assert set(detected.solids) == set(rendered.truth.solids)


def test_confidence_bins_keep_denominators_and_absent_values() -> None:
    diagnostic = ConfidenceDiagnostics()
    diagnostic.add(1.0, False)
    diagnostic.add(0.99, True)
    diagnostic.add(0.4, True)
    with pytest.raises(ValueError):
        diagnostic.add(float("inf"), True)
    report = diagnostic.report()
    assert report["interpretation"] == "heuristic_score"
    assert report["bins"][9]["mean_score"] == 0.995
    assert report["bins"][9]["empirical_correctness"] == 0.5
    assert report["bins"][0]["empirical_correctness"] is None
