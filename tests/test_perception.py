from __future__ import annotations

import unittest

import numpy as np

from geometry_dash_ai.tracking import GeometryFuser, PlayerTracker, ScrollEstimator
from geometry_dash_ai.vision import (
    ClassicalGeometryDetector,
    ClassicalPlayerDetector,
    PlayerMode,
)
from geometry_dash_ai.vision.coordinates import CoordinateTransform, local_geometry_from_screen
from geometry_dash_ai.vision.pipeline import PerceptionPipeline
from geometry_dash_ai.vision.planner_preview import preview_cube_plan
from tests.visual_fixtures import FLOOR_Y, frame, scene


class PerceptionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.player_detector = ClassicalPlayerDetector()
        self.geometry_detector = ClassicalGeometryDetector()

    def test_cube_and_ship_detection(self) -> None:
        cube = self.player_detector.detect(frame(scene()))
        ship = self.player_detector.detect(frame(scene(mode=PlayerMode.SHIP)))
        self.assertIsNotNone(cube)
        self.assertIsNotNone(ship)
        assert cube is not None and ship is not None
        self.assertIs(cube.mode, PlayerMode.CUBE)
        self.assertIs(ship.mode, PlayerMode.SHIP)
        self.assertGreater(cube.confidence, 0.5)

    def test_floor_spike_gap_and_block_detection(self) -> None:
        detected = self.geometry_detector.detect(frame(scene(noise=True)), None)
        self.assertGreaterEqual(len(detected.floors), 2)
        self.assertGreaterEqual(len(detected.spikes), 1)
        self.assertGreaterEqual(len(detected.solids), 1)
        gap_left = detected.floors[0].right
        gap_right = detected.floors[1].x
        self.assertGreater(gap_right, gap_left)

    def test_scaled_live_resolution_preserves_full_size_coordinates(self) -> None:
        enlarged = np.repeat(np.repeat(scene(), 4, axis=0), 4, axis=1)
        current = frame(enlarged)
        player = self.player_detector.detect(current)
        geometry = self.geometry_detector.detect(current, player)
        self.assertIsNotNone(player)
        assert player is not None
        self.assertAlmostEqual(player.bounds.x, 52.0 * 4.0, delta=4.0)
        self.assertAlmostEqual(player.bounds.width, 20.0 * 4.0, delta=4.0)
        self.assertGreaterEqual(len(geometry.spikes), 1)
        self.assertGreaterEqual(len(geometry.floors), 2)

    def test_coordinate_transform_uses_player_relative_y_up(self) -> None:
        detected_player = self.player_detector.detect(frame(scene()))
        assert detected_player is not None
        transform = CoordinateTransform(detected_player.bounds)
        x, y = transform.point(detected_player.bounds.x, detected_player.bounds.bottom)
        self.assertEqual((x, y), (0.0, 0.0))
        self.assertGreater(transform.point(100, FLOOR_Y)[1], -1.0)

    def test_pipeline_converts_geometry_and_flags_missing_player(self) -> None:
        pipeline = PerceptionPipeline(
            self.player_detector,
            self.geometry_detector,
            PlayerTracker(),
            GeometryFuser(),
            ScrollEstimator(),
        )
        snapshot = pipeline.process(frame(scene()))
        self.assertIsNotNone(snapshot.local_geometry)
        assert snapshot.local_geometry is not None
        self.assertGreaterEqual(len(snapshot.local_geometry.spikes), 1)
        self.assertIsNotNone(preview_cube_plan(snapshot))
        missing_frame = frame(scene(include_player=False), sequence=1, timestamp_ns=1_016_000_000)
        missing = pipeline.process(missing_frame)
        self.assertFalse(missing.perception_unreliable)
        eventual_missing = pipeline.process(
            frame(scene(include_player=False), sequence=2, timestamp_ns=2_000_000_000)
        )
        self.assertTrue(eventual_missing.perception_unreliable)
        self.assertIsNone(eventual_missing.local_geometry)

    def test_expired_position_cannot_bias_detection_toward_a_decoy(self) -> None:
        pipeline = PerceptionPipeline(
            self.player_detector,
            self.geometry_detector,
            PlayerTracker(),
            GeometryFuser(),
            ScrollEstimator(),
        )
        pipeline.process(frame(scene()))
        reappearance = scene(mode=PlayerMode.SHIP, player_x=200, player_y=64)
        reappearance[116:140, 52:72] = (255, 60, 200)
        snapshot = pipeline.process(frame(reappearance, sequence=1, timestamp_ns=2_000_000_000))
        self.assertIsNotNone(snapshot.raw_player)
        assert snapshot.raw_player is not None
        self.assertEqual(snapshot.raw_player.bounds.x, 200)
        self.assertIs(snapshot.tracked_player.mode, PlayerMode.SHIP)

    def test_local_geometry_never_exceeds_planner_limit(self) -> None:
        pipeline = PerceptionPipeline(
            self.player_detector,
            self.geometry_detector,
            PlayerTracker(),
            GeometryFuser(),
            ScrollEstimator(),
            maximum_geometry_items=4,
        )
        snapshot = pipeline.process(frame(scene()))
        assert snapshot.local_geometry is not None
        self.assertLessEqual(snapshot.local_geometry.item_count, 4)

    def test_cube_preview_uses_measured_support_and_preserves_airborne_state(self) -> None:
        for x, y, grounded in ((52, 70, False), (225, 68, True)):
            with self.subTest(grounded=grounded):
                pipeline = PerceptionPipeline(
                    self.player_detector, self.geometry_detector,
                    PlayerTracker(), GeometryFuser(), ScrollEstimator(),
                )
                snapshot = pipeline.process(frame(scene(player_x=x, player_y=y)))
                decision = preview_cube_plan(snapshot)
                self.assertIsNotNone(decision)
                assert decision is not None
                jump_now = next(
                    candidate for candidate in decision.evaluated_candidates
                    if candidate.candidate.jump_delay_frames == 0
                )
                self.assertEqual(jump_now.trajectory.samples[0].grounded, grounded)
                self.assertEqual(jump_now.trajectory.jump_applied, grounded)

    def test_local_geometry_direct_conversion_requires_tracking(self) -> None:
        tracker = PlayerTracker()
        current = frame(scene())
        player = self.player_detector.detect(current)
        assert player is not None
        tracked = tracker.update(current, player)
        geometry = self.geometry_detector.detect(current, player)
        local = local_geometry_from_screen(tracked, geometry)
        self.assertGreaterEqual(len(local.floors), 1)
