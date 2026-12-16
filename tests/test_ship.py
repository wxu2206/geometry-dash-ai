from __future__ import annotations

import math
import unittest
from dataclasses import replace

from geometry_dash_ai.physics import (
    AABB,
    FloorSegment,
    LocalGeometry,
    ShipPhysicsParameters,
    ShipState,
    SolidRect,
    Spike,
)
from geometry_dash_ai.physics.ship import ShipInputEdge, ShipInputState, simulate_ship_trajectory
from geometry_dash_ai.planning import ShipPlannerConfig, plan_ship_action


class ShipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.physics = ShipPhysicsParameters()
        self.corridor = LocalGeometry(
            floors=(FloorSegment(-100.0, 1_000.0),),
            death_y=-50.0,
        )
        self.ship = ShipState(0.0, 80.0, 180.0, 0.0, 20.0, 16.0, False)

    def test_hold_rises_and_release_falls(self) -> None:
        held = simulate_ship_trajectory(self.ship, self.corridor, self.physics, (True,), 4)
        released = simulate_ship_trajectory(self.ship, self.corridor, self.physics, (False,), 4)
        self.assertGreater(held.samples[-1].y, self.ship.y)
        self.assertLess(released.samples[-1].y, self.ship.y)

    def test_floor_and_solid_collisions_are_detected(self) -> None:
        floor_ship = ShipState(0.0, 0.5, 100.0, -100.0, 20.0, 16.0, False)
        result = simulate_ship_trajectory(floor_ship, self.corridor, self.physics, (False,), 1)
        self.assertFalse(result.survived)
        self.assertEqual(result.collision_kind, "floor")
        ceiling = LocalGeometry(
            floors=(FloorSegment(-100.0, 1_000.0),),
            solids=(SolidRect(AABB(-100.0, 95.0, 1_000.0, 10.0), "ceiling"),),
            death_y=-50.0,
        )
        result = simulate_ship_trajectory(self.ship, ceiling, self.physics, (True,), 1)
        self.assertFalse(result.survived)
        self.assertEqual(result.collision_kind, "solid")

    def test_mpc_is_bounded_and_deterministic(self) -> None:
        config = ShipPlannerConfig(segments=5, segment_steps=2, maximum_candidates=12)
        first = plan_ship_action(self.ship, self.corridor, self.physics, config)
        second = plan_ship_action(self.ship, self.corridor, self.physics, config)
        self.assertEqual(first.hold, second.hold)
        self.assertEqual(len(first.candidates), 12)
        self.assertLessEqual(len(first.candidates), config.maximum_candidates)
        self.assertTrue(math.isfinite(first.selected_score))

    def test_hysteresis_preserves_safe_current_action(self) -> None:
        held_ship = ShipState(0.0, 80.0, 180.0, 0.0, 20.0, 16.0, True)
        decision = plan_ship_action(
            held_ship,
            self.corridor,
            self.physics,
            ShipPlannerConfig(hysteresis_margin=100.0),
        )
        self.assertTrue(decision.hold)

    def test_small_candidate_budgets_still_consider_both_first_actions(self) -> None:
        near_floor = ShipState(0.0, 2.0, 180.0, -35.0, 20.0, 16.0, False)
        for budget in (2, 3, 4, 7):
            with self.subTest(budget=budget):
                decision = plan_ship_action(
                    near_floor,
                    self.corridor,
                    self.physics,
                    ShipPlannerConfig(maximum_candidates=budget),
                )
                self.assertEqual(len(decision.candidates), budget)
                self.assertEqual(
                    {option.actions[0] for option in decision.candidates}, {False, True},
                )
                self.assertTrue(decision.hold)
                self.assertFalse(decision.all_candidates_unsafe)

    def test_non_finite_state_and_unbounded_horizon_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ShipState(0.0, math.nan, 1.0, 0.0, 20.0, 16.0, False)
        with self.assertRaises(ValueError):
            ShipPlannerConfig(segments=6)
        with self.assertRaises(ValueError):
            simulate_ship_trajectory(self.ship, self.corridor, self.physics, (True,) * 9, 1)
        with self.assertRaisesRegex(ValueError, "finite"):
            ShipPlannerConfig(switch_penalty=math.nan)
        with self.assertRaisesRegex(ValueError, "finite"):
            ShipPlannerConfig(hysteresis_margin=math.inf)
        with self.assertRaisesRegex(ValueError, "integer"):
            ShipPlannerConfig(segments=True)
        with self.assertRaisesRegex(ValueError, "ship state"):
            plan_ship_action("not-a-ship", self.corridor)  # type: ignore[arg-type]

    def test_seeded_corridor_matrix_stays_bounded_and_finite(self) -> None:
        import random

        randomizer = random.Random(20260920)
        for _ in range(200):
            floor = 0.0
            ceiling = randomizer.uniform(70.0, 260.0)
            ship = ShipState(
                0.0,
                randomizer.uniform(4.0, ceiling - 18.0),
                randomizer.uniform(80.0, 300.0),
                randomizer.uniform(-220.0, 220.0),
                20.0,
                16.0,
                randomizer.choice((False, True)),
                randomizer.uniform(0.2, 1.0),
            )
            geometry = LocalGeometry(
                floors=(FloorSegment(-100.0, 1_000.0, floor),),
                solids=(SolidRect(AABB(-100.0, ceiling, 1_000.0, 12.0), "ceiling"),),
                uncertainty=randomizer.uniform(0.0, 1.0),
                death_y=-50.0,
            )
            decision = plan_ship_action(ship, geometry)
            self.assertIn(decision.hold, (False, True))
            self.assertLessEqual(len(decision.candidates), 8)
            self.assertTrue(math.isfinite(decision.selected_score))
            self.assertTrue(math.isfinite(decision.confidence))

    def test_response_delay_matrix_matches_piecewise_ballistics(self) -> None:
        state = replace(self.ship, y=240.0)
        held_accel = self.physics.held_acceleration
        release_accel = self.physics.released_acceleration
        observation_time = 0.25
        for delay_ms in (0, 35, 50, 100, 150, 200):
            with self.subTest(delay_ms=delay_ms):
                delay = delay_ms / 1000
                parameters = replace(self.physics, response_latency_seconds=delay)
                flight = simulate_ship_trajectory(state, LocalGeometry(), parameters, (True,), 15)
                during_release = release_accel * delay
                after_edge = observation_time - delay
                expected_vy = during_release + held_accel * after_edge
                expected_y = (
                    state.y + 0.5 * release_accel * delay**2
                    + during_release * after_edge + 0.5 * held_accel * after_edge**2
                )
                self.assertAlmostEqual(flight.samples[-1].vy, expected_vy, places=8)
                self.assertAlmostEqual(flight.samples[-1].y, expected_y, places=8)

    def test_short_pulse_keeps_both_delayed_edges_through_replan(self) -> None:
        delay = 0.05
        dt = self.physics.time_step
        parameters = replace(self.physics, response_latency_seconds=delay)
        state = replace(self.ship, y=240.0)
        phase = ShipInputState(False, False)
        phase = phase.advance(True, delay, dt)
        self.assertEqual(phase.pending, (ShipInputEdge(delay - dt, True),))
        phase = phase.advance(False, delay, dt)
        self.assertEqual(len(phase.pending), 2)
        self.assertFalse(phase.effective_held)
        original = simulate_ship_trajectory(
            state, LocalGeometry(), parameters, (True, False), 1, tail_steps=6,
        )
        replanned = simulate_ship_trajectory(
            original.samples[2], LocalGeometry(), parameters, (False,), 6, input_state=phase,
        )
        self.assertEqual(
            [sample.held for sample in original.samples[2:]],
            [sample.held for sample in replanned.samples],
        )
        self.assertTrue(original.samples[3].held)
        self.assertFalse(original.samples[4].held)
        for baseline, recovered in zip(original.samples[2:], replanned.samples, strict=True):
            self.assertAlmostEqual(baseline.y, recovered.y, places=8)
            self.assertAlmostEqual(baseline.vy, recovered.vy, places=8)

    def test_capture_age_shifts_only_future_commands(self) -> None:
        parameters = replace(self.physics, response_latency_seconds=0.05, time_step=0.01)
        controls = ShipInputState(False, True, (ShipInputEdge(0.02, True),))
        decision = plan_ship_action(
            self.ship, self.corridor, parameters,
            ShipPlannerConfig(segments=1, segment_steps=2),
            input_state=controls, command_start_seconds=0.03,
        )
        release = next(candidate for candidate in decision.candidates if not candidate.actions[0])
        self.assertEqual(decision.horizon_steps, 10)
        self.assertEqual(
            [sample.held for sample in release.trajectory.samples],
            [False] * 2 + [True] * 6 + [False] * 3,
        )
        self.assertAlmostEqual(release.trajectory.samples[-1].vy, 20.8, places=8)

    def test_delayed_planner_adds_bounded_tail_and_reports_exact_choice(self) -> None:
        parameters = replace(self.physics, response_latency_seconds=0.2)
        decision = plan_ship_action(self.ship, self.corridor, parameters)
        self.assertEqual(decision.horizon_steps, 24)
        selected = decision.selected_candidate
        self.assertIs(selected.actions[0], decision.hold)
        self.assertEqual(selected.score, decision.selected_score)
        self.assertEqual(len(selected.trajectory.samples), decision.horizon_steps + 1)
        hold = next(candidate for candidate in decision.candidates if all(candidate.actions))
        release = next(candidate for candidate in decision.candidates if not any(candidate.actions))
        self.assertGreater(hold.trajectory.samples[-1].y, release.trajectory.samples[-1].y)

    def test_sweep_finds_thin_solid_and_triangle_before_step_endpoint(self) -> None:
        state = ShipState(0.0, 80.0, 12_000.0, 0.0, 24.0, 24.0, False)
        thin = SolidRect(AABB(28.0, 60.0, 0.05, 40.0), "thin")
        world = LocalGeometry(solids=(thin,))
        result = simulate_ship_trajectory(state, world, self.physics, (False,), 1)
        self.assertEqual(result.collision_kind, "solid")
        self.assertEqual(result.collision_obstacle_id, "thin")
        assert result.collision_time_seconds is not None
        self.assertAlmostEqual(result.collision_time_seconds, 4.0 / state.vx, places=8)
        self.assertAlmostEqual(result.samples[-1].x, 4.0, places=8)

        spike = Spike(42.0, 76.0, 1.0, 18.0, "thin-spike")
        result = simulate_ship_trajectory(
            state, LocalGeometry(spikes=(spike,)), self.physics, (False,), 1,
        )
        self.assertEqual(result.collision_kind, "spike")
        self.assertEqual(result.collision_obstacle_id, "thin-spike")
        assert result.collision_time_seconds is not None
        self.assertLess(result.collision_time_seconds, self.physics.time_step)

    def test_initial_intersection_and_apex_between_samples_are_detected(self) -> None:
        solid = SolidRect(AABB(0.0, 0.0, 2.0, 2.0), "overlap")
        initial = ShipState(1.0, 1.0, 0.0, 0.0, 2.0, 2.0, False)
        overlapping = simulate_ship_trajectory(
            initial, LocalGeometry(solids=(solid,)), self.physics, (True,), 1,
        )
        self.assertEqual(overlapping.collision_time_seconds, 0.0)
        self.assertEqual(overlapping.samples, (initial,))

        overhead = SolidRect(AABB(-1.0, 22.05, 3.0, 1.0), "apex")
        initial = ShipState(0.0, 20.0, 0.0, 11.0, 2.0, 2.0, False)
        forecast = simulate_ship_trajectory(
            initial, LocalGeometry(solids=(overhead,)),
            replace(self.physics, time_step=0.05), (False,), 1,
        )
        self.assertEqual(forecast.collision_obstacle_id, "apex")
        expected = (11.0 - math.sqrt(11.0**2 - 2.0 * 620.0 * 0.05)) / 620.0
        assert forecast.collision_time_seconds is not None
        self.assertAlmostEqual(forecast.collision_time_seconds, expected)

    def test_clearance_reserve_cannot_be_overridden_by_hysteresis(self) -> None:
        state = ShipState(0.0, 17.0, 180.0, 0.0, 24.0, 24.0, False)
        ceiling = SolidRect(AABB(-200.0, 75.0, 400.0, 10.0), "ceiling")
        world = replace(self.corridor, solids=(ceiling,))
        planner = ShipPlannerConfig(maximum_candidates=2, hysteresis_margin=100.0)
        baseline = plan_ship_action(state, world, self.physics, planner)
        uncertain = plan_ship_action(state, replace(world, uncertainty=1.0), self.physics, planner)
        self.assertFalse(baseline.hold)
        self.assertTrue(uncertain.hold)
        self.assertFalse(uncertain.all_candidates_unsafe)
        self.assertEqual(uncertain.clearance_reserve, 6.0)
        self.assertGreaterEqual(
            uncertain.selected_candidate.trajectory.minimum_clearance, uncertain.clearance_reserve,
        )

    def test_capped_candidates_cover_sustained_and_early_and_late_switches(self) -> None:
        decision = plan_ship_action(
            self.ship, self.corridor, self.physics,
            ShipPlannerConfig(segments=5, maximum_candidates=6),
        )
        schedules = {candidate.actions for candidate in decision.candidates}
        kept_release = {
            (False,) * 5, (False, True, True, True, True), (False, False, False, False, True),
        }
        self.assertEqual(schedules, kept_release | {
            tuple(not held for held in schedule) for schedule in kept_release
        })

    def test_analytical_sweep_catches_recorded_vertical_shift_entry(self) -> None:
        state = ShipState(
            140.4290275, 36.17191066666665, 164.029009, -23.125902, 24.0, 24.0, False,
        )
        block = SolidRect(AABB(195.173603, 0.0, 107.0, 45.258388), "raised-floor")
        trajectory = simulate_ship_trajectory(
            state, LocalGeometry(solids=(block,)), self.physics, (True,), 12,
        )
        self.assertEqual(trajectory.collision_obstacle_id, "raised-floor")
        assert trajectory.collision_time_seconds is not None
        self.assertAlmostEqual(trajectory.collision_time_seconds, 0.18743376971813666)
        self.assertAlmostEqual(trajectory.samples[-1].y, 45.18727452836001)


if __name__ == "__main__":
    unittest.main()
