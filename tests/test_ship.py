from __future__ import annotations

import math
import unittest

from geometry_dash_ai.physics import (
    AABB,
    FloorSegment,
    LocalGeometry,
    ShipPhysicsParameters,
    ShipState,
    SolidRect,
)
from geometry_dash_ai.physics.ship import simulate_ship_trajectory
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


if __name__ == "__main__":
    unittest.main()
