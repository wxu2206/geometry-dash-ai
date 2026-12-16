"""Read-only adapter that visualizes a Phase 2 cube recommendation from perception."""

from __future__ import annotations

from dataclasses import replace

from geometry_dash_ai.physics.cube import CubePhysicsParameters, CubeState
from geometry_dash_ai.planning.cube import CubePlannerConfig, PlanDecision, plan_cube_action
from geometry_dash_ai.vision.coordinates import nearby_cube_support
from geometry_dash_ai.vision.models import PlayerMode
from geometry_dash_ai.vision.pipeline import PerceptionSnapshot


def preview_cube_plan(
    snapshot: PerceptionSnapshot,
    physics_parameters: CubePhysicsParameters | None = None,
    planner_config: CubePlannerConfig | None = None,
) -> PlanDecision | None:
    """Return what the planner would recommend; this function cannot execute it."""
    player = snapshot.tracked_player
    if (
        snapshot.perception_unreliable
        or snapshot.local_geometry is None
        or player.bounds is None
        or player.mode is not PlayerMode.CUBE
    ):
        return None
    support = nearby_cube_support(snapshot.local_geometry, player.bounds.width, -player.vy)
    physics = replace(
        physics_parameters or CubePhysicsParameters(),
        collision_width=player.bounds.width,
        collision_height=player.bounds.height,
    )
    state = CubeState(
        0.0,
        0.0 if support is None else support,
        player.vx,
        -player.vy if support is None else 0.0,
        player.bounds.width,
        player.bounds.height,
        support is not None,
    )
    return plan_cube_action(
        state,
        snapshot.local_geometry,
        physics,
        planner_config or CubePlannerConfig(),
    )
