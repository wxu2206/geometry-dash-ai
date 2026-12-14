from __future__ import annotations

from dataclasses import replace
from math import sqrt

import pytest

from geometry_dash_ai.evaluation.reference import ReferenceSimulator, has_surviving_route
from geometry_dash_ai.physics import (
    CubePhysicsParameters,
    CubeState,
    LocalGeometry,
    ShipState,
    simulate_cube_trajectory,
)
from geometry_dash_ai.physics import FloorSegment as PhysicsFloor
from geometry_dash_ai.physics.ship import ShipPhysicsParameters, simulate_ship_trajectory
from geometry_dash_ai.simulation.models import (
    Action,
    Block,
    FloorSegment,
    GameMode,
    Level,
    ModePortal,
    PlayerState,
    Rect,
    SimulationConfig,
    SimulationStatus,
    Spike,
)


@pytest.mark.parametrize("starting_y,starting_vy,jump", [(0.0, 0.0, True), (52.0, -68.0, False)])
def test_reference_landing_matches_ballistic_root(
    starting_y: float, starting_vy: float, jump: bool,
) -> None:
    level = Level(500.0, (FloorSegment(0.0, 500.0),))
    config = SimulationConfig()
    initial = PlayerState(x=10.0, y=starting_y, vy=starting_vy, grounded=jump)
    launch_velocity = config.cube_jump_velocity if jump else starting_vy
    gravity = -config.cube_gravity
    expected = (launch_velocity + sqrt(launch_velocity**2 + 2 * gravity * starting_y)) / gravity
    for resolution in (1, 8, 16):
        simulator = ReferenceSimulator(level, config, initial, substeps=resolution)
        simulator.step(Action.PRESS if jump else Action.RELEASE)
        for _ in range(60):
            if simulator.landing is not None:
                break
            simulator.step()
        landing = simulator.landing
        assert landing is not None
        assert landing.time_seconds == pytest.approx(expected, abs=1e-8)
        assert landing.x == pytest.approx(initial.x + config.horizontal_speed * expected + 12)
        assert landing.y == 0.0


def test_production_cube_integration_converges_on_independent_reference() -> None:
    physics = CubePhysicsParameters()
    state = CubeState(0.0, 0.0, 180.0, 0.0, 24.0, 24.0, True)
    geometry = LocalGeometry(floors=(PhysicsFloor(-5.0, 600.0),))
    exact_apex = physics.jump_velocity**2 / (-2.0 * physics.gravity)
    exact_apex_time = -physics.jump_velocity / physics.gravity
    exact_landing = -2.0 * physics.jump_velocity / physics.gravity
    apex_errors, time_errors, position_errors = [], [], []
    for hz in (30, 60, 120, 240):
        model = replace(physics, time_step=1.0 / hz)
        trajectory = simulate_cube_trajectory(state, geometry, model, 1.0, 0)
        apex = max(trajectory.samples, key=lambda sample: sample.y)
        apex_errors.append(exact_apex - apex.y)
        time_errors.append(exact_landing - trajectory.landings[0].time)
        expected_center = exact_landing * physics.horizontal_speed + state.width / 2.0
        position_errors.append(expected_center - trajectory.landings[0].x)
        assert 0 < apex_errors[-1] < physics.jump_velocity / hz
        assert abs(exact_apex_time - apex.simulation_time) < 1.0 / hz
        assert 0 < time_errors[-1] < 1.1 / hz
        assert 0 < position_errors[-1] < 1.1 * physics.horizontal_speed / hz
    for errors in (apex_errors, time_errors, position_errors):
        assert errors == sorted(errors, reverse=True)


@pytest.mark.parametrize("held", [False, True])
def test_ship_reference_velocity_saturation_and_model_discretization(held: bool) -> None:
    config = SimulationConfig()
    initial = PlayerState(x=30.0, y=250.0, mode=GameMode.SHIP, grounded=False, input_held=held)
    level = Level(600.0, (FloorSegment(0.0, 600.0),), ceiling_y=550.0)
    coast = Action.HOLD if held else Action.RELEASE
    acceleration = config.ship_up_acceleration if held else config.ship_down_acceleration
    limit = config.ship_max_up_velocity if held else config.ship_max_down_velocity
    saturation = limit / acceleration
    elapsed = 0.5
    expected = initial.y + 0.5 * acceleration * saturation**2 + limit * (elapsed - saturation)
    simulator = ReferenceSimulator(level, config, initial)
    for _ in range(30):
        simulator.step(coast)
    assert simulator.state.y == pytest.approx(expected)
    assert simulator.state.vy == pytest.approx(limit)
    production_errors = []
    current_ship = ShipState(initial.x, initial.y, 180.0, 0.0, 24.0, 24.0, held)
    for hz in (30, 60, 120):
        physics = ShipPhysicsParameters(time_step=1.0 / hz)
        estimate = simulate_ship_trajectory(
            current_ship, LocalGeometry(), physics, (held,) * 3, hz // 6,
        )
        assert estimate.samples[-1].vy == pytest.approx(limit)
        production_errors.append(abs(estimate.samples[-1].y - expected))
        assert production_errors[-1] <= abs(limit) / hz
    assert production_errors == sorted(production_errors, reverse=True)


def test_thin_obstacle_detected_between_reference_ticks_at_both_resolutions() -> None:
    config = SimulationConfig(horizontal_speed=12_000.0)
    level = Level(500.0, (), blocks=(Block(Rect(28.0, 45.0, 0.05, 36.0)),))
    initial = PlayerState(y=50.0, mode=GameMode.SHIP, grounded=False)
    reference = ReferenceSimulator(level, config, initial)
    branch = reference.fork(substeps=16, measure_clearance=False)
    result = reference.step()
    assert result == branch.step()
    assert result.status is SimulationStatus.DEAD
    assert result.collision is not None and result.collision.kind == "block"
    assert result.elapsed_seconds == pytest.approx(4.0 / config.horizontal_speed)
    assert reference.clearance == 0.0


def test_triangle_sweep_distinguishes_empty_corner_from_contact() -> None:
    level = Level(500.0, (), ceiling_y=140.0, spikes=(Spike(20.0, 0.0),))
    config = SimulationConfig(horizontal_speed=10.0)
    ship = PlayerState(y=19.0, mode=GameMode.SHIP, grounded=False)
    safe = ReferenceSimulator(level, config, ship)
    assert safe.step().status is SimulationStatus.RUNNING
    assert safe.clearance is not None and safe.clearance > 0.0
    fatal = ReferenceSimulator(level, config, replace(ship, y=4.0))
    result = fatal.step()
    assert result.collision is not None and result.collision.kind == "spike"


def test_walking_off_a_supported_block_clears_grounded_and_accelerates() -> None:
    level = Level(
        500.0, (FloorSegment(0.0, 500.0),), blocks=(Block(Rect(0.0, 0.0, 35.0, 25.0)),),
    )
    simulator = ReferenceSimulator(level, initial_state=PlayerState(x=34.0, y=25.0))
    state = simulator.step().state
    assert not state.grounded
    assert 0.0 < state.y < 25.0
    assert state.vy < 0.0


def test_portal_resets_controls_and_reports_collision_in_same_tick() -> None:
    level = Level(500.0, (FloorSegment(0.0, 500.0),), 95.0, portals=(
        ModePortal(2.0, GameMode.SHIP),
    ))
    simulator = ReferenceSimulator(level)
    result = simulator.step(Action.PRESS)
    assert result.transitions == (GameMode.SHIP,)
    assert result.collision is not None and result.collision.kind == "ceiling"
    assert not result.state.input_held
    assert result.elapsed_seconds == pytest.approx(2.0 / 180.0)


def test_reference_shows_explicit_response_delay_and_fork_isolation() -> None:
    level = Level(500.0, (), ceiling_y=260.0)
    ship = PlayerState(y=100.0, mode=GameMode.SHIP, grounded=False)
    reference = ReferenceSimulator(level, initial_state=ship, ship_response_ticks=2)
    branch = reference.fork()
    assert reference.step(Action.HOLD).state.vy < 0.0
    assert reference.step(Action.NONE).state.vy < 0.0
    third = reference.step(Action.NONE).state
    assert third.input_held
    assert third.vy > -2.0 * 620.0 / 60.0
    untouched = branch.step(Action.RELEASE).state
    assert not untouched.input_held
    assert untouched.x < third.x
    assert reference.reset().state == branch.reset().state


def test_route_search_finds_jump_but_rejects_a_closed_corridor() -> None:
    level = Level(300.0, (FloorSegment(0.0, 300.0),), 130.0, spikes=(Spike(145.0, 0.0),))
    config = SimulationConfig()
    assert has_surviving_route(level, config, PlayerState(x=40.0))
    wall = Block(Rect(190.0, 0.0, 25.0, level.ceiling_y))
    assert not has_surviving_route(replace(level, blocks=(wall,)), config, PlayerState(x=40.0))
