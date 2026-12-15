from __future__ import annotations

from dataclasses import replace
from math import sqrt
from random import Random

import pytest

from geometry_dash_ai.evaluation.reference import ReferenceSimulator, has_surviving_route
from geometry_dash_ai.evaluation.runner import EvaluationMode, evaluate_scenario
from geometry_dash_ai.evaluation.scenarios import replay_scenario
from geometry_dash_ai.evaluation.tuning import parameter_grid
from geometry_dash_ai.physics import (
    CubePhysicsParameters,
    CubeState,
    LocalGeometry,
    ShipState,
    SolidRect,
    simulate_cube_trajectory,
)
from geometry_dash_ai.physics import FloorSegment as PhysicsFloor
from geometry_dash_ai.physics import Spike as PhysicsSpike
from geometry_dash_ai.physics.geometry import AABB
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
def test_ship_reference_velocity_saturation_is_independent_of_timestep(held: bool) -> None:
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
    current_ship = ShipState(initial.x, initial.y, 180.0, 0.0, 24.0, 24.0, held)
    for hz in (30, 60, 120):
        physics = ShipPhysicsParameters(time_step=1.0 / hz)
        estimate = simulate_ship_trajectory(
            current_ship, LocalGeometry(), physics, (held,) * 3, hz // 6,
        )
        assert estimate.samples[-1].vy == pytest.approx(limit)
        assert estimate.samples[-1].y == pytest.approx(expected, abs=1e-8, rel=0.0)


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


def test_ship_forecasts_match_reference_with_thin_geometry_and_delayed_switches() -> None:
    random = Random(82073)
    timing = SimulationConfig()
    for index in range(75):
        lag_ticks = (index % 5) * 3
        delay = lag_ticks * timing.step_seconds
        parameters = ShipPhysicsParameters(response_latency_seconds=delay)
        speed = random.uniform(120.0, 650.0)
        y = random.uniform(8.0, 93.0)
        vy = random.uniform(-150.0, 150.0)
        held = random.choice((False, True))
        actions = tuple(random.choice((False, True)) for _ in range(4))
        actor = PlayerState(y=y, vy=vy, mode=GameMode.SHIP, grounded=False, input_held=held)
        config = replace(timing, horizontal_speed=speed)
        obstacle_x = random.uniform(28.0, 130.0)
        obstacle_y = random.uniform(0.0, 105.0)
        width, height = random.uniform(0.25, 10.0), random.uniform(5.0, 30.0)
        block = Block(Rect(obstacle_x, obstacle_y, width, height))
        spike = Spike(obstacle_x + 12.0, 0.0, width + 5.0, height)
        level = Level(900.0, (FloorSegment(-100.0, 900.0),), 130.0, (block,), (spike,))
        geometry = LocalGeometry(
            floors=(PhysicsFloor(-100.0, 900.0),),
            solids=(
                SolidRect(AABB(-100.0, 130.0, 1000.0, 10.0), "ceiling"),
                SolidRect(AABB(obstacle_x, obstacle_y, width, height), "block"),
            ),
            spikes=(PhysicsSpike(spike.x, spike.base_y, spike.width, spike.height),),
        )
        simulator = ReferenceSimulator(
            level, config, actor, substeps=16, ship_response_ticks=lag_ticks,
        )
        initial = ShipState(0.0, y, speed, vy, config.player_width, config.player_height, held)
        forecast = simulate_ship_trajectory(initial, geometry, parameters, actions, 5)
        actual = simulator.reset()
        for command in actions:
            for _ in range(5):
                actual = simulator.step(Action.HOLD if command else Action.RELEASE)
                if actual.status is SimulationStatus.DEAD:
                    break
            if actual.status is SimulationStatus.DEAD:
                break

        assert forecast.survived == (actual.status is SimulationStatus.RUNNING), index
        if actual.collision:
            assert forecast.collision_time_seconds == pytest.approx(
                actual.elapsed_seconds, abs=1e-6,
            )
        assert forecast.samples[-1].x == pytest.approx(actual.state.x, abs=0.001)
        assert forecast.samples[-1].y == pytest.approx(actual.state.y, abs=0.001)


def test_long_ship_horizon_clears_raised_floor_with_safe_oracle_forecasts() -> None:
    scenario = replay_scenario("v1.development.00000047.vertical-shift.00000.0.9b6bb3da0852")
    policy = next(
        option for option in parameter_grid(EvaluationMode.ORACLE)
        if option.name == "ship-horizon-long"
    )
    result = evaluate_scenario(scenario, EvaluationMode.ORACLE, policy)

    assert result.status is SimulationStatus.COMPLETE
    assert result.false_safe == 0
    assert result.modes[GameMode.SHIP].counts["false_unsafe"] == 0


def test_route_search_finds_jump_but_rejects_a_closed_corridor() -> None:
    level = Level(300.0, (FloorSegment(0.0, 300.0),), 130.0, spikes=(Spike(145.0, 0.0),))
    config = SimulationConfig()
    assert has_surviving_route(level, config, PlayerState(x=40.0))
    wall = Block(Rect(190.0, 0.0, 25.0, level.ceiling_y))
    assert not has_surviving_route(replace(level, blocks=(wall,)), config, PlayerState(x=40.0))
