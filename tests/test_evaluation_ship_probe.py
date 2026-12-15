from __future__ import annotations

import json

from geometry_dash_ai.app.cli import main
from geometry_dash_ai.evaluation.reference import ReferenceSimulator
from geometry_dash_ai.evaluation.runner import EvaluationMode, evaluate_scenario
from geometry_dash_ai.evaluation.scenarios import replay_scenario
from geometry_dash_ai.evaluation.ship_probe import probe_ship_failure
from geometry_dash_ai.planning.ship import ShipPlannerConfig
from geometry_dash_ai.simulation.models import (
    Action,
    Block,
    FloorSegment,
    GameMode,
    Level,
    PlayerState,
    Rect,
    SimulationStatus,
)

VERTICAL_SHIFT = "v1.development.00000141.vertical-shift.00001.0.0876fedd040f"


def test_probe_distinguishes_finer_control_from_a_coarse_candidate() -> None:
    # The opening gives a 24-unit ship one unit of vertical freedom at entry.
    level = Level(400, (FloorSegment(0, 400),), 150, (
        Block(Rect(89.5, 0, 50, 53)), Block(Rect(89.5, 78, 50, 72)),
    ))
    state = PlayerState(x=40, y=60, vy=-88, mode=GameMode.SHIP, grounded=False)
    onset = ReferenceSimulator(level, initial_state=state)
    probe = probe_ship_failure(onset, (), 12, ShipPlannerConfig(), 0)

    assert probe["classification"] == "finer_schedule"
    assert probe["exact_onset_search"] is True
    assert probe["witness_lookback_ticks"] == 0
    assert onset.state.x == 40
    commands = probe["witness_commands"]
    assert len(commands) == 12
    assert any(commands[i] != commands[i - 1] for i in range(1, 12) if i % 4)
    for held in commands:
        result = onset.step(Action.HOLD if held else Action.RELEASE)
        assert result.status is SimulationStatus.RUNNING


def test_probe_identifies_an_omitted_coarse_candidate_without_claiming_finer_timing() -> None:
    level = Level(400, (FloorSegment(0, 400, 67),), 100)
    state = PlayerState(x=40, y=72, mode=GameMode.SHIP, grounded=False)
    onset = ReferenceSimulator(level, initial_state=state)
    probe = probe_ship_failure(onset, (), 12, ShipPlannerConfig(maximum_candidates=2), 0)

    assert probe["classification"] == "additional_coarse_candidate"
    assert probe["exact_onset_search"] is False
    commands = probe["witness_commands"]
    assert all(commands[i] == commands[i - 1] for i in range(1, 12) if i % 4)
    assert len(set(commands)) == 2


def test_fine_search_preserves_commands_already_queued_at_onset() -> None:
    level = Level(400, (FloorSegment(0, 400),), 150, (
        Block(Rect(110.5, 0, 50, 62)), Block(Rect(110.5, 87, 50, 63)),
    ))
    state = PlayerState(x=40, y=60, vy=-4, mode=GameMode.SHIP, grounded=False)
    onset = ReferenceSimulator(level, initial_state=state, ship_response_ticks=3)
    for _ in range(3):
        onset.step(Action.HOLD)
    without_queue = ReferenceSimulator(level, initial_state=onset.state, ship_response_ticks=3)
    config = ShipPlannerConfig()

    queued = probe_ship_failure(onset, (), 15, config, 3)
    missing = probe_ship_failure(without_queue, (), 15, config, 3)
    assert queued["classification"] == "finer_schedule"
    assert missing["classification"] == "no_witness_within_bounds"
    assert queued["exact_onset_search"] is missing["exact_onset_search"] is True


def test_probe_replays_earlier_steering_without_changing_baseline_gameplay(capsys) -> None:
    scenario = replay_scenario(VERTICAL_SHIFT)
    baseline = evaluate_scenario(scenario, EvaluationMode.ORACLE)
    probed = evaluate_scenario(scenario, EvaluationMode.ORACLE, ship_probe=True)
    assert probed.status is baseline.status is SimulationStatus.DEAD
    assert probed.ticks == baseline.ticks
    assert probed.modes[GameMode.SHIP].counts == baseline.modes[GameMode.SHIP].counts
    assert "ship_failure_probe" not in baseline.diagnostics
    probe = probed.diagnostics["ship_failure_probe"]
    assert probe["classification"] == "earlier_steering"
    assert probe["exact_onset_search"] is True
    assert probe["witness_lookback_ticks"] == 6
    assert len(probe["witness_commands"]) == 6 + probe["horizon_ticks"]

    assert main([
        "evaluate", "--replay", VERTICAL_SHIFT, "--mode", "oracle",
        "--ship-probe", "--format", "json",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    serialized = report["failure_examples"][0]["diagnostics"]["ship_failure_probe"]
    assert serialized == {**probe, "witness_commands": list(probe["witness_commands"])}
