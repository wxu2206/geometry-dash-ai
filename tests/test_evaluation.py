from __future__ import annotations

import builtins
import json
from dataclasses import replace
from unittest.mock import patch

import pytest

from geometry_dash_ai.app.cli import main
from geometry_dash_ai.evaluation.calibration import verify_calibration
from geometry_dash_ai.evaluation.campaign import CampaignRequest, evaluate_cases
from geometry_dash_ai.evaluation.cli import MAX_OUTPUT_BYTES, bounded_json
from geometry_dash_ai.evaluation.compare import compare_reports
from geometry_dash_ai.evaluation.reference import ReferenceSimulator
from geometry_dash_ai.evaluation.runner import (
    EvaluationConfig,
    EvaluationMode,
    FailureCategory,
    ModeMetrics,
    _assess_forecast,
    _Candidate,
    _Decision,
    evaluate_scenario,
)
from geometry_dash_ai.evaluation.scenarios import (
    ScenarioCategory,
    ScenarioSplit,
    generate_scenario,
    replay_scenario,
)
from geometry_dash_ai.evaluation.tuning import (
    _Outcome,
    _safety_regression,
    _Trial,
    parameter_grid,
    run_tuning,
)
from geometry_dash_ai.physics.ship import ShipInputState
from geometry_dash_ai.planning.cube import CubePlannerConfig
from geometry_dash_ai.simulation.models import (
    Block,
    FloorSegment,
    GameMode,
    Level,
    PlayerState,
    Rect,
    SimulationStatus,
)


def test_matched_replay_counts_false_safe_and_false_unsafe_separately() -> None:
    blocked = ReferenceSimulator(
        Level(500, (FloorSegment(0, 500),), blocks=(Block(Rect(30, 0, 36, 100)),)),
    )
    clear = ReferenceSimulator(Level(500, (FloorSegment(0, 500),)))
    stats = ModeMetrics()
    no_collision = _Candidate(None, (), None)
    predicts_collision = _Candidate(None, (), 2)
    assert _assess_forecast(
        blocked, _Decision(no_collision, (no_collision,), 8, 1, 1), 8, stats,
    ) == (True, False, True)
    assert _assess_forecast(
        clear, _Decision(predicts_collision, (predicts_collision,), 8, 1, 1), 8, stats,
    ) == (False, True, False)
    report = stats.report()
    assert report["false_safe_rate"] == 1
    assert report["false_unsafe_rate"] == 1
    assert report["counts"] == {
        "all_unsafe": 1, "correct_all_unsafe": 0, "false_safe": 1, "false_unsafe": 1,
        "forecast_safe": 1, "forecast_unsafe": 1, "reference_all_unsafe": 1,
    }
    assert _assess_forecast(
        blocked, _Decision(no_collision, (no_collision,), 8, 1, 1), 0, stats,
    ) == (None, None, None)


def test_extended_ship_forecast_sustains_last_command() -> None:
    from geometry_dash_ai.simulation.models import Action

    candidate = _Candidate(None, (False, True), None)
    assert candidate.action(0, 4) is Action.RELEASE
    assert candidate.action(4, 4) is Action.HOLD
    assert candidate.action(100, 4) is Action.HOLD


def test_ship_latency_is_deterministic_across_paired_reference_replays() -> None:
    scene = generate_scenario(71, ScenarioSplit.DEVELOPMENT, ScenarioCategory.TIGHT_CLEARANCE, 0)
    config = EvaluationConfig(ship_latency_ticks=3)
    first = evaluate_scenario(scene, EvaluationMode.ORACLE, config)
    second = evaluate_scenario(scene, EvaluationMode.ORACLE, config)
    assert first.status == second.status
    assert first.diagnostics == second.diagnostics
    assert first.modes[GameMode.SHIP].counts == second.modes[GameMode.SHIP].counts
    assert first.modes[GameMode.SHIP].counts["plans"] > 0
    with pytest.raises(ValueError):
        EvaluationConfig(ship_latency_ticks=13)


def test_ship_failure_preserves_onset_of_final_unsafe_candidate_streak() -> None:
    scene = generate_scenario(
        202, ScenarioSplit.DEVELOPMENT, ScenarioCategory.ALTERNATING_OBSTACLES, 0,
    )
    result = evaluate_scenario(scene, EvaluationMode.ORACLE)
    assert result.status is SimulationStatus.DEAD
    start = result.diagnostics["ship_unsafe_streak_start"]
    assert start["tick"] < result.diagnostics["tick"]
    assert start["x"] < result.diagnostics["x"]
    assert start["candidate_count"] == 8
    assert 1 <= start["predicted_collision_tick"] <= start["horizon_ticks"]
    assert result.false_safe == 0


@pytest.mark.parametrize("delay", [0, 3, 6, 9, 12])
def test_evaluation_input_history_matches_independent_reference(delay: int) -> None:
    from geometry_dash_ai.simulation.models import Action

    scene = generate_scenario(4, ScenarioSplit.DEVELOPMENT, ScenarioCategory.LONG_FLIGHT, 0)
    reference = ReferenceSimulator(
        scene.level, scene.config, scene.initial_state, ship_response_ticks=delay,
    )
    controls = ShipInputState(False, False)
    commands = (True, False, True, False, False, True) * 4
    for held in commands:
        current = controls.advance(held, delay * scene.config.step_seconds, 0.0)
        result = reference.step(Action.HOLD if held else Action.RELEASE)
        assert result.state.input_held is current.effective_held
        controls = current.advance(
            held, delay * scene.config.step_seconds, scene.config.step_seconds,
        )
        if result.status is not SimulationStatus.RUNNING:
            break


def test_cluster_replay_retains_safe_jump_with_noisy_velocity() -> None:
    scene = replay_scenario("v1.development.00000047.spike-cluster.00000.0.bc1094b1babe")
    result = evaluate_scenario(scene, EvaluationMode.END_TO_END)
    assert result.solved
    assert result.false_safe == 0


def test_paired_pipeline_uses_pixels_and_does_not_load_live_modules() -> None:
    scenario = generate_scenario(0, ScenarioSplit.DEVELOPMENT, ScenarioCategory.FLAT, 0)
    initial_import = builtins.__import__
    denied = (
        "geometry_dash_ai.control", "geometry_dash_ai.capture.portal",
        "geometry_dash_ai.capture.mss_source", "geometry_dash_ai.app.supervisor",
        "geometry_dash_ai.app.ui", "geometry_dash_ai.vision.__main__",
    )

    def isolated_import(name, *args, **kwargs):
        if name.startswith(denied):
            raise AssertionError(f"evaluation imported {name}")
        return initial_import(name, *args, **kwargs)

    with patch("builtins.__import__", isolated_import):
        rollout = evaluate_scenario(scenario, EvaluationMode.END_TO_END, maximum_ticks=8)
    assert rollout.status is SimulationStatus.RUNNING
    assert rollout.failure is FailureCategory.FRAME_BUDGET_EXHAUSTED
    assert rollout.modes[GameMode.CUBE].counts["plans"] > 0
    assert rollout.stages_ms["render"] > 0
    assert rollout.stages_ms["perception"] > 0


def test_repeat_campaign_and_replay_have_identical_gameplay() -> None:
    scene = generate_scenario(5, ScenarioSplit.VALIDATION, ScenarioCategory.FLAT, 0)
    fast = EvaluationConfig(cube=CubePlannerConfig(
        horizon_seconds=0.2, maximum_jump_delay_frames=3, robustness_window_frames=0,
    ))
    original = evaluate_cases((scene,), EvaluationMode.BOTH, fast)
    replay = evaluate_cases((replay_scenario(scene.case_id),), EvaluationMode.BOTH, fast)
    assert original["gameplay_digest"] == replay["gameplay_digest"]
    assert original["scenario_digest"] == replay["scenario_digest"]
    assert original["paired"] == {"both_solved": 1}
    assert original["failure_examples"] == []
    assert original["evaluated_cases"] == 1


def test_ship_metrics_do_not_count_cube_landings() -> None:
    scene = generate_scenario(5, ScenarioSplit.VALIDATION, ScenarioCategory.WIDE_CORRIDOR, 0)
    # Exercise initial velocity and held-state routing without running a long test.
    scene = replace(scene, start=replace(scene.start, vy=-20))
    result = evaluate_scenario(scene, EvaluationMode.ORACLE, maximum_ticks=25)
    assert result.modes[GameMode.SHIP].clearance.minimum is not None
    assert result.modes[GameMode.SHIP].counts["ticks"] == 25
    assert result.modes[GameMode.CUBE].counts["landings"] == 0
    assert scene.initial_state == PlayerState(
        x=scene.start.x, y=scene.start.y, vx=scene.start.vx, vy=-20,
        grounded=False, mode=GameMode.SHIP,
    )


@pytest.mark.parametrize("args", [
    ["--seed", "-1"], ["--seed", "9" * 80], ["--count", "0"], ["--count", "2001"],
    ["--group", "cube", "--category", "wide-corridor"], ["--replay", "../../etc/passwd"],
    ["--difficulty-min", "difficult", "--difficulty-max", "easy"], ["--max-failures", "101"],
    ["--tune", "--count", "31"], ["--tune", "--split", "holdout"],
    ["--ship-latency-ticks", "13"], ["--ship-latency-ticks", "-1"],
    ["--tune", "--ship-latency-ticks", "3"],
    ["--ship-probe"], ["--ship-probe", "--replay", "case", "--max-failures", "0"],
])
def test_cli_rejects_malformed_or_unbounded_inputs(args, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["evaluate", *args])
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_bounded_stdout_keeps_summary_and_never_serializes_non_finite() -> None:
    report = {
        "evaluated_cases": 10,
        "failure_examples": [{"example": "x" * 100_000}] * 10,
        "omitted_failure_examples": 0,
    }
    encoded = bounded_json(report)
    assert len(encoded.encode()) + 1 <= MAX_OUTPUT_BYTES
    result = json.loads(encoded)
    assert result["evaluated_cases"] == 10
    assert result["omitted_failure_examples"] == 8
    assert len(report["failure_examples"]) == 10
    with pytest.raises(ValueError):
        bounded_json({"bad": float("nan")})


def test_tuning_grid_is_bounded_and_gates_per_case_safety() -> None:
    variants = parameter_grid(EvaluationMode.BOTH)
    assert len({item.name for item in variants}) == len(variants) <= 12
    assert variants[0] == EvaluationConfig()
    mode = EvaluationMode.ORACLE
    before = _Trial(variants[0], {("a", mode): _Outcome(True, False, 0)}, {})
    unsafe = _Trial(variants[1], {("a", mode): _Outcome(True, False, 1)}, {})
    collision = _Trial(variants[1], {("a", mode): _Outcome(False, True, 0)}, {})
    false_alarm = _Trial(variants[1], {("a", mode): _Outcome(True, False, 0, 1)}, {})
    timeout = _Trial(variants[1], {("a", mode): _Outcome(False, False, 0)}, {})
    assert _safety_regression(before, unsafe)
    assert _safety_regression(before, collision)
    assert _safety_regression(before, false_alarm)
    assert _safety_regression(before, timeout)
    assert not _safety_regression(unsafe, before)
    with pytest.raises(ValueError):
        _safety_regression(before, _Trial(variants[1], {}, {}))
    with pytest.raises(ValueError):
        CampaignRequest(True, 0, ScenarioSplit.DEVELOPMENT, (ScenarioCategory.FLAT,))


@pytest.mark.parametrize("failed_split", [ScenarioSplit.VALIDATION, ScenarioSplit.HOLDOUT, None])
def test_tuning_opens_holdout_only_after_validation(failed_split) -> None:
    case_requests = []

    def cases(request):
        case_requests.append(request.split)
        return (generate_scenario(request.seed, request.split, ScenarioCategory.FLAT, 0),)

    def trial(scenarios, mode, policy):
        scene, = scenarios
        baseline = policy.name == "baseline"
        collision = baseline or scene.split is failed_split
        false_safe = int(not baseline and scene.split is failed_split)
        return _Trial(
            policy, {(scene.case_id, mode): _Outcome(not collision, collision, false_safe)},
            {"scenario_digest": "sandbox", "gameplay_digest": policy.name, "timing": {}},
        )

    request = CampaignRequest(1, 71, ScenarioSplit.DEVELOPMENT, (ScenarioCategory.FLAT,))
    with (
        patch("geometry_dash_ai.evaluation.tuning.case_sequence", side_effect=cases),
        patch("geometry_dash_ai.evaluation.tuning._trial", side_effect=trial),
    ):
        result = run_tuning(request, EvaluationMode.ORACLE)
    assert ("holdout" in result) == (failed_split is not ScenarioSplit.VALIDATION)
    assert (ScenarioSplit.HOLDOUT in case_requests) == ("holdout" in result)
    assert (result["recommendation"] is not None) == (failed_split is None)


def test_tuning_selects_next_variant_when_top_ranked_loses_a_case() -> None:
    baseline, risky, steady = (
        EvaluationConfig(name=name) for name in ("baseline", "risky", "steady")
    )
    scores = {
        baseline.name: (_Outcome(True, False, 0), _Outcome(False, True, 2)),
        risky.name: (_Outcome(False, True, 0), _Outcome(True, False, 0)),
        steady.name: (_Outcome(True, False, 0), _Outcome(True, False, 1)),
    }

    def trial(scenarios, mode, policy):
        outcomes = {
            (scene.case_id, mode): score
            for scene, score in zip(scenarios, scores[policy.name], strict=True)
        }
        return _Trial(policy, outcomes, {
            "scenario_digest": "sandbox", "gameplay_digest": policy.name, "timing": {},
        })

    request = CampaignRequest(2, 71, ScenarioSplit.DEVELOPMENT, (ScenarioCategory.FLAT,))
    with (
        patch("geometry_dash_ai.evaluation.tuning.parameter_grid", return_value=(
            baseline, risky, steady,
        )),
        patch("geometry_dash_ai.evaluation.tuning._trial", side_effect=trial),
    ):
        result = run_tuning(request, EvaluationMode.ORACLE)
    assert result["recommendation"] == steady.record()


def test_offline_calibration_reduces_reserved_arc_error_and_recovers() -> None:
    result = verify_calibration(71)
    assert result == verify_calibration(71)
    assert result["validation_mae_after"] < result["validation_mae_before"]
    assert result["outlier_restored_known_good"]


def test_revision_comparison_requires_a_matched_corpus_and_path() -> None:
    old_counts = {
        "evaluated": 3, "solved": 1, "collisions": 2, "false_safe": 2, "solvable_cases_solved": 1,
    }
    new_counts = {
        "evaluated": 3, "solved": 3, "collisions": 0, "false_safe": 0, "solvable_cases_solved": 3,
    }
    before = {
        "schema_version": 1, "scenario_digest": "a" * 64, "evaluated_cases": 3,
        "gameplay_digest": "b" * 64,
        "paths": {"oracle": {**old_counts, "categories": {"flat": old_counts}}},
    }
    after = {
        **before, "gameplay_digest": "c" * 64,
        "paths": {"oracle": {**new_counts, "categories": {"flat": new_counts}}},
    }
    comparison = compare_reports(before, after)
    assert not comparison["identical_gameplay"]
    assert comparison["paths"]["oracle"]["overall"] == {
        "solved": 2, "collisions": -2, "false_safe": -2, "solvable_cases_solved": 2,
    }
    with pytest.raises(ValueError, match="same ordered"):
        compare_reports(before, {**after, "scenario_digest": "d" * 64})
