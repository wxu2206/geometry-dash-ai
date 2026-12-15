"""Paired parameter evaluation with a sealed final holdout comparison."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from geometry_dash_ai.evaluation.campaign import CampaignRequest, case_sequence, evaluate_cases
from geometry_dash_ai.evaluation.runner import EvaluationConfig, EvaluationMode, Rollout
from geometry_dash_ai.evaluation.scenarios import EvaluationScenario, ScenarioSplit

MAX_TUNING_CASES_PER_SPLIT = 30
CaseKey = tuple[str, EvaluationMode]


@dataclass(frozen=True, slots=True)
class _Outcome:
    solved: bool
    collision: bool
    false_safe: int
    false_unsafe: int = 0


@dataclass(slots=True)
class _Trial:
    policy: EvaluationConfig
    outcomes: dict[CaseKey, _Outcome]
    report: dict[str, object]

    @property
    def rank(self) -> tuple[int, int, int, int]:
        return (
            sum(value.false_safe for value in self.outcomes.values()),
            sum(value.collision for value in self.outcomes.values()),
            -sum(value.solved for value in self.outcomes.values()),
            sum(value.false_unsafe for value in self.outcomes.values()),
        )

    def summary(self) -> dict[str, object]:
        false_safe, collisions, negative_solved, false_unsafe = self.rank
        return {
            "configuration": self.policy.record(),
            "outcomes": len(self.outcomes),
            "solved": -negative_solved,
            "collisions": collisions,
            "false_safe": false_safe,
            "false_unsafe": false_unsafe,
            "scenario_digest": self.report["scenario_digest"],
            "gameplay_digest": self.report["gameplay_digest"],
            "timing": self.report["timing"],
        }


def parameter_grid(mode: EvaluationMode) -> tuple[EvaluationConfig, ...]:
    base = EvaluationConfig()
    cube = base.cube
    ship = base.ship
    vision = base.app.vision
    variants = [
        base,
        replace(base, name="cube-timing-dense", cube=replace(cube, delay_increment_frames=1)),
        replace(
            base, name="cube-jump-window-short", cube=replace(cube, maximum_jump_delay_frames=16),
        ),
        replace(base, name="cube-clearance-weight", cube=replace(cube, clearance_weight=4)),
        replace(base, name="ship-horizon-long", ship=replace(ship, segment_steps=6)),
        replace(base, name="ship-switch-penalty", ship=replace(ship, switch_penalty=18)),
    ]
    if mode is not EvaluationMode.ORACLE:
        variants.extend(
            replace(base, name=name, app=replace(base.app, vision=setting))
            for name, setting in (
                ("player-color-tight", replace(vision, color_tolerance=60)),
                ("geometry-area-small", replace(vision, geometry_min_area_px=12)),
                ("tracker-missing-short", replace(vision, tracker_max_missing_seconds=0.25)),
                ("mode-history-short", replace(vision, mode_history_frames=3)),
            )
        )
    return tuple(variants)


def _trial(
    cases: Sequence[EvaluationScenario], mode: EvaluationMode, policy: EvaluationConfig,
) -> _Trial:
    outcomes: dict[CaseKey, _Outcome] = {}

    def collect(scenario: EvaluationScenario, path: EvaluationMode, result: Rollout) -> None:
        outcomes[scenario.case_id, path] = _Outcome(
            result.solved, result.status.value == "dead", result.false_safe,
            sum(mode.counts["false_unsafe"] for mode in result.modes.values()),
        )

    report = evaluate_cases(cases, mode, policy, maximum_failures=0, observer=collect)
    return _Trial(policy, outcomes, report)


def _safety_regression(baseline: _Trial, candidate: _Trial) -> bool:
    if baseline.outcomes.keys() != candidate.outcomes.keys():
        raise ValueError("tuning trials must use identical case identifiers")
    return any(
        newer.false_safe > old.false_safe
        or newer.false_unsafe > old.false_unsafe
        or (newer.collision and not old.collision)
        or (old.solved and not newer.solved)
        for key, old in baseline.outcomes.items()
        for newer in (candidate.outcomes[key],)
    )


def run_tuning(request: CampaignRequest, mode: EvaluationMode) -> dict[str, object]:
    if request.count > MAX_TUNING_CASES_PER_SPLIT:
        raise ValueError(f"tuning is limited to {MAX_TUNING_CASES_PER_SPLIT} cases per split")
    development = case_sequence(replace(request, split=ScenarioSplit.DEVELOPMENT))
    validation = case_sequence(replace(request, split=ScenarioSplit.VALIDATION))
    output: dict[str, object] = {
        "schema_version": 1,
        "recommendation": None,
        "request": {
            "count_per_split": request.count,
            "seed": request.seed,
            "categories": [category.value for category in request.categories],
            "minimum_difficulty": request.minimum_difficulty.value,
            "maximum_difficulty": request.maximum_difficulty.value,
            "mode": mode.value,
        },
    }
    if not development or not validation:
        output["reason"] = "empty development or validation split"
        return output
    if {case.level for case in development} & {case.level for case in validation}:
        raise ValueError("development and validation contain duplicate geometry")

    grid = parameter_grid(mode)
    dev_base = _trial(development, mode, grid[0])
    trials = [_trial(development, mode, policy) for policy in grid[1:]]
    ranked = sorted(trials, key=lambda entry: (entry.rank, entry.policy.name))
    output["development"] = [dev_base.summary(), *(entry.summary() for entry in ranked)]
    best = next(
        (trial for trial in ranked
         if trial.rank < dev_base.rank and not _safety_regression(dev_base, trial)),
        None,
    )
    if best is None:
        output["reason"] = "no variant improved development without a paired regression"
        return output

    valid_base = _trial(validation, mode, grid[0])
    valid_candidate = _trial(validation, mode, best.policy)
    output["validation"] = [valid_base.summary(), valid_candidate.summary()]
    if valid_candidate.rank >= valid_base.rank or _safety_regression(valid_base, valid_candidate):
        output["reason"] = "candidate failed validation improvement or paired safety"
        return output

    # Generate and score the holdout only after the candidate has been fixed.
    holdout = case_sequence(replace(request, split=ScenarioSplit.HOLDOUT))
    if not holdout:
        output["reason"] = "empty holdout split"
        return output
    if {case.level for case in holdout} & {case.level for case in (*development, *validation)}:
        raise ValueError("holdout contains duplicate geometry")
    holdout_base = _trial(holdout, mode, grid[0])
    holdout_candidate = _trial(holdout, mode, best.policy)
    output["holdout"] = [holdout_base.summary(), holdout_candidate.summary()]
    if _safety_regression(holdout_base, holdout_candidate):
        output["reason"] = "candidate failed holdout safety or completion"
        return output
    output["recommendation"] = best.policy.record()
    output["reason"] = "candidate improved validation and met the holdout gates"
    return output
