"""Receding-horizon rollouts and matched reference replays."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from math import ceil, floor
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING

from geometry_dash_ai.config.settings import AppConfig
from geometry_dash_ai.evaluation.reference import ReferenceSimulator
from geometry_dash_ai.evaluation.scenarios import EvaluationScenario
from geometry_dash_ai.evaluation.ship_probe import LOOKBACK_TICKS, probe_ship_failure
from geometry_dash_ai.physics import (
    AABB,
    CubePhysicsParameters,
    CubeState,
    FloorSegment,
    LocalGeometry,
    ShipState,
    SolidRect,
    Spike,
)
from geometry_dash_ai.physics.ship import ShipInputState, ShipPhysicsParameters
from geometry_dash_ai.planning.cube import CubePlannerConfig, plan_cube_action
from geometry_dash_ai.planning.ship import ShipPlannerConfig, plan_ship_action
from geometry_dash_ai.simulation.models import Action, GameMode, SimulationStatus, StepResult
from geometry_dash_ai.simulation.projection import VIEWPORT_WORLD_WIDTH

if TYPE_CHECKING:
    from geometry_dash_ai.evaluation.perception import FrameAssessment, PerceptionEvaluator

MAX_TICKS = 600


class EvaluationMode(StrEnum):
    ORACLE = "oracle"
    END_TO_END = "end-to-end"
    BOTH = "both"

    @property
    def paths(self) -> tuple[EvaluationMode, ...]:
        return (self.ORACLE, self.END_TO_END) if self is self.BOTH else (self,)


class FailureCategory(StrEnum):
    PLAYER_NOT_DETECTED = "PLAYER_NOT_DETECTED"
    PLAYER_TRACKING_LOST = "PLAYER_TRACKING_LOST"
    FALSE_PLAYER_DETECTION = "FALSE_PLAYER_DETECTION"
    MODE_MISCLASSIFICATION = "MODE_MISCLASSIFICATION"
    SPIKE_MISSED = "SPIKE_MISSED"
    SPIKE_FALSE_POSITIVE = "SPIKE_FALSE_POSITIVE"
    FLOOR_MISCLASSIFIED = "FLOOR_MISCLASSIFIED"
    GAP_MISSED = "GAP_MISSED"
    GEOMETRY_COORDINATE_ERROR = "GEOMETRY_COORDINATE_ERROR"
    PHYSICS_MODEL_ERROR = "PHYSICS_MODEL_ERROR"
    PLANNER_TIMING_ERROR = "PLANNER_TIMING_ERROR"
    UNSAFE_TRAJECTORY_SELECTED = "UNSAFE_TRAJECTORY_SELECTED"
    INSUFFICIENT_REACTION_TIME = "INSUFFICIENT_REACTION_TIME"
    SHIP_CLEARANCE_ERROR = "SHIP_CLEARANCE_ERROR"
    TRANSITION_ERROR = "TRANSITION_ERROR"
    STALE_DECISION = "STALE_DECISION"
    FRAME_BUDGET_EXHAUSTED = "FRAME_BUDGET_EXHAUSTED"
    UNKNOWN_FAILURE = "UNKNOWN_FAILURE"
    PROVEN_IMPOSSIBLE = "PROVEN_IMPOSSIBLE"


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Overrides scoped to this evaluation only."""

    name: str = "baseline"
    app: AppConfig = field(default_factory=AppConfig)
    cube: CubePlannerConfig = field(default_factory=CubePlannerConfig)
    ship: ShipPlannerConfig = field(default_factory=ShipPlannerConfig)
    ship_latency_ticks: int = 0

    def __post_init__(self) -> None:
        if type(self.ship_latency_ticks) is not int or not 0 <= self.ship_latency_ticks <= 12:
            raise ValueError("ship latency must be within 0..12 ticks")

    def record(self) -> dict[str, object]:
        return {
            "name": self.name,
            "vision": asdict(self.app.vision),
            "cube": asdict(self.cube),
            "ship": asdict(self.ship),
            "ship_latency_ticks": self.ship_latency_ticks,
        }


@dataclass(frozen=True, slots=True)
class _Observation:
    mode: GameMode
    geometry: LocalGeometry
    width: float
    height: float
    vx: float
    vy: float
    grounded: bool
    confidence: float


@dataclass(frozen=True, slots=True)
class _Candidate:
    jump_delay: int | None
    ship_actions: tuple[bool, ...]
    collision_tick: int | None

    def action(self, tick: int, segment_steps: int) -> Action:
        if self.ship_actions:
            segment = min(tick // segment_steps, len(self.ship_actions) - 1)
            return Action.HOLD if self.ship_actions[segment] else Action.RELEASE
        return Action.PRESS if self.jump_delay == tick else Action.RELEASE


@dataclass(frozen=True, slots=True)
class _Decision:
    chosen: _Candidate
    candidates: tuple[_Candidate, ...]
    horizon: int
    segment_steps: int
    confidence: float


@dataclass(slots=True)
class _Mean:
    total: float = 0.0
    count: int = 0
    minimum: float | None = None

    def add(self, sample: float | None) -> None:
        if sample is not None:
            self.total += sample
            self.count += 1
            self.minimum = sample if self.minimum is None else min(self.minimum, sample)

    def merge(self, other: _Mean) -> None:
        self.total += other.total
        self.count += other.count
        if other.minimum is not None:
            self.minimum = (
                other.minimum if self.minimum is None else min(self.minimum, other.minimum)
            )

    @property
    def mean(self) -> float | None:
        return self.total / self.count if self.count else None


@dataclass(slots=True)
class ModeMetrics:
    counts: Counter[str] = field(default_factory=Counter)
    clearance: _Mean = field(default_factory=_Mean)
    landing_margin: _Mean = field(default_factory=_Mean)
    reaction_margin: _Mean = field(default_factory=_Mean)
    planning_time: _Mean = field(default_factory=_Mean)
    plans_over_tick_budget: int = 0
    maximum_plan_ms: float | None = None
    forecast_correctness: list[list[int]] = field(
        default_factory=lambda: [[0, 0] for _ in range(10)]
    )

    def merge(self, other: ModeMetrics) -> None:
        self.counts.update(other.counts)
        self.clearance.merge(other.clearance)
        self.landing_margin.merge(other.landing_margin)
        self.reaction_margin.merge(other.reaction_margin)
        self.planning_time.merge(other.planning_time)
        self.plans_over_tick_budget += other.plans_over_tick_budget
        if other.maximum_plan_ms is not None:
            self.maximum_plan_ms = max(self.maximum_plan_ms or 0.0, other.maximum_plan_ms)
        for own, incoming in zip(
            self.forecast_correctness, other.forecast_correctness, strict=True,
        ):
            own[0] += incoming[0]
            own[1] += incoming[1]

    def report(self) -> dict[str, object]:
        def rate(numerator: str, denominator: str) -> float | None:
            return (
                self.counts[numerator] / self.counts[denominator]
                if self.counts[denominator] else None
            )

        return {
            "counts": dict(sorted(self.counts.items())),
            "collision_rate_per_mode_visit": rate("collisions", "visits"),
            "survival_rate_per_mode_visit": rate("surviving_visits", "visits"),
            "safe_landing_fraction": rate("safe_landings", "landings"),
            "gap_traversal_rate": rate("gaps_traversed", "gaps_reached"),
            "false_safe_rate": rate("false_safe", "forecast_safe"),
            "false_unsafe_rate": rate("false_unsafe", "forecast_unsafe"),
            "all_unsafe_recognition_precision": rate("correct_all_unsafe", "all_unsafe"),
            "all_unsafe_recognition_recall": rate("correct_all_unsafe", "reference_all_unsafe"),
            "control_switches_per_second": (
                self.counts["switches"] * 60 / self.counts["ticks"]
                if self.counts["ticks"] else None
            ),
            "minimum_clearance": self.clearance.minimum,
            "average_clearance": self.clearance.mean,
            "average_landing_margin": self.landing_margin.mean,
            "average_reaction_margin_ticks": self.reaction_margin.mean,
            "confidence_vs_forecast_correctness": [
                {"bin": index, "samples": samples, "correct": correct}
                for index, (samples, correct) in enumerate(self.forecast_correctness)
            ],
            "timing": {
                "average_plan_ms": self.planning_time.mean,
                "maximum_plan_ms": self.maximum_plan_ms,
                "plans_over_tick_budget": self.plans_over_tick_budget,
            },
        }


@dataclass(slots=True)
class Rollout:
    status: SimulationStatus
    ticks: int
    modes: dict[GameMode, ModeMetrics]
    transitions: tuple[GameMode, ...]
    transition_confirmation_ticks: tuple[int, ...]
    failure: FailureCategory | None
    diagnostics: dict[str, object]
    stages_ms: dict[str, float]

    @property
    def solved(self) -> bool:
        return self.status is SimulationStatus.COMPLETE

    @property
    def false_safe(self) -> int:
        return sum(mode.counts["false_safe"] for mode in self.modes.values())


def _oracle(scenario: EvaluationScenario, result: StepResult) -> _Observation:
    level, config, state = scenario.level, scenario.config, result.state
    left = result.camera_x - state.x
    right = left + VIEWPORT_WORLD_WIDTH

    def visible(start: float, end: float) -> bool:
        return end - state.x > left and start - state.x < right

    floors = tuple(
        FloorSegment(
            max(left, segment.start_x - state.x),
            min(right, segment.end_x - state.x),
            segment.height - state.y,
            f"floor-{index}",
        )
        for index, segment in enumerate(level.floor)
        if visible(segment.start_x, segment.end_x)
    )
    solids = tuple(
        SolidRect(
            AABB(
                block.bounds.x - state.x, block.bounds.y - state.y,
                block.bounds.width, block.bounds.height,
            ),
            f"block-{index}",
        )
        for index, block in enumerate(level.blocks)
        if visible(block.bounds.x, block.bounds.right)
    )
    solids += (SolidRect(AABB(left, level.ceiling_y - state.y, right - left, 6), "ceiling"),)
    spikes = tuple(
        Spike(
            spike.x - state.x, spike.base_y - state.y,
            spike.width, spike.height, f"spike-{index}",
        )
        for index, spike in enumerate(level.spikes)
        if visible(spike.x, spike.x + spike.width)
    )
    death_y = -config.player_height * (1 if state.mode is GameMode.CUBE else 2) - state.y
    return _Observation(
        state.mode, LocalGeometry(floors, solids, spikes, death_y),
        config.player_width, config.player_height, state.vx or config.horizontal_speed,
        state.vy, state.grounded, 1.0,
    )


def _plan(
    observation: _Observation, held: bool, dt: float, config: EvaluationConfig,
    input_state: ShipInputState | None = None,
) -> _Decision:
    obs = observation
    if obs.mode is GameMode.CUBE:
        state = CubeState(0, 0, obs.vx, obs.vy, obs.width, obs.height, obs.grounded)
        physics = CubePhysicsParameters(
            horizontal_speed=obs.vx, collision_width=obs.width, collision_height=obs.height,
            time_step=dt,
        )
        plan = plan_cube_action(state, obs.geometry, physics, config.cube)
        candidates = tuple(
            _Candidate(
                candidate.candidate.jump_delay_frames, (),
                ceil(candidate.trajectory.collision.time / dt - 1e-8)
                if candidate.trajectory.collision is not None else None,
            )
            for candidate in plan.evaluated_candidates
        )
        chosen_index = plan.evaluated_candidates.index(plan.selected_candidate)
        return _Decision(
            candidates[chosen_index], candidates, ceil(config.cube.horizon_seconds / dt),
            1, plan.confidence,
        )

    ship = ShipState(0, 0, obs.vx, obs.vy, obs.width, obs.height, held, obs.confidence)
    plan_ship = plan_ship_action(
        ship, obs.geometry,
        parameters=ShipPhysicsParameters(
            time_step=dt, response_latency_seconds=config.ship_latency_ticks * dt,
        ),
        config=config.ship, input_state=input_state,
    )
    selected_index = plan_ship.candidates.index(plan_ship.selected_candidate)
    ship_candidates = tuple(
        _Candidate(
            None, candidate.actions,
            None if candidate.trajectory.collision_time_seconds is None else
            ceil(candidate.trajectory.collision_time_seconds / dt - 1e-8),
        )
        for candidate in plan_ship.candidates
    )
    return _Decision(
        ship_candidates[selected_index], ship_candidates,
        plan_ship.horizon_steps, config.ship.segment_steps,
        plan_ship.confidence,
    )


def _reference_safe(
    simulator: ReferenceSimulator, candidate: _Candidate, ticks: int, segment: int,
    resolution: int | None = None,
) -> bool:
    return _replay_reference(simulator, candidate, ticks, segment, resolution) is None


def _replay_reference(
    simulator: ReferenceSimulator, candidate: _Candidate, ticks: int, segment: int,
    resolution: int | None = None,
) -> StepResult | None:
    """Return the first lethal outcome, if any, on a matched schedule."""
    branch = simulator.fork(substeps=resolution, measure_clearance=False)
    for tick in range(ticks):
        result = branch.step(candidate.action(tick, segment))
        if result.status is SimulationStatus.DEAD:
            return result
        if result.status is SimulationStatus.COMPLETE:
            break
    return None


def _observation_evidence(observation: _Observation) -> dict[str, object]:
    local = observation.geometry.nearest(0, 4)
    return {
        "mode": observation.mode.value,
        "vx": observation.vx,
        "vy": observation.vy,
        "grounded": observation.grounded,
        "width": observation.width,
        "height": observation.height,
        "geometry_items": observation.geometry.item_count,
        "uncertainty": observation.geometry.uncertainty,
        "nearby_floors": [asdict(floor) for floor in local.floors],
        "nearby_solids": [asdict(solid) for solid in local.solids],
        "nearby_spikes": [asdict(spike) for spike in local.spikes],
    }


def _assess_forecast(
    simulator: ReferenceSimulator, decision: _Decision, ticks: int, stats: ModeMetrics,
) -> tuple[bool | None, bool | None, bool | None]:
    """Compare one selected schedule and check alternatives when either side is all-unsafe."""
    if ticks <= 0:
        return None, None, None
    chosen = decision.chosen
    segment = decision.segment_steps
    predicted = chosen.collision_tick is None or chosen.collision_tick > ticks
    actual = _reference_safe(simulator, chosen, ticks, segment)
    if predicted != actual and _reference_safe(simulator, chosen, ticks, segment, 16) != actual:
        stats.counts["indeterminate_forecasts"] += 1
        return predicted, None, None

    stats.counts["forecast_safe" if predicted else "forecast_unsafe"] += 1
    stats.counts["false_safe"] += int(predicted and not actual)
    stats.counts["false_unsafe"] += int(not predicted and actual)
    confidence = stats.forecast_correctness[min(9, int(decision.confidence * 10))]
    confidence[0] += 1
    confidence[1] += int(predicted == actual)
    all_unsafe = all(
        candidate.collision_tick is not None and candidate.collision_tick <= ticks
        for candidate in decision.candidates
    )
    stats.counts["all_unsafe"] += int(all_unsafe)

    alternatives = decision.candidates
    reference_all_unsafe = False
    if not actual:
        reference_all_unsafe = all(
            not _reference_safe(simulator, candidate, ticks, segment, 16)
            for candidate in alternatives
        )
    stats.counts["reference_all_unsafe"] += int(reference_all_unsafe)
    stats.counts["correct_all_unsafe"] += int(all_unsafe and reference_all_unsafe)
    if chosen.jump_delay == 0 and actual:
        delays = sorted(
            (candidate for candidate in alternatives if candidate.jump_delay is not None),
            key=lambda candidate: -(candidate.jump_delay or 0),
        )
        usable = [candidate for candidate in delays if (candidate.jump_delay or 0) < ticks]
        latest = next(
            (candidate for candidate in usable
             if _reference_safe(simulator, candidate, ticks, segment)),
            chosen,
        )
        stats.reaction_margin.add(latest.jump_delay)
        stats.counts["right_censored_reaction_margins"] += int(
            latest is usable[0] or ticks < decision.horizon
        ) if usable else 1
    return predicted, actual, reference_all_unsafe


def _counterfactuals(
    scenario: EvaluationScenario, result: StepResult, simulator: ReferenceSimulator,
    observed: _Observation, held: bool, config: EvaluationConfig, horizon: int,
    input_state: ShipInputState | None = None,
) -> dict[str, object]:
    truth = _oracle(scenario, result)
    diagnostics: dict[str, object] = {}
    for label, inputs in (
        ("true_player", replace(truth, geometry=observed.geometry)),
        ("true_geometry", replace(observed, geometry=truth.geometry)),
        ("both", truth),
    ):
        alternative = _plan(inputs, held, scenario.config.step_seconds, config, input_state)
        diagnostics[label] = {
            "reference_safe": _reference_safe(
                simulator, alternative.chosen, horizon, alternative.segment_steps, 16,
            ),
            "action": alternative.chosen.action(0, alternative.segment_steps).value,
            "jump_delay": alternative.chosen.jump_delay,
            "ship_actions": alternative.chosen.ship_actions,
        }
    return diagnostics


def _classify(
    result: StepResult, assessment: FrameAssessment | None, predicted: bool | None,
    actual: bool | None, all_unsafe: bool | None, confirmed: GameMode | None,
    expected_transition: bool,
) -> FailureCategory:
    if result.status is SimulationStatus.RUNNING:
        return FailureCategory.FRAME_BUDGET_EXHAUSTED
    if expected_transition and confirmed is not result.state.mode:
        return FailureCategory.TRANSITION_ERROR
    if assessment is not None:
        for flag, category in (
            ("false_player", FailureCategory.FALSE_PLAYER_DETECTION),
            ("track_lost", FailureCategory.PLAYER_TRACKING_LOST),
            ("player_missing", FailureCategory.PLAYER_NOT_DETECTED),
            ("mode_mismatch", FailureCategory.MODE_MISCLASSIFICATION),
            ("spike_missed", FailureCategory.SPIKE_MISSED),
            ("spike_false_positive", FailureCategory.SPIKE_FALSE_POSITIVE),
            ("gap_missed", FailureCategory.GAP_MISSED),
            ("floor_mismatch", FailureCategory.FLOOR_MISCLASSIFIED),
            ("coordinate_error", FailureCategory.GEOMETRY_COORDINATE_ERROR),
        ):
            if getattr(assessment, flag):
                return category
    if predicted is True and actual is False:
        return FailureCategory.PHYSICS_MODEL_ERROR
    if actual is False and all_unsafe is False:
        return FailureCategory.UNSAFE_TRAJECTORY_SELECTED
    if all_unsafe:
        return FailureCategory.INSUFFICIENT_REACTION_TIME
    if result.state.mode is GameMode.SHIP:
        return FailureCategory.SHIP_CLEARANCE_ERROR
    return FailureCategory.UNKNOWN_FAILURE


def evaluate_scenario(
    scenario: EvaluationScenario,
    mode: EvaluationMode,
    config: EvaluationConfig | None = None,
    *,
    perception: PerceptionEvaluator | None = None,
    maximum_ticks: int = MAX_TICKS,
    ship_probe: bool = False,
) -> Rollout:
    if mode not in (EvaluationMode.ORACLE, EvaluationMode.END_TO_END):
        raise ValueError("a rollout requires exactly one evaluation path")
    if type(maximum_ticks) is not int or not 1 <= maximum_ticks <= MAX_TICKS:
        raise ValueError("tick limit is outside bounds")
    policy = config or EvaluationConfig()
    sim = ReferenceSimulator(
        scenario.level, scenario.config, scenario.initial_state,
        ship_response_ticks=policy.ship_latency_ticks,
    )
    result = sim.reset()
    vision = mode is EvaluationMode.END_TO_END
    if vision:
        from geometry_dash_ai.evaluation.perception import (
            PerceptionEvaluator,
            to_planner_observation,
        )
        from geometry_dash_ai.evaluation.render import profile_for_scenario, render_observation
        from geometry_dash_ai.vision.pipeline import build_pipeline

        evaluator = perception if perception is not None else PerceptionEvaluator()
        evaluator.begin_case()
        pipeline = build_pipeline(policy.app)
        profile = profile_for_scenario(scenario)

    metrics = {mode: ModeMetrics() for mode in GameMode}
    metrics[result.state.mode].counts["visits"] += 1
    transitions: list[GameMode] = []
    confirmation_ticks: list[int] = []
    pending: tuple[GameMode, int] | None = None
    confirmed: GameMode | None = None
    last_observed_mode: GameMode | None = None
    prior_jump_target: int | None = None
    held = result.state.input_held
    ship_input = ShipInputState(held, held)
    speed_history: deque[float] = deque(maxlen=7)
    speed_mode: GameMode | None = None
    last_switch: int | None = None
    reported_bad_streak = rapid_switch_streak = 0
    gaps_reached: set[int] = set()
    gaps_traversed: set[int] = set()
    assessment: FrameAssessment | None = None
    recent_assessment: FrameAssessment | None = None
    recent_assessment_tick = -100
    first_false_safe: dict[str, object] | None = None
    ship_unsafe_streak: dict[str, object] | None = None
    ship_history: deque[tuple[int, ReferenceSimulator]] | None = (
        deque(maxlen=LOOKBACK_TICKS) if ship_probe else None
    )
    streak_replay: tuple[
        ReferenceSimulator, tuple[tuple[int, ReferenceSimulator], ...], int,
    ] | None = None
    stages = dict(render=0.0, perception=0.0, planning=0.0, reference=0.0)
    dt = scenario.config.step_seconds
    predicted = actual = all_unsafe = None
    action = Action.RELEASE
    decision: _Decision | None = None

    for tick in range(maximum_ticks):
        state = result.state
        physical_mode = state.mode
        stats = metrics[physical_mode]
        if vision:
            stamp = 1_000_000_000 + round(tick * dt * 1e9)
            started = perf_counter()
            rendered = render_observation(
                result, scenario.level, tick, stamp, config=scenario.config, profile=profile,
            )
            stages["render"] += (perf_counter() - started) * 1000
            started = perf_counter()
            snapshot = pipeline.process(rendered.frame)
            assessment = evaluator.add(rendered.truth, snapshot)
            observed = to_planner_observation(snapshot)
            stages["perception"] += (perf_counter() - started) * 1000
            if (
                not assessment.mode_mismatch and observed is not None
                and observed.mode == physical_mode
            ):
                confirmed = observed.mode
            if any(
                getattr(assessment, flag) for flag in (
                    "player_missing", "false_player", "track_lost", "mode_mismatch",
                    "spike_missed", "gap_missed", "spike_false_positive",
                    "floor_mismatch", "coordinate_error",
                )
            ):
                recent_assessment, recent_assessment_tick = assessment, tick
            observation = _Observation(
                observed.mode, observed.geometry, observed.width, observed.height,
                observed.vx, observed.vy, observed.grounded, observed.confidence,
            ) if observed is not None else None
            if observation is None:
                speed_history.clear()
                speed_mode = None
            else:
                if observation.mode is not speed_mode:
                    speed_history.clear()
                    speed_mode = observation.mode
                speed_history.append(observation.vx)
                observation = replace(observation, vx=float(median(speed_history)))
        else:
            observation = _oracle(scenario, result)
            confirmed = observation.mode

        if pending is not None and confirmed is pending[0]:
            confirmation_ticks.append(tick - pending[1])
            pending = None

        decision = None
        horizon = 0
        if observation is not None:
            # A cube cannot commit a jump while airborne. Reconsider on its next grounded frame.
            if observation.mode is GameMode.SHIP or observation.grounded:
                started = perf_counter()
                decision = _plan(observation, held, dt, policy, ship_input)
                plan_ms = (perf_counter() - started) * 1000
                stages["planning"] += plan_ms
                stats.planning_time.add(plan_ms)
                stats.counts["plans"] += 1
                stats.plans_over_tick_budget += int(plan_ms > dt * 1000)
                stats.maximum_plan_ms = max(stats.maximum_plan_ms or 0.0, plan_ms)
        else:
            stats.counts["observations_withheld"] += 1

        action = Action.RELEASE
        predicted = actual = all_unsafe = None
        if decision is not None and observation is not None:
            action = decision.chosen.action(0, decision.segment_steps)
            first_observed_mode = observation.mode is not last_observed_mode
            if first_observed_mode and (tick or state.input_held):
                action = Action.RELEASE
            if observation.mode is not physical_mode:
                stats.counts["mode_mismatched_plans"] += 1
            boundary = next(
                (portal.x for portal in scenario.level.portals if portal.x > state.x + 1e-7),
                scenario.level.length,
            )
            # Score only complete ticks strictly preceding the first boundary.
            horizon = min(
                decision.horizon,
                floor((boundary - state.x - 1e-7) / (scenario.config.horizontal_speed * dt)),
            )
            if observation.mode is physical_mode and action is decision.chosen.action(
                0, decision.segment_steps
            ):
                started = perf_counter()
                predicted, actual, all_unsafe = _assess_forecast(sim, decision, horizon, stats)
                stages["reference"] += (perf_counter() - started) * 1000
                if predicted is True and actual is False and first_false_safe is None:
                    contact = _replay_reference(
                        sim, decision.chosen, horizon, decision.segment_steps, 16,
                    )
                    first_false_safe = {
                        "tick": tick, "mode": physical_mode.value, "action": action.value,
                        "horizon_ticks": horizon, "confidence": decision.confidence,
                        "jump_delay": decision.chosen.jump_delay,
                        "ship_actions": decision.chosen.ship_actions,
                        "reference_collision": (
                            contact.collision.kind if contact and contact.collision else None
                        ),
                        "reference_contact_x": contact.state.x if contact else None,
                        "reference_contact_y": contact.state.y if contact else None,
                        "planner_input": _observation_evidence(observation),
                    }
                    if vision:
                        started = perf_counter()
                        first_false_safe["true_input"] = _observation_evidence(
                            _oracle(scenario, result)
                        )
                        first_false_safe["counterfactuals"] = _counterfactuals(
                            scenario, result, sim, observation, held, policy, horizon, ship_input,
                        )
                        stages["reference"] += (perf_counter() - started) * 1000

        jump_target = (
            tick + decision.chosen.jump_delay
            if decision is not None and decision.chosen.jump_delay is not None else None
        )
        if prior_jump_target is not None and jump_target is not None:
            stats.counts["consecutive_jump_forecasts"] += 1
            stats.counts["jump_targets_shifted_over_one_tick"] += int(
                abs(prior_jump_target - jump_target) > 1
            )
        prior_jump_target = jump_target

        if observation is not None:
            last_observed_mode = observation.mode
        now_held = action in (Action.HOLD, Action.PRESS)
        if physical_mode is GameMode.SHIP:
            if all_unsafe is True and decision is not None:
                if ship_unsafe_streak is None:
                    ship_unsafe_streak = {
                        "tick": tick, "x": state.x, "y": state.y, "vy": state.vy,
                        "horizon_ticks": horizon, "candidate_count": len(decision.candidates),
                        "selected_actions": decision.chosen.ship_actions,
                        "predicted_collision_tick": decision.chosen.collision_tick,
                    }
                    if ship_history is not None:
                        streak_replay = (
                            sim.fork(),
                            tuple(
                                (tick - past_tick, past)
                                for past_tick, past in reversed(ship_history)
                            ),
                            horizon,
                        )
            else:
                ship_unsafe_streak = None
                streak_replay = None
            if ship_history is not None:
                ship_history.append((tick, sim.fork()))
            if now_held != held:
                stats.counts["switches"] += 1
                rapid = last_switch is not None and tick - last_switch <= 2
                stats.counts["rapid_reversals"] += int(rapid)
                rapid_switch_streak = rapid_switch_streak + 1 if rapid else 0
                stats.counts["unstable_switch_sequences"] += int(rapid_switch_streak == 3)
                last_switch = tick
            reported_bad_streak = reported_bad_streak + 1 if predicted is False else 0
            stats.counts["sustained_unsafe_forecasts"] += int(reported_bad_streak == 3)

        if physical_mode is GameMode.SHIP:
            ship_input = ship_input.advance(now_held, policy.ship_latency_ticks * dt, dt)
        held = now_held
        stats.counts["ticks"] += 1
        started = perf_counter()
        result = sim.step(action)
        stages["reference"] += (perf_counter() - started) * 1000
        stats.clearance.add(sim.clearance)
        if sim.landing is not None:
            stats.counts["landings"] += 1
            stats.counts["safe_landings"] += int(sim.landing.margin >= 0)
            stats.landing_margin.add(sim.landing.margin)
        if physical_mode is GameMode.CUBE:
            for index, (left, right) in enumerate(scenario.gap_intervals):
                if result.state.x + scenario.config.player_width >= left:
                    gaps_reached.add(index)
                if (
                    result.status is not SimulationStatus.DEAD and result.state.grounded
                    and result.state.x >= right and index in gaps_reached
                ):
                    gaps_traversed.add(index)
        if result.transitions:
            transitions.extend(result.transitions)
            pending = (result.transitions[-1], tick + 1)
            confirmed = None
            stats.counts["surviving_visits"] += 1
            for target in result.transitions:
                metrics[target].counts["visits"] += 1
            held = result.state.input_held
            ship_input = ShipInputState(held, held)
            ship_unsafe_streak = None
            streak_replay = None
            if ship_history is not None:
                ship_history.clear()
            last_switch = None
            reported_bad_streak = rapid_switch_streak = 0
        if result.status is not SimulationStatus.RUNNING:
            terminal_stats = metrics[result.state.mode]
            terminal_stats.counts[
                "collisions" if result.status is SimulationStatus.DEAD else "surviving_visits"
            ] += 1
            break

    metrics[GameMode.CUBE].counts["gaps_reached"] = len(gaps_reached)
    metrics[GameMode.CUBE].counts["gaps_traversed"] = len(gaps_traversed)
    failure = None
    if result.status is not SimulationStatus.COMPLETE:
        failure = FailureCategory.PROVEN_IMPOSSIBLE if (
            scenario.proven_impossible and result.status is SimulationStatus.DEAD
        ) else _classify(
            result, recent_assessment if tick - recent_assessment_tick <= 12 else assessment,
            predicted, actual, all_unsafe, confirmed, pending is not None,
        )
    diagnosis: dict[str, object] = {
        "tick": tick,
        "terminal_mode": result.state.mode.value,
        "x": result.state.x,
        "y": result.state.y,
        "collision": result.collision.kind if result.collision else None,
        "obstacle_index": result.collision.obstacle_index if result.collision else None,
        "simulated_action": action.value,
        "last_prediction_safe": predicted,
        "last_reference_safe": actual,
        "planner_confidence": decision.confidence if decision else None,
        "first_false_safe": first_false_safe,
    }
    if result.status is SimulationStatus.DEAD and ship_unsafe_streak is not None:
        diagnosis["ship_unsafe_streak_start"] = ship_unsafe_streak
    if result.status is SimulationStatus.DEAD and streak_replay is not None:
        onset, earlier, horizon = streak_replay
        started = perf_counter()
        diagnosis["ship_failure_probe"] = probe_ship_failure(
            onset, earlier, horizon, policy.ship, policy.ship_latency_ticks,
        )
        stages["reference"] += (perf_counter() - started) * 1000
    elif (
        ship_probe and result.status is SimulationStatus.DEAD and result.state.mode is GameMode.SHIP
    ):
        diagnosis["ship_failure_probe"] = {"classification": "no_verified_final_unsafe_streak"}
    return Rollout(
        result.status, tick + 1, metrics, tuple(transitions), tuple(confirmation_ticks),
        failure, diagnosis, stages,
    )
