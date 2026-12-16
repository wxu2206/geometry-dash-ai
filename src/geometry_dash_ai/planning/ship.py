"""Deterministic bounded receding-horizon planning for ship mode."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice, product
from math import ceil, floor, isfinite
from time import monotonic_ns

from geometry_dash_ai.physics.geometry import LocalGeometry, require_finite
from geometry_dash_ai.physics.ship import (
    MAX_SHIP_COMMAND_START_SECONDS,
    MAX_SHIP_STEPS,
    ShipInputState,
    ShipPhysicsParameters,
    ShipState,
    ShipTrajectory,
    simulate_ship_trajectory,
)


@dataclass(frozen=True, slots=True)
class ShipPlannerConfig:
    segments: int = 3
    segment_steps: int = 4
    maximum_candidates: int = 8
    switch_penalty: float = 12.0
    hysteresis_margin: float = 4.0

    def __post_init__(self) -> None:
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (self.segments, self.segment_steps, self.maximum_candidates)
        ):
            raise ValueError("ship planner integer limits are invalid")
        for name in ("switch_penalty", "hysteresis_margin"):
            require_finite(f"ShipPlannerConfig.{name}", getattr(self, name))
        if not 1 <= self.segments <= 5 or not 1 <= self.segment_steps <= 30:
            raise ValueError("ship planner horizon is outside bounds")
        if not 2 <= self.maximum_candidates <= 32:
            raise ValueError("ship candidate count is outside bounds")
        if not 0.0 <= self.switch_penalty <= 1_000.0:
            raise ValueError("ship switch penalty is outside bounds")
        if not 0.0 <= self.hysteresis_margin <= 100.0:
            raise ValueError("ship hysteresis is outside bounds")


@dataclass(frozen=True, slots=True)
class ShipCandidate:
    actions: tuple[bool, ...]
    trajectory: ShipTrajectory
    score: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.actions, tuple)
            or not 1 <= len(self.actions) <= 8
            or any(not isinstance(action, bool) for action in self.actions)
        ):
            raise ValueError("ship candidate actions are invalid")
        if (
            not isinstance(self.trajectory, ShipTrajectory)
            or isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not isfinite(self.score)
        ):
            raise ValueError("ship candidate trajectory or score is invalid")


@dataclass(frozen=True, slots=True)
class ShipDecision:
    hold: bool
    candidates: tuple[ShipCandidate, ...]
    selected_score: float
    confidence: float
    all_candidates_unsafe: bool
    planning_latency_ms: float
    horizon_steps: int = 0
    clearance_reserve: float = 0.0
    selected_candidate_index: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.hold, bool):
            raise ValueError("ship decision hold state is invalid")
        if (
            not isinstance(self.candidates, tuple)
            or not self.candidates
            or len(self.candidates) > 32
            or any(not isinstance(candidate, ShipCandidate) for candidate in self.candidates)
        ):
            raise ValueError("ship decision candidates are invalid")
        for name in ("selected_score", "confidence", "planning_latency_ms", "clearance_reserve"):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not isfinite(value)
            ):
                raise ValueError(f"ship decision {name} must be finite")
        if not 0.0 <= self.confidence <= 1.0 or self.planning_latency_ms < 0.0:
            raise ValueError("ship decision confidence or latency is invalid")
        if (
            type(self.horizon_steps) is not int or not 0 <= self.horizon_steps <= MAX_SHIP_STEPS
            or self.clearance_reserve < 0.0
        ):
            raise ValueError("ship decision horizon or clearance reserve is invalid")
        if self.selected_candidate_index is not None:
            index = self.selected_candidate_index
            if type(index) is not int or not 0 <= index < len(self.candidates):
                raise ValueError("ship selected candidate index is invalid")
            winner = self.candidates[index]
            if winner.actions[0] is not self.hold or winner.score != self.selected_score:
                raise ValueError("ship selected candidate index disagrees with the decision")
        if not isinstance(self.all_candidates_unsafe, bool):
            raise ValueError("ship decision unsafe metadata is invalid")
        if self.all_candidates_unsafe != all(
            not candidate.trajectory.survived for candidate in self.candidates
        ):
            raise ValueError("ship decision unsafe metadata is inconsistent")
        selected = max(
            self.candidates,
            key=lambda candidate: (candidate.trajectory.survived, candidate.score),
        )
        if self.hold not in {candidate.actions[0] for candidate in self.candidates}:
            raise ValueError("ship decision selected action is absent from candidates")
        if not any(
            candidate.actions[0] is self.hold
            and abs(candidate.score - self.selected_score) <= 1e-7
            for candidate in self.candidates
        ):
            raise ValueError("ship decision selected score is inconsistent")
        if not isfinite(selected.score):
            raise ValueError("ship decision selected score is invalid")

    @property
    def selected_candidate(self) -> ShipCandidate:
        if self.selected_candidate_index is not None:
            return self.candidates[self.selected_candidate_index]
        return next(
            candidate for candidate in self.candidates
            if candidate.actions[0] is self.hold
            and abs(candidate.score - self.selected_score) <= 1e-7
        )


def plan_ship_action(
    state: ShipState,
    geometry: LocalGeometry,
    parameters: ShipPhysicsParameters | None = None,
    config: ShipPlannerConfig | None = None,
    *,
    input_state: ShipInputState | None = None,
    command_start_seconds: float = 0.0,
) -> ShipDecision:
    """Rank bounded action sequences whose first command starts after the observation offset."""
    if not isinstance(state, ShipState):
        raise ValueError("ship state is invalid")
    if not isinstance(geometry, LocalGeometry):
        raise ValueError("ship geometry is invalid")
    if parameters is not None and not isinstance(parameters, ShipPhysicsParameters):
        raise ValueError("ship physics parameters are invalid")
    if config is not None and not isinstance(config, ShipPlannerConfig):
        raise ValueError("ship planner config is invalid")
    if input_state is not None and not isinstance(input_state, ShipInputState):
        raise ValueError("ship input history is invalid")
    require_finite("ship command start time", command_start_seconds)
    if not 0.0 <= command_start_seconds <= MAX_SHIP_COMMAND_START_SECONDS:
        raise ValueError("ship command start time is outside bounds")
    started = monotonic_ns()
    physics = parameters or ShipPhysicsParameters()
    planner = config or ShipPlannerConfig()
    controls = input_state or ShipInputState(state.held, state.held)
    sequences = _candidate_sequences(planner)
    target_y = _corridor_target(state, geometry)
    clearance_reserve = max(geometry.uncertainty, 1.0 - state.confidence) * min(
        12.0, state.height * 0.25,
    )
    nominal_steps = planner.segments * planner.segment_steps
    response_steps = ceil(
        (command_start_seconds + physics.response_latency_seconds) / physics.time_step - 1e-9
    )
    # Retain enough time for delayed commands where the configured and hard
    # limits permit it. The nominal schedule remains unchanged for zero delay.
    horizon_limit = floor(physics.horizon_seconds / physics.time_step + 1e-9)
    horizon_steps = max(nominal_steps, min(
        MAX_SHIP_STEPS, horizon_limit, nominal_steps + response_steps,
    ))
    evaluated = tuple(
        _candidate(
            state, geometry, physics, planner, sequence, target_y, controls,
            horizon_steps - nominal_steps, clearance_reserve, command_start_seconds,
        )
        for sequence in sequences
    )
    selected = max(evaluated, key=lambda item: _candidate_rank(item, clearance_reserve))
    # Preserve current action unless switching earns a meaningful advantage.
    current = max(
        (item for item in evaluated if item.actions[0] is controls.commanded_held),
        key=lambda item: _candidate_rank(item, clearance_reserve),
        default=selected,
    )
    if (
        current.trajectory.survived
        and _candidate_rank(current, clearance_reserve)[:2]
        == _candidate_rank(selected, clearance_reserve)[:2]
        and current.score + planner.hysteresis_margin >= selected.score
    ):
        selected = current
    unsafe = not any(item.trajectory.survived for item in evaluated)
    confidence = (1.0 - geometry.uncertainty) * (1.0 if selected.trajectory.survived else 0.25)
    if clearance_reserve > 0.0 and selected.trajectory.survived:
        confidence *= min(1.0, selected.trajectory.minimum_clearance / clearance_reserve)
    return ShipDecision(
        selected.actions[0],
        evaluated,
        selected.score,
        max(0.0, min(1.0, confidence * state.confidence)),
        unsafe,
        (monotonic_ns() - started) / 1_000_000.0,
        horizon_steps,
        clearance_reserve,
        evaluated.index(selected),
    )


def _candidate_rank(candidate: ShipCandidate, reserve: float) -> tuple[bool, bool, float]:
    survived = candidate.trajectory.survived
    return survived, survived and candidate.trajectory.minimum_clearance >= reserve, candidate.score


def _candidate_sequences(config: ShipPlannerConfig) -> tuple[tuple[bool, ...], ...]:
    sequences = tuple(product((False, True), repeat=config.segments))
    if len(sequences) <= config.maximum_candidates:
        return sequences
    # Pair each release-first sequence with its hold-first complement. Put
    # sustained inputs first so even a two-candidate budget can steer both ways.
    sustained = (False,) * config.segments
    # Keep both early and late switches available under a limited budget.
    boundaries = sorted(
        range(1, config.segments), key=lambda index: (min(index, config.segments - index), index),
    )
    single_switches = tuple(
        (False,) * boundary + (True,) * (config.segments - boundary) for boundary in boundaries
    )
    regular = sorted(
        (sequence for sequence in sequences[: len(sequences) // 2]
         if sequence != sustained and sequence not in single_switches),
        key=lambda actions: sum(
            first != second for first, second in zip(actions, actions[1:], strict=False)
        ),
    )
    interleaved = (
        pair
        for sequence in (sustained, *single_switches, *regular)
        for pair in (sequence, tuple(not held for held in sequence))
    )
    return tuple(islice(interleaved, config.maximum_candidates))


def _candidate(
    state: ShipState,
    geometry: LocalGeometry,
    physics: ShipPhysicsParameters,
    config: ShipPlannerConfig,
    actions: tuple[bool, ...],
    target_y: float,
    controls: ShipInputState,
    tail_steps: int,
    clearance_reserve: float,
    command_start_seconds: float,
) -> ShipCandidate:
    trajectory = simulate_ship_trajectory(
        state, geometry, physics, actions, config.segment_steps,
        input_state=controls, tail_steps=tail_steps, command_start_seconds=command_start_seconds,
    )
    switches = sum(
        first != second
        for first, second in zip((controls.commanded_held, *actions), actions, strict=False)
    )
    terminal = trajectory.samples[-1]
    center_cost = abs(terminal.y - target_y) * 0.5
    score = (
        (10_000.0 if trajectory.survived else -10_000.0)
        + min(trajectory.minimum_clearance, 250.0) * 4.0
        - switches * config.switch_penalty
        - center_cost
        - max(0.0, clearance_reserve - trajectory.minimum_clearance) * 20.0
    )
    return ShipCandidate(actions, trajectory, score)


def _corridor_target(state: ShipState, geometry: LocalGeometry) -> float:
    floor_heights = (
        floor.height
        for floor in geometry.floors
        if floor.start_x <= state.x <= floor.end_x
    )
    floor = max(floor_heights, default=None)
    ceiling_bottoms = (
        solid.bounds.y
        for solid in geometry.solids
        if solid.bounds.y > state.y
        and solid.bounds.x <= state.x + state.vx * 0.25
        and solid.bounds.right >= state.x
    )
    ceiling = min(ceiling_bottoms, default=None)
    if floor is None or ceiling is None or ceiling - floor <= state.height:
        return state.y
    return (floor + ceiling - state.height) / 2.0
