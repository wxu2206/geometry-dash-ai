"""Analytical ship motion, delayed commands, and continuous collision forecasts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot, inf

from geometry_dash_ai.physics.geometry import (
    AABB,
    LocalGeometry,
    Spike,
    require_finite,
    require_positive,
    swept_spike_collision_time,
)

MAX_SHIP_STEPS = 240
MAX_SHIP_RESPONSE_SECONDS = 0.25
MAX_SHIP_COMMAND_START_SECONDS = 0.5
MAX_SHIP_PENDING_EDGES = 32
_EPSILON = 1e-10


@dataclass(frozen=True, slots=True)
class ShipState:
    x: float
    y: float
    vx: float
    vy: float
    width: float
    height: float
    held: bool
    confidence: float = 1.0

    def __post_init__(self) -> None:
        for name in ("x", "y", "vx", "vy", "confidence"):
            require_finite(f"ShipState.{name}", getattr(self, name))
        require_positive("ShipState.width", self.width)
        require_positive("ShipState.height", self.height)
        if not isinstance(self.held, bool) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("ship held/confidence is invalid")

    @property
    def bounds(self) -> AABB:
        return AABB(self.x, self.y, self.width, self.height)


@dataclass(frozen=True, slots=True)
class ShipPhysicsParameters:
    held_acceleration: float = 760.0
    released_acceleration: float = -620.0
    maximum_up_velocity: float = 260.0
    maximum_down_velocity: float = -260.0
    response_latency_seconds: float = 0.0
    time_step: float = 1.0 / 60.0
    horizon_seconds: float = 0.6

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            require_finite(f"ShipPhysicsParameters.{name}", value)
        if self.held_acceleration <= 0 or self.released_acceleration >= 0:
            raise ValueError("ship accelerations must point in opposite directions")
        if self.maximum_up_velocity <= 0 or self.maximum_down_velocity >= 0:
            raise ValueError("ship velocity limits are invalid")
        if not 0.0 <= self.response_latency_seconds <= MAX_SHIP_RESPONSE_SECONDS:
            raise ValueError("ship response latency is outside bounds")
        if not 1e-3 <= self.time_step <= 0.05 or not 0.05 <= self.horizon_seconds <= 2.0:
            raise ValueError("ship time step or horizon is outside bounds")


@dataclass(frozen=True, slots=True)
class ShipInputEdge:
    """A requested change scheduled to become effective on a future frame."""

    remaining_seconds: float
    held: bool

    def __post_init__(self) -> None:
        require_finite("ShipInputEdge.remaining_seconds", self.remaining_seconds)
        if not 0.0 <= self.remaining_seconds <= MAX_SHIP_RESPONSE_SECONDS:
            raise ValueError("ship input edge delay is outside bounds")
        if type(self.held) is not bool:
            raise ValueError("ship input edge must be a boolean hold or release")


@dataclass(frozen=True, slots=True)
class ShipInputState:
    """Effective and requested input at an observation boundary."""

    effective_held: bool
    commanded_held: bool
    pending: tuple[ShipInputEdge, ...] = ()

    def __post_init__(self) -> None:
        if type(self.effective_held) is not bool or type(self.commanded_held) is not bool:
            raise ValueError("ship input states must be boolean")
        if not isinstance(self.pending, tuple) or len(self.pending) > MAX_SHIP_PENDING_EDGES:
            raise ValueError("ship pending input exceeds bounds")
        prior_time = -1.0
        prior_held = self.effective_held
        for edge in self.pending:
            if (
                not isinstance(edge, ShipInputEdge)
                or edge.remaining_seconds <= prior_time
                or edge.held is prior_held
            ):
                raise ValueError("ship pending input must be ordered alternating edges")
            prior_time, prior_held = edge.remaining_seconds, edge.held
        if prior_held is not self.commanded_held:
            raise ValueError("ship commanded input disagrees with its pending edges")

    def advance(
        self, commanded_held: bool, response_latency_seconds: float, elapsed_seconds: float,
    ) -> ShipInputState:
        """Advance input delivery alone from one observation to the next."""
        edge = ShipInputEdge(response_latency_seconds, commanded_held)
        require_finite("ship input elapsed seconds", elapsed_seconds)
        if not 0.0 <= elapsed_seconds <= 2.0:
            raise ValueError("ship input elapsed time is outside bounds")
        _validate_history_delay(self, response_latency_seconds)
        pending = self.pending
        if commanded_held is not self.commanded_held:
            if (
                pending
                and abs(pending[-1].remaining_seconds - response_latency_seconds) <= _EPSILON
            ):
                pending = pending[:-1]
            else:
                pending = (*pending, edge)
        delivered = self.effective_held
        waiting: list[ShipInputEdge] = []
        for previous in pending:
            remaining = previous.remaining_seconds - elapsed_seconds
            if remaining <= _EPSILON:
                delivered = previous.held
            else:
                waiting.append(ShipInputEdge(remaining, previous.held))
        return ShipInputState(delivered, commanded_held, tuple(waiting))


@dataclass(frozen=True, slots=True)
class ShipTrajectory:
    samples: tuple[ShipState, ...]
    survived: bool
    collision_kind: str | None
    minimum_clearance: float
    collision_time_seconds: float | None = None
    collision_obstacle_id: str | None = None


@dataclass(frozen=True, slots=True)
class _Motion:
    x: float
    y: float
    vx: float
    vy: float
    acceleration: float

    def height_at(self, time: float) -> float:
        return self.y + time * (self.vy + 0.5 * self.acceleration * time)

    def after(self, time: float) -> _Motion:
        return _Motion(
            self.x + self.vx * time, self.height_at(time),
            self.vx, self.vy + self.acceleration * time, self.acceleration,
        )


@dataclass(frozen=True, slots=True)
class _Contact:
    time: float
    kind: str
    obstacle_id: str


def _validate_history_delay(input_state: ShipInputState, delay: float) -> None:
    if input_state.pending and input_state.pending[-1].remaining_seconds > delay + _EPSILON:
        raise ValueError("ship pending input extends beyond the configured delay")


def simulate_ship_trajectory(
    initial: ShipState,
    geometry: LocalGeometry,
    parameters: ShipPhysicsParameters,
    actions: tuple[bool, ...],
    segment_steps: int,
    *,
    input_state: ShipInputState | None = None,
    tail_steps: int = 0,
    command_start_seconds: float = 0.0,
) -> ShipTrajectory:
    """Forecast from the observation, with new commands beginning at the requested offset.

    Pending input stays relative to the observation. An optional tail extends the final command.
    """
    if not isinstance(initial, ShipState) or not isinstance(parameters, ShipPhysicsParameters):
        raise ValueError("ship state or physics parameters are invalid")
    if not isinstance(actions, tuple) or not actions or len(actions) > 8:
        raise ValueError("ship action sequence must contain 1..8 segments")
    if any(type(action) is not bool for action in actions):
        raise ValueError("ship actions must be booleans")
    if type(segment_steps) is not int or not 1 <= segment_steps <= 30:
        raise ValueError("ship segment length must be within 1..30 steps")
    if type(tail_steps) is not int or tail_steps < 0:
        raise ValueError("ship tail length must be a nonnegative number of steps")
    require_finite("ship command start time", command_start_seconds)
    if not 0.0 <= command_start_seconds <= MAX_SHIP_COMMAND_START_SECONDS:
        raise ValueError("ship command start time is outside bounds")
    steps = len(actions) * segment_steps + tail_steps
    if steps > MAX_SHIP_STEPS:
        raise ValueError("ship trajectory exceeds bounded step count")
    if not isinstance(geometry, LocalGeometry):
        raise ValueError("ship geometry is invalid")
    if input_state is not None and not isinstance(input_state, ShipInputState):
        raise ValueError("ship input history is invalid")
    controls = input_state or ShipInputState(initial.held, initial.held)
    _validate_history_delay(controls, parameters.response_latency_seconds)
    return _simulate(
        initial, geometry, parameters, actions, segment_steps, steps, controls,
        command_start_seconds,
    )


def _command_edges(
    controls: ShipInputState, actions: tuple[bool, ...], segment_seconds: float, delay: float,
    command_start_seconds: float,
) -> tuple[tuple[float, bool], ...]:
    pending = [(edge.remaining_seconds, edge.held) for edge in controls.pending]
    commanded = controls.commanded_held
    for index, held in enumerate(actions):
        if held is commanded:
            continue
        effective_at = command_start_seconds + index * segment_seconds + delay
        if pending and abs(effective_at - pending[-1][0]) <= _EPSILON:
            pending.pop()
        else:
            pending.append((effective_at, held))
        commanded = held
    return tuple(pending)


def _simulate(
    initial: ShipState,
    geometry: LocalGeometry,
    parameters: ShipPhysicsParameters,
    actions: tuple[bool, ...],
    segment_steps: int,
    steps: int,
    controls: ShipInputState,
    command_start_seconds: float,
) -> ShipTrajectory:
    dt = parameters.time_step
    edges = _command_edges(
        controls, actions, segment_steps * dt, parameters.response_latency_seconds,
        command_start_seconds,
    )
    held = controls.effective_held
    samples = [initial if initial.held is held else replace(initial, held=held)]
    motion = _Motion(initial.x, initial.y, initial.vx, initial.vy, 0.0)
    early, minimum_clearance = _sweep(motion, 0.0, initial.width, initial.height, geometry)
    if early is not None:
        return ShipTrajectory(tuple(samples), False, early.kind, 0.0, 0.0, early.obstacle_id)
    clock = 0.0
    edge_index = 0
    for tick in range(1, steps + 1):
        end_time = tick * dt
        while True:
            while edge_index < len(edges) and edges[edge_index][0] <= clock + _EPSILON:
                held = edges[edge_index][1]
                edge_index += 1
            if clock >= end_time - _EPSILON:
                break
            next_edge = edges[edge_index][0] if edge_index < len(edges) else inf
            duration = min(end_time, next_edge) - clock
            piece, duration = _motion_piece(motion, held, parameters, duration)
            contact, clearance = _sweep(piece, duration, initial.width, initial.height, geometry)
            if contact is not None:
                hit = piece.after(contact.time)
                samples.append(_sample(initial, hit, held))
                return ShipTrajectory(
                    tuple(samples), False, contact.kind, 0.0,
                    clock + contact.time, contact.obstacle_id,
                )
            minimum_clearance = min(minimum_clearance, clearance)
            motion = piece.after(duration)
            clock += duration
        samples.append(_sample(initial, motion, held))
    return ShipTrajectory(tuple(samples), True, None, minimum_clearance)


def _sample(initial: ShipState, motion: _Motion, held: bool) -> ShipState:
    return ShipState(
        motion.x, motion.y, motion.vx, motion.vy,
        initial.width, initial.height, held, initial.confidence,
    )


def _motion_piece(
    motion: _Motion, held: bool, parameters: ShipPhysicsParameters, duration: float,
) -> tuple[_Motion, float]:
    vy = min(parameters.maximum_up_velocity, max(parameters.maximum_down_velocity, motion.vy))
    acceleration = parameters.held_acceleration if held else parameters.released_acceleration
    limit = parameters.maximum_up_velocity if held else parameters.maximum_down_velocity
    until_limit = (limit - vy) / acceleration
    if until_limit <= _EPSILON:
        return _Motion(motion.x, motion.y, motion.vx, limit, 0.0), duration
    duration = min(duration, until_limit)
    until_apex = -vy / acceleration
    if _EPSILON < until_apex < duration:
        duration = until_apex
    return _Motion(motion.x, motion.y, motion.vx, vy, acceleration), duration


def _x_window(
    x: float, vx: float, lower: float, upper: float, duration: float,
) -> tuple[float, float] | None:
    if vx == 0.0:
        return (0.0, duration) if lower <= x <= upper else None
    enter, leave = (lower - x) / vx, (upper - x) / vx
    if vx < 0.0:
        enter, leave = leave, enter
    first, last = max(0.0, enter), min(duration, leave)
    return (first, max(first, last)) if first <= last + _EPSILON else None


def _y_entry(motion: _Motion, start: float, end: float, bottom: float, top: float) -> float | None:
    first = motion.height_at(start)
    if bottom <= first <= top:
        return start
    last = motion.height_at(end)
    increasing = first < bottom <= last
    if not increasing and not first > top >= last:
        return None
    target = bottom if increasing else top
    for _ in range(32):
        middle = (start + end) * 0.5
        if (motion.height_at(middle) < target) == increasing:
            start = middle
        else:
            end = middle
    return end


def _sweep(
    motion: _Motion, duration: float, width: float, height: float, geometry: LocalGeometry,
) -> tuple[_Contact | None, float]:
    end_x = motion.x + duration * motion.vx
    end_y = motion.height_at(duration)
    left, right = min(motion.x, end_x), max(motion.x, end_x) + width
    bottom, top = min(motion.y, end_y), max(motion.y, end_y) + height
    clearance = 10_000.0
    contacts: list[_Contact] = []
    for floor in geometry.floors:
        interval = _x_window(motion.x, motion.vx, floor.start_x - width, floor.end_x, duration)
        if interval is not None:
            first, last = interval
            minimum_y = min(motion.height_at(first), motion.height_at(last))
            clearance = min(clearance, max(0.0, minimum_y - floor.height))
            contact = _y_entry(motion, first, last, -inf, floor.height)
            if contact is not None:
                contacts.append(_Contact(contact, "floor", floor.obstacle_id))
    for solid in geometry.solids:
        box = solid.bounds
        x_distance = max(left - box.right, box.x - right, 0.0)
        y_distance = max(bottom - box.top, box.y - top, 0.0)
        clearance = min(clearance, hypot(x_distance, y_distance))
        if not x_distance and not y_distance:
            interval = _x_window(motion.x, motion.vx, box.x - width, box.right, duration)
            if interval is not None:
                first, last = interval
                contact = _y_entry(motion, first, last, box.y - height, box.top)
                if contact is not None:
                    contacts.append(_Contact(contact, "solid", solid.obstacle_id))
    for spike in geometry.spikes:
        x_distance = max(left - (spike.x + spike.width), spike.x - right, 0.0)
        y_distance = max(bottom - (spike.base_y + spike.height), spike.base_y - top, 0.0)
        clearance = min(clearance, hypot(x_distance, y_distance))
        if not x_distance and not y_distance:
            contact = _spike_entry(spike, motion, duration, width, height)
            if contact is not None:
                contacts.append(_Contact(contact, "spike", spike.obstacle_id))
    death = _y_entry(motion, 0.0, duration, -inf, geometry.death_y)
    if death is not None:
        contacts.append(_Contact(death, "floor", "death-boundary"))
    if contacts:
        return min(contacts, key=lambda hit: hit.time), 0.0
    return None, clearance


def _spike_entry(
    spike: Spike, motion: _Motion, duration: float, width: float, height: float, depth: int = 0,
) -> float | None:
    # The vertical sag of constant-acceleration motion from its chord is
    # bounded by |a| * dt² / 8. Refine only possible intersections.
    sag = abs(motion.acceleration) * duration * duration / 8.0
    end = motion.after(duration)
    first = AABB(motion.x, motion.y - sag, width, height + 2.0 * sag)
    last = AABB(end.x, end.y - sag, width, height + 2.0 * sag)
    fraction = swept_spike_collision_time(spike, first, last)
    if fraction is None:
        return None
    if depth == 8 or sag <= 1e-6:
        return duration * fraction
    half = duration * 0.5
    entry = _spike_entry(spike, motion, half, width, height, depth + 1)
    if entry is not None:
        return entry
    entry = _spike_entry(spike, motion.after(half), half, width, height, depth + 1)
    return None if entry is None else half + entry
