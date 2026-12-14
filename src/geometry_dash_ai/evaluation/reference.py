"""Independent synthetic truth for mechanics, contacts, and route certification."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, hypot, inf, isfinite, sqrt

from geometry_dash_ai.simulation.models import (
    Action,
    Collision,
    GameMode,
    Level,
    PlayerState,
    SimulationConfig,
    SimulationStatus,
    StepResult,
)

_EPSILON = 1e-9
_MAX_ROUTE_STATES = 16
_MAX_TICKS = 600


@dataclass(frozen=True, slots=True)
class ReferenceLanding:
    surface_id: str
    x: float
    y: float
    margin: float
    time_seconds: float


@dataclass(frozen=True, slots=True)
class _Axis:
    x: float
    y: float
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class _Shape:
    kind: str
    index: int
    left: float
    right: float
    bottom: float
    top: float
    axes: tuple[_Axis, ...]


@dataclass(frozen=True, slots=True)
class _Motion:
    y: float
    vy: float
    acceleration: float

    def position(self, time: float) -> float:
        return self.y + time * (self.vy + 0.5 * self.acceleration * time)


@dataclass(frozen=True, slots=True)
class _Contact:
    time: float
    kind: str
    shape: _Shape | None = None
    landing: bool = False


def _sweep_window(
    value: float, velocity: float, acceleration: float, lower: float, upper: float,
    start: float, end: float,
) -> tuple[tuple[float, float], ...]:
    """Times when a scalar quadratic lies inside the closed interval."""
    if abs(acceleration) <= _EPSILON:
        if abs(velocity) <= _EPSILON:
            return ((start, end),) if lower - _EPSILON <= value <= upper + _EPSILON else ()
        first, last = sorted(((lower - value) / velocity, (upper - value) / velocity))
        left, right = max(start, first), min(end, last)
        return ((left, max(left, right)),) if left <= right + _EPSILON else ()
    turn = -velocity / acceleration
    points = [start, end]
    if start < turn < end:
        points.append(turn)
    for bound in (lower, upper):
        if not isfinite(bound):
            continue
        discriminant = velocity * velocity - 2.0 * acceleration * (value - bound)
        if discriminant < -_EPSILON:
            continue
        root = sqrt(max(0.0, discriminant))
        # Use the lower-cancellation root and the product-of-roots relation.
        stable = -velocity - root if velocity >= 0 else -velocity + root
        roots = (stable / acceleration, 2.0 * (value - bound) / stable) if stable else (turn,)
        points.extend(time for time in roots if start < time < end)
    points.sort()
    intervals = []
    for left, right in zip(points, points[1:], strict=False):
        middle = (left + right) / 2.0
        position = value + middle * (velocity + 0.5 * acceleration * middle)
        if lower - _EPSILON <= position <= upper + _EPSILON:
            intervals.append((left, right))
    if intervals:
        return tuple(intervals)
    # A tangent may make contact at only one instant.
    return tuple(
        (point, point)
        for point in points
        if lower - _EPSILON
        <= value + point * (velocity + 0.5 * acceleration * point)
        <= upper + _EPSILON
    )


def _axis(
    nx: float, ny: float, vertices: tuple[tuple[float, float], ...], width: float, height: float,
) -> _Axis:
    projections = [nx * x + ny * y for x, y in vertices]
    return _Axis(
        nx,
        ny,
        min(projections) - max(0.0, nx * width) - max(0.0, ny * height),
        max(projections) - min(0.0, nx * width) - min(0.0, ny * height),
    )


def _shapes(level: Level, config: SimulationConfig) -> tuple[_Shape, ...]:
    floors = tuple(
        _Shape("floor", index, part.start_x, part.end_x, -inf, part.height, ())
        for index, part in enumerate(level.floor)
    )
    blocks = tuple(
        _Shape(
            "block", index, block.bounds.x, block.bounds.right,
            block.bounds.y, block.bounds.top, (),
        )
        for index, block in enumerate(level.blocks)
    )
    spikes = []
    for index, spike in enumerate(level.spikes):
        peak_x = spike.x + spike.width / 2.0
        peak_y = spike.base_y + spike.height
        vertices = (
            (spike.x, spike.base_y), (spike.x + spike.width, spike.base_y), (peak_x, peak_y),
        )
        slope = spike.height / (spike.width / 2.0)
        spikes.append(_Shape(
            "spike", index, spike.x, spike.x + spike.width, spike.base_y, peak_y,
            tuple(
                _axis(nx, 1.0, vertices, config.player_width, config.player_height)
                for nx in (-slope, slope)
            ),
        ))
    return (*floors, *blocks, *spikes)


class ReferenceSimulator:
    """Analytical motion and independent swept separating-axis collision checks.

    Substeps bound the distance between clearance observations. Collisions are solved
    continuously, with an optional second partition to confirm numerical boundaries.
    """

    def __init__(
        self,
        level: Level,
        config: SimulationConfig | None = None,
        initial_state: PlayerState | None = None,
        *,
        substeps: int = 8,
        ship_response_ticks: int = 0,
        measure_clearance: bool = True,
    ) -> None:
        self.level = level
        self.config = config or SimulationConfig()
        self._initial_state = replace(initial_state) if initial_state else PlayerState()
        self._validate_reference_settings(substeps, ship_response_ticks)
        self.substeps = substeps
        self._ship_response_ticks = ship_response_ticks
        self._measure_clearance = measure_clearance
        self._shapes = _shapes(level, self.config)
        self._supports = tuple(sorted(
            (shape for shape in self._shapes if shape.kind != "spike"),
            key=lambda shape: shape.left,
        ))
        self.reset()

    @staticmethod
    def _validate_reference_settings(substeps: int, ship_response_ticks: int) -> None:
        if type(substeps) is not int or not 1 <= substeps <= 16:
            raise ValueError("reference substeps must be within 1..16")
        if type(ship_response_ticks) is not int or not 0 <= ship_response_ticks <= 15:
            raise ValueError("ship response delay must be within 0..15 ticks")

    def reset(self) -> StepResult:
        self.state = replace(self._initial_state, vx=self.config.horizontal_speed)
        self.status = SimulationStatus.RUNNING
        self.elapsed_seconds = 0.0
        self.landing: ReferenceLanding | None = None
        self.clearance: float | None = None
        self._commanded_held = self.state.input_held
        self._pending_controls = (self.state.input_held,) * self._ship_response_ticks
        self._collision: Collision | None = None
        self._next_portal = sum(portal.x < self.state.x for portal in self.level.portals)
        return self._result(())

    def fork(
        self, *, substeps: int | None = None, measure_clearance: bool | None = None,
    ) -> ReferenceSimulator:
        """Copy live state while sharing immutable geometry and configuration."""
        branch = object.__new__(ReferenceSimulator)
        branch.__dict__.update(self.__dict__)
        branch.state = replace(self.state)
        if substeps is not None:
            self._validate_reference_settings(substeps, self._ship_response_ticks)
            branch.substeps = substeps
        if measure_clearance is not None:
            branch._measure_clearance = measure_clearance
        return branch

    def step(self, action: Action = Action.RELEASE) -> StepResult:
        transitions = self._step(action)
        return self._result(transitions)

    def _step(self, action: Action) -> tuple[GameMode, ...]:
        if self.status is not SimulationStatus.RUNNING:
            raise RuntimeError("reset the reference before stepping a terminal state")
        if not isinstance(action, Action):
            raise ValueError("invalid reference action")
        self.landing = None
        self.clearance = None
        state = self.state
        if action is not Action.NONE:
            self._commanded_held = action in (Action.HOLD, Action.PRESS)
        held = self._commanded_held
        if state.mode is GameMode.SHIP and self._pending_controls:
            held, *pending = (*self._pending_controls, held)
            self._pending_controls = tuple(pending)
        state.input_held = held
        if state.mode is GameMode.CUBE and state.grounded and held:
            state.vy = self.config.cube_jump_velocity
            state.grounded = False
        transitions: list[GameMode] = []
        partitions = 2 if self.substeps == 16 else 1
        for _ in range(partitions):
            self._advance(self.config.step_seconds / partitions, transitions)
            if self.status is not SimulationStatus.RUNNING:
                break
        return tuple(transitions)

    def _advance(self, remaining: float, transitions: list[GameMode]) -> None:
        state = self.state
        speed = self.config.horizontal_speed
        while remaining > _EPSILON and self.status is SimulationStatus.RUNNING:
            portal = (
                self.level.portals[self._next_portal]
                if self._next_portal < len(self.level.portals) else None
            )
            to_portal = inf if portal is None else max(0.0, (portal.x - state.x) / speed)
            to_finish = max(0.0, (self.level.length - state.x) / speed)
            duration = min(remaining, to_portal, to_finish)
            was_grounded = state.grounded
            if was_grounded:
                duration = min(duration, self._support_time())
                if duration <= _EPSILON < min(to_portal, to_finish):
                    state.grounded = False
                    continue
            motion, duration = self._motion(duration)
            contact = self._first_contact(motion, duration)
            advanced = contact.time if contact else duration
            start_x = state.x
            state.x += speed * advanced
            state.y = motion.position(advanced)
            state.vy = motion.vy + motion.acceleration * advanced
            self.elapsed_seconds += advanced
            remaining -= advanced
            if contact and not contact.landing:
                self.status = SimulationStatus.DEAD
                self._collision = Collision(
                    contact.kind, contact.shape.index if contact.shape else None,
                )
                self.clearance = 0.0
                return
            if self._measure_clearance:
                divisions = max(1, ceil(advanced * self.substeps / self.config.step_seconds))
                for sample in range(1, divisions + 1):
                    time = sample * advanced / divisions
                    self._sample_clearance(start_x + speed * time, motion.position(time))
            if contact:
                assert contact.shape is not None
                self._land(contact.shape)
            if portal is not None and advanced >= to_portal - _EPSILON:
                self._next_portal += 1
                self._transition(portal.mode)
                transitions.append(portal.mode)
                if self._measure_clearance:
                    self._sample_clearance(state.x, state.y)
                overlap = self._first_contact(self._motion(0.0)[0], 0.0)
                if overlap and not overlap.landing:
                    self.status = SimulationStatus.DEAD
                    self._collision = Collision(
                        overlap.kind, overlap.shape.index if overlap.shape else None,
                    )
                    self.clearance = 0.0
                    return
            elif advanced >= to_finish - _EPSILON:
                self.status = SimulationStatus.COMPLETE
            elif was_grounded and self._support_time() <= _EPSILON:
                state.grounded = False

    def _motion(self, duration: float) -> tuple[_Motion, float]:
        state = self.state
        config = self.config
        if state.grounded:
            return _Motion(state.y, 0.0, 0.0), duration
        if state.mode is GameMode.CUBE:
            return _Motion(state.y, state.vy, config.cube_gravity), duration
        if state.input_held:
            acceleration, limit = config.ship_up_acceleration, config.ship_max_up_velocity
        else:
            acceleration, limit = config.ship_down_acceleration, config.ship_max_down_velocity
        vy = min(config.ship_max_up_velocity, max(config.ship_max_down_velocity, state.vy))
        to_limit = (limit - vy) / acceleration
        if to_limit <= _EPSILON:
            return _Motion(state.y, limit, 0.0), duration
        return _Motion(state.y, vy, acceleration), min(duration, to_limit)

    def _support_time(self) -> float:
        state = self.state
        edge = state.x
        width = self.config.player_width
        for shape in self._supports:
            if (
                abs(shape.top - state.y) <= _EPSILON
                and shape.left < edge + width
                and shape.right > edge
            ):
                edge = shape.right
        return (edge - state.x) / self.config.horizontal_speed

    def _first_contact(self, motion: _Motion, duration: float) -> _Contact | None:
        state, config = self.state, self.config
        result: _Contact | None = None
        for kind, lower, upper in (
            ("ceiling", self.level.ceiling_y - config.player_height, inf),
            ("gap", -inf, -2.0 * config.player_height),
        ):
            windows = _sweep_window(
                motion.y, motion.vy, motion.acceleration, lower, upper, 0.0, duration,
            )
            if windows and (result is None or windows[0][0] < result.time):
                result = _Contact(windows[0][0], kind)
        for shape in self._shapes:
            if state.x > shape.right or (
                state.x + config.player_width + config.horizontal_speed * duration < shape.left
            ):
                continue
            if state.grounded and shape.kind != "spike" and abs(state.y - shape.top) <= _EPSILON:
                continue
            contact = self._shape_contact(shape, motion, duration)
            if contact and (
                result is None or (contact.time, contact.landing) < (result.time, result.landing)
            ):
                result = contact
        return result

    def _shape_contact(
        self, shape: _Shape, motion: _Motion, duration: float,
    ) -> _Contact | None:
        state, config = self.state, self.config
        speed = config.horizontal_speed
        start = max(0.0, (shape.left - config.player_width - state.x) / speed)
        end = min(duration, (shape.right - state.x) / speed)
        if end < start:
            return None
        # A cube already walking off the trailing edge does not re-land at t=0.
        if shape.kind != "spike" and shape.right <= state.x + _EPSILON:
            return None
        windows = _sweep_window(
            motion.y, motion.vy, motion.acceleration,
            shape.bottom - config.player_height, shape.top, start, end,
        )
        for axis in shape.axes:
            windows = tuple(
                overlap
                for first, last in windows
                for overlap in _sweep_window(
                    axis.x * state.x + axis.y * motion.y,
                    axis.x * speed + axis.y * motion.vy,
                    axis.y * motion.acceleration,
                    axis.lower, axis.upper,
                    first, last,
                )
            )
        for first, last in windows:
            if shape.kind == "spike" or state.mode is GameMode.SHIP:
                return _Contact(first, shape.kind, shape)
            vy = motion.vy + motion.acceleration * first
            y = motion.position(first)
            if y >= shape.top - _EPSILON:
                if vy <= _EPSILON:
                    return _Contact(first, shape.kind, shape, landing=True)
                # Ignore the single boundary instant when taking off from this surface.
                if last - first <= _EPSILON:
                    continue
            return _Contact(first, shape.kind, shape)
        return None

    def _land(self, shape: _Shape) -> None:
        state = self.state
        state.y, state.vy, state.grounded = shape.top, 0.0, True
        self.landing = ReferenceLanding(
            f"{shape.kind}-{shape.index}",
            state.x + self.config.player_width / 2.0,
            state.y,
            min(state.x - shape.left, shape.right - state.x - self.config.player_width),
            self.elapsed_seconds,
        )

    def _transition(self, mode: GameMode) -> None:
        state = self.state
        state.mode, state.grounded, state.vy, state.input_held = mode, False, 0.0, False
        if mode is GameMode.SHIP:
            state.y = max(state.y, self.config.player_height * 3.0)
        self._commanded_held = False
        self._pending_controls = (False,) * self._ship_response_ticks

    def _sample_clearance(self, x: float, y: float) -> None:
        state, config = self.state, self.config
        right = x + config.player_width
        top = y + config.player_height
        clearance = max(0.0, self.level.ceiling_y - top)
        for shape in self._shapes:
            dx = max(0.0, shape.left - right, x - shape.right)
            if dx >= clearance:
                continue
            if shape.kind == "floor":
                if state.mode is GameMode.SHIP and dx == 0.0:
                    clearance = min(clearance, max(0.0, y - shape.top))
            elif (
                shape.kind == "block" and state.mode is GameMode.CUBE
                and abs(y - shape.top) <= _EPSILON and dx == 0.0
            ):
                continue
            else:
                dy = max(0.0, shape.bottom - top, y - shape.top)
                distance = hypot(dx, dy)
                if shape.kind == "spike" and distance < clearance:
                    distance = _triangle_clearance(shape, x, y, right, top)
                clearance = min(clearance, distance)
        self.clearance = min(clearance, self.clearance) if self.clearance is not None else clearance

    def _result(self, transitions: tuple[GameMode, ...]) -> StepResult:
        return StepResult(
            replace(self.state),
            self.status,
            self.elapsed_seconds,
            max(0.0, self.state.x - self.config.player_screen_x),
            self._collision,
            transitions,
        )


def _triangle_clearance(shape: _Shape, x: float, y: float, right: float, top: float) -> float:
    triangle = (
        (shape.left, shape.bottom), (shape.right, shape.bottom),
        ((shape.left + shape.right) / 2.0, shape.top),
    )
    clearance = min(
        hypot(max(x - vx, vx - right, 0.0), max(y - vy, vy - top, 0.0))
        for vx, vy in triangle
    )
    for corner_x, corner_y in ((x, y), (right, y), (x, top), (right, top)):
        for (ax, ay), (bx, by) in zip(triangle, (*triangle[1:], triangle[0]), strict=True):
            dx, dy = bx - ax, by - ay
            fraction = ((corner_x - ax) * dx + (corner_y - ay) * dy) / (dx * dx + dy * dy)
            fraction = min(1.0, max(0.0, fraction))
            clearance = min(clearance, hypot(corner_x - ax - fraction * dx,
                                             corner_y - ay - fraction * dy))
    return clearance


def has_surviving_route(
    level: Level,
    config: SimulationConfig,
    initial_state: PlayerState,
    *,
    max_ticks: int = _MAX_TICKS,
) -> bool:
    """Find a bounded reference witness. Exhaustion is inconclusive."""
    if type(max_ticks) is not int or not 1 <= max_ticks <= _MAX_TICKS:
        raise ValueError("reference route limit must be within 1..600 ticks")
    initial = ReferenceSimulator(
        level, config, initial_state, substeps=1, measure_clearance=False,
    )
    ticks = min(max_ticks, ceil((level.length - initial_state.x) /
                                (config.horizontal_speed * config.step_seconds)) + 1)
    states: list[tuple[ReferenceSimulator, _Route | None]] = [(initial, None)]
    for tick in range(ticks):
        next_states: dict[
            tuple[int, int, bool, bool, GameMode], tuple[ReferenceSimulator, _Route | None]
        ] = {}
        for reference, route in states:
            for action in _route_actions(reference, tick):
                branch = reference.fork()
                branch._step(action)
                if branch.status is SimulationStatus.COMPLETE:
                    if _confirms_route(initial, _Route(action, route)):
                        return True
                    continue
                if branch.status is SimulationStatus.DEAD:
                    continue
                state = branch.state
                key = (
                    round(state.y / 3.0), round(state.vy / 24.0),
                    state.grounded, state.input_held, state.mode,
                )
                if key not in next_states:
                    next_states[key] = branch, _Route(action, route)
        if not next_states:
            return False
        # Keep geometrically diverse ship states. Keep grounded cube paths alongside
        # airborne paths so one advancing jump does not erase other takeoff windows.
        states = sorted(
            next_states.values(), key=lambda item: _route_priority(item[0]),
        )[:_MAX_ROUTE_STATES]
    return False


@dataclass(frozen=True, slots=True)
class _Route:
    action: Action
    previous: _Route | None


def _confirms_route(initial: ReferenceSimulator, final: _Route) -> bool:
    actions = []
    node: _Route | None = final
    while node is not None:
        actions.append(node.action)
        node = node.previous
    reference = initial.fork(substeps=16)
    for action in reversed(actions):
        reference._step(action)
        if reference.status is not SimulationStatus.RUNNING:
            break
    return reference.status is SimulationStatus.COMPLETE


def _route_actions(reference: ReferenceSimulator, tick: int) -> tuple[Action, ...]:
    state = reference.state
    if state.mode is GameMode.SHIP:
        if tick % 3 == 0:
            return Action.RELEASE, Action.HOLD
        return (Action.HOLD if state.input_held else Action.RELEASE,)
    if not state.grounded:
        return (Action.RELEASE,)
    ahead = state.x + reference.config.player_width
    supports = reference._support_time() * reference.config.horizontal_speed
    options = (Action.RELEASE, Action.PRESS)
    if supports <= 120.0 and state.x + supports < reference.level.length - _EPSILON:
        return options
    for shape in reference._shapes:
        if (
            shape.kind != "floor" and shape.top > state.y
            and shape.bottom < state.y + reference.config.player_height
            and state.x < shape.right and shape.left - ahead < 130.0
        ):
            return options
    return (Action.RELEASE,)


def _route_priority(reference: ReferenceSimulator) -> tuple[float, float]:
    state = reference.state
    if state.mode is GameMode.CUBE:
        return float(not state.grounded), abs(state.vy)
    floor, ceiling = 0.0, reference.level.ceiling_y
    probe = state.x + reference.config.horizontal_speed * 0.13
    for shape in reference._shapes:
        if shape.left < probe + reference.config.player_width and shape.right > probe:
            if shape.kind == "floor" or (shape.kind == "block" and shape.bottom <= 0):
                floor = max(floor, shape.top)
            elif shape.kind == "block":
                ceiling = min(ceiling, shape.bottom)
    center = (floor + ceiling - reference.config.player_height) / 2.0
    projected = state.y + 0.17 * state.vy
    return abs(projected - center), abs(state.vy)
