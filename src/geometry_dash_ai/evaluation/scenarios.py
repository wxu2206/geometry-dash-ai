"""Bounded, versioned mechanics scenarios with independently checked routes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from itertools import pairwise
from math import isfinite, sqrt
from random import Random

from geometry_dash_ai.simulation.models import (
    Block,
    FloorSegment,
    GameMode,
    Level,
    ModePortal,
    PlayerState,
    Rect,
    SimulationConfig,
    Spike,
)

GENERATOR_VERSION = "v1"
MAX_SEED = 2**32 - 1
MAX_CASE_INDEX = 32_767
MAX_GENERATION_ATTEMPTS = 8
_PLAYER_SIZE = 24.0


class ScenarioGroup(StrEnum):
    CUBE = "cube"
    SHIP = "ship"
    TRANSITION = "transition"
    ALL = "all"


class ScenarioSplit(StrEnum):
    DEVELOPMENT = "development"
    VALIDATION = "validation"
    HOLDOUT = "holdout"


class Difficulty(StrEnum):
    VERY_EASY = "very-easy"
    EASY = "easy"
    MODERATE = "moderate"
    DIFFICULT = "difficult"
    VERY_DIFFICULT = "very-difficult"
    POTENTIALLY_IMPOSSIBLE = "potentially-impossible"

    @property
    def rank(self) -> int:
        return tuple(Difficulty).index(self)


class VisualProfile(StrEnum):
    PLAIN = "plain"
    LOW_CONTRAST = "low-contrast"
    OCCLUSION = "occlusion"
    DECOY = "decoy"


class ScenarioCategory(StrEnum):
    FLAT = "flat"
    SINGLE_SPIKE = "single-spike"
    MULTIPLE_SPIKES = "multiple-spikes"
    CLOSE_SPIKES = "close-spikes"
    WIDE_SPIKES = "wide-spikes"
    SPIKE_CLUSTER = "spike-cluster"
    SHORT_GAP = "short-gap"
    LONG_GAP = "long-gap"
    SPIKE_BEFORE_GAP = "spike-before-gap"
    SPIKE_AFTER_GAP = "spike-after-gap"
    ELEVATED_PLATFORM = "elevated-platform"
    NARROW_PLATFORM = "narrow-platform"
    PLATFORM_OBSTACLE = "platform-obstacle"
    OVERHEAD = "overhead"
    MIXED = "mixed"
    BLOCKED_CUBE = "blocked-cube"
    WIDE_CORRIDOR = "wide-corridor"
    NARROW_CORRIDOR = "narrow-corridor"
    NARROWING_CORRIDOR = "narrowing-corridor"
    WIDENING_CORRIDOR = "widening-corridor"
    ALTERNATING_OBSTACLES = "alternating-obstacles"
    VERTICAL_SHIFT = "vertical-shift"
    LONG_FLIGHT = "long-flight"
    TIGHT_CLEARANCE = "tight-clearance"
    CONSECUTIVE_OBSTACLES = "consecutive-obstacles"
    BLOCKED_SHIP = "blocked-ship"
    CUBE_TO_SHIP = "cube-to-ship"
    SHIP_TO_CUBE = "ship-to-cube"
    ROUND_TRIP = "round-trip"
    TRANSITION_OBSTACLE = "transition-obstacle"
    TRANSITION_OCCLUSION = "transition-occlusion"
    TRANSITION_DECOY = "transition-decoy"
    RAPID_TRANSITIONS = "rapid-transitions"

    @property
    def group(self) -> ScenarioGroup:
        return _CATEGORY_GROUPS[self]


_CATEGORIES = tuple(ScenarioCategory)
_FIRST_SHIP_CATEGORY = _CATEGORIES.index(ScenarioCategory.WIDE_CORRIDOR)
_FIRST_TRANSITION_CATEGORY = _CATEGORIES.index(ScenarioCategory.CUBE_TO_SHIP)
_CATEGORY_GROUPS = {
    **dict.fromkeys(_CATEGORIES[:_FIRST_SHIP_CATEGORY], ScenarioGroup.CUBE),
    **dict.fromkeys(
        _CATEGORIES[_FIRST_SHIP_CATEGORY:_FIRST_TRANSITION_CATEGORY], ScenarioGroup.SHIP
    ),
    **dict.fromkeys(_CATEGORIES[_FIRST_TRANSITION_CATEGORY:], ScenarioGroup.TRANSITION),
}


class ScenarioUnavailable(ValueError):
    """The bounded generator could not certify a normal case for this identifier."""


@dataclass(frozen=True, slots=True)
class DifficultyFactors:
    reaction_seconds: float | None = None
    timing_window_seconds: float | None = None
    landing_margin: float | None = None
    corridor_slack: float | None = None
    forward_speed: float = 180.0
    geometry_uncertainty: float = 0.0

    def __post_init__(self) -> None:
        for value in (
            self.reaction_seconds,
            self.timing_window_seconds,
            self.landing_margin,
            self.corridor_slack,
            self.forward_speed,
            self.geometry_uncertainty,
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError("difficulty factors must be finite measurements")
        if not 0.0 < self.forward_speed <= 500.0 or not 0.0 <= self.geometry_uncertainty <= 1.0:
            raise ValueError("difficulty speed or uncertainty is outside bounds")


@dataclass(frozen=True, slots=True)
class ScenarioStart:
    x: float
    y: float
    vx: float
    vy: float
    mode: GameMode

    def player_state(self) -> PlayerState:
        return PlayerState(
            x=self.x,
            y=self.y,
            vx=self.vx,
            vy=self.vy,
            mode=self.mode,
            grounded=self.mode is GameMode.CUBE,
        )


@dataclass(frozen=True, slots=True)
class EvaluationScenario:
    case_id: str
    seed: int
    case_seed: int
    split: ScenarioSplit
    category: ScenarioCategory
    level: Level
    start: ScenarioStart
    config: SimulationConfig
    difficulty: Difficulty
    difficulty_factors: DifficultyFactors
    visual_profile: VisualProfile
    geometry_uncertainty: float
    transitions: tuple[GameMode, ...]
    gap_intervals: tuple[tuple[float, float], ...]
    proven_impossible: bool

    @property
    def initial_state(self) -> PlayerState:
        return self.start.player_state()


def categories_for_group(group: ScenarioGroup | str) -> tuple[ScenarioCategory, ...]:
    selected = ScenarioGroup(group)
    return tuple(
        category for category in ScenarioCategory if selected in (ScenarioGroup.ALL, category.group)
    )


def classify_difficulty(
    factors: DifficultyFactors, *, proven_impossible: bool = False
) -> Difficulty:
    """Rate the most restrictive measured factor on an internal six-band scale."""
    if proven_impossible:
        return Difficulty.POTENTIALLY_IMPOSSIBLE
    thresholds = (
        (factors.reaction_seconds, 0.75, 0.60),
        (factors.timing_window_seconds, 0.45, 0.43),
        (factors.landing_margin, 24.0, 26.0),
        (factors.corridor_slack, 96.0, 90.0),
    )
    restrictions = [
        (comfortable - actual) / range_width
        for actual, comfortable, range_width in thresholds
        if actual is not None
    ]
    score = max(0.0, factors.geometry_uncertainty * 1.5, *restrictions)
    score += max(0.0, factors.forward_speed - 180.0) / 300.0
    return tuple(Difficulty)[sum(score >= boundary for boundary in (0.15, 0.35, 0.55, 0.75))]


def generate_scenario(
    seed: int,
    split: ScenarioSplit | str,
    category: ScenarioCategory | str,
    index: int,
) -> EvaluationScenario:
    """Return the same certified case for a version, seed, split, type, and index."""
    from geometry_dash_ai.evaluation.reference import has_surviving_route

    resolved_split = ScenarioSplit(split)
    resolved_category = ScenarioCategory(category)
    payload, case_seed = _case_identity(seed, resolved_split, resolved_category, index)
    return _generate(
        payload, seed, case_seed, resolved_split, resolved_category, has_surviving_route
    )


def replay_scenario(case_id: str) -> EvaluationScenario:
    """Validate a printed identifier before regenerating its bounded scenario."""
    if not isinstance(case_id, str) or not 1 <= len(case_id) <= 96:
        raise ValueError("invalid scenario identifier")
    try:
        version, split, root, category, index, attempt_text, _ = case_id.split(".")
        seed = int(root, 16)
        case_index = int(index)
        attempt = int(attempt_text)
        resolved_split = ScenarioSplit(split)
        resolved_category = ScenarioCategory(category)
        payload, case_seed = _case_identity(seed, resolved_split, resolved_category, case_index)
        if (
            version != GENERATOR_VERSION
            or not 0 <= attempt < MAX_GENERATION_ATTEMPTS
            or _draft_id(payload, attempt) != case_id
        ):
            raise ValueError
    except ValueError:
        raise ValueError("invalid or unsupported scenario identifier") from None
    return _generate(payload, seed, case_seed, resolved_split, resolved_category, None, attempt)


def _case_identity(
    seed: int, split: ScenarioSplit, category: ScenarioCategory, index: int
) -> tuple[str, int]:
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"scenario seed must be in [0, {MAX_SEED}]")
    if type(index) is not int or not 0 <= index <= MAX_CASE_INDEX:
        raise ValueError(f"scenario index must be in [0, {MAX_CASE_INDEX}]")
    payload = f"{GENERATOR_VERSION}.{split}.{seed:08x}.{category}.{index:05d}"
    digest = sha256(payload.encode("ascii")).digest()
    split_namespace = tuple(ScenarioSplit).index(split)
    case_seed = (split_namespace << 51) | (int.from_bytes(digest[:8]) & (2**51 - 1))
    return payload, case_seed


def _draft_id(payload: str, attempt: int) -> str:
    draft = f"{payload}.{attempt}"
    return f"{draft}.{sha256(draft.encode('ascii')).hexdigest()[:12]}"


def _generate(
    payload: str,
    seed: int,
    case_seed: int,
    split: ScenarioSplit,
    category: ScenarioCategory,
    passes_reference: Callable[[Level, SimulationConfig, PlayerState], bool] | None,
    replay_attempt: int | None = None,
) -> EvaluationScenario:
    random = Random(case_seed)
    for attempt in range(MAX_GENERATION_ATTEMPTS):
        config = SimulationConfig(horizontal_speed=_sample(random, 150, 210))
        start_x = _sample(random, 48, 72)
        feature_x = start_x + _PLAYER_SIZE + _sample(random, 92, 148)
        if category.group is ScenarioGroup.CUBE:
            level = _cube_level(category, random, feature_x)
            start = ScenarioStart(start_x, 0.0, config.horizontal_speed, 0.0, GameMode.CUBE)
        elif category.group is ScenarioGroup.SHIP:
            level, ship_y = _ship_level(category, random, feature_x)
            start = ScenarioStart(
                start_x, ship_y, config.horizontal_speed, _sample(random, -18, 18), GameMode.SHIP
            )
        else:
            level = _transition_level(category, random, feature_x)
            if category is ScenarioCategory.SHIP_TO_CUBE:
                start = ScenarioStart(
                    start_x, 72.0, config.horizontal_speed, _sample(random, -10, 10), GameMode.SHIP
                )
            else:
                start = ScenarioStart(start_x, 0.0, config.horizontal_speed, 0.0, GameMode.CUBE)
        _validate_level(level, start)
        impossible = category in (ScenarioCategory.BLOCKED_CUBE, ScenarioCategory.BLOCKED_SHIP)
        if impossible and not _has_blocking_wall(level):
            raise ValueError("blocked fixture has no floor-to-ceiling barrier")
        if replay_attempt is not None and replay_attempt != attempt:
            continue
        if (
            not impossible
            and passes_reference is not None
            and not passes_reference(level, config, start.player_state())
        ):
            continue
        visual_profile = VisualProfile.PLAIN
        if category is ScenarioCategory.TRANSITION_OCCLUSION:
            visual_profile = VisualProfile.OCCLUSION
        elif category is ScenarioCategory.TRANSITION_DECOY:
            visual_profile = VisualProfile.DECOY
        elif random.random() < 0.25:
            visual_profile = VisualProfile.LOW_CONTRAST
        uncertainty = (
            _sample(random, 0.06, 0.40) if visual_profile is not VisualProfile.PLAIN else 0.0
        )
        gaps = _gap_intervals(level)
        factors = _difficulty_factors(level, start, config, uncertainty, gaps)
        return EvaluationScenario(
            _draft_id(payload, attempt),
            seed,
            case_seed,
            split,
            category,
            level,
            start,
            config,
            classify_difficulty(factors, proven_impossible=impossible),
            factors,
            visual_profile,
            uncertainty,
            tuple(portal.mode for portal in level.portals),
            gaps,
            impossible,
        )
    raise ScenarioUnavailable(
        f"no route certified in {MAX_GENERATION_ATTEMPTS} drafts for {payload}"
    )


def _sample(random: Random, low: float, high: float) -> float:
    # Use Random.random directly so generated values don't depend on helper algorithms.
    return round(low + (high - low) * random.random(), 6)


def _cube_level(category: ScenarioCategory, random: Random, x: float) -> Level:
    end_padding = _sample(random, 96, 140)
    ceiling = _sample(random, 160, 176)
    length = max(240.0, x + end_padding)
    floor: tuple[FloorSegment, ...] = (FloorSegment(0.0, length),)
    spikes: tuple[Spike, ...] = ()
    blocks: tuple[Block, ...] = ()
    if category in _SPIKE_LAYOUTS:
        count, minimum_spacing, maximum_spacing = _SPIKE_LAYOUTS[category]
        spikes = _spike_row(random, x, count, minimum_spacing, maximum_spacing)
        if category is ScenarioCategory.MULTIPLE_SPIKES:
            next_x = spikes[-1].bounds.right + _sample(random, 84, 103)
            spikes += _spike_row(random, next_x, 1, 0.0, 0.0)
        length = spikes[-1].bounds.right + end_padding
        floor = (FloorSegment(0.0, length),)
    elif category in _GAP_WIDTHS:
        minimum_width, maximum_width = _GAP_WIDTHS[category]
        end_gap = x + _sample(random, minimum_width, maximum_width)
        length = end_gap + end_padding
        if category is ScenarioCategory.SPIKE_BEFORE_GAP:
            start = x - _sample(random, 29, 41)
            spikes = _spike_row(random, start, 1, 0.0, 0.0)
        elif category is ScenarioCategory.SPIKE_AFTER_GAP:
            spikes = _spike_row(random, end_gap + _sample(random, 10, 20), 1, 0.0, 0.0)
        elif category is ScenarioCategory.MIXED:
            spikes = _spike_row(random, end_gap + _sample(random, 118, 141), 2, 9.0, 20.0)
            length = spikes[-1].bounds.right + end_padding
            blocks = (_block(x - 80.0, 57.0, 27.0, 20.0),)
        floor = (FloorSegment(0.0, x), FloorSegment(end_gap, length))
    elif category is ScenarioCategory.NARROW_PLATFORM:
        width = _sample(random, 33, 44)
        height = _sample(random, 28, 43)
        platform_x = x + _sample(random, 63, 74)
        after = platform_x + width + _sample(random, 82, 102)
        length = after + end_padding
        floor = (FloorSegment(0.0, x), FloorSegment(after, length))
        blocks = (_block(platform_x, 0.0, width, height),)
    elif category in (ScenarioCategory.ELEVATED_PLATFORM, ScenarioCategory.PLATFORM_OBSTACLE):
        width = _sample(random, 60, 126)
        height = _sample(random, 30, 54)
        end = x + width
        blocks = (_block(x, 0.0, width, height),)
        if category is ScenarioCategory.PLATFORM_OBSTACLE:
            spikes = _spike_row(random, end + _sample(random, 48, 64), 1, 0.0, 0.0)
            end = spikes[-1].bounds.right
        length = end + end_padding
        floor = (FloorSegment(0.0, length),)
    elif category is ScenarioCategory.OVERHEAD:
        blocks = (_block(x, _sample(random, 36, 62), _sample(random, 42, 70), 20.0),)
    elif category is ScenarioCategory.BLOCKED_CUBE:
        blocks = (_block(x, 0.0, 28.0, ceiling),)
    return Level(length, floor, ceiling, blocks, spikes)


_SPIKE_LAYOUTS = {
    ScenarioCategory.SINGLE_SPIKE: (1, 0.0, 0.0),
    ScenarioCategory.MULTIPLE_SPIKES: (2, 19.0, 32.0),
    ScenarioCategory.CLOSE_SPIKES: (2, 5.0, 15.0),
    ScenarioCategory.WIDE_SPIKES: (3, 74.0, 110.0),
    ScenarioCategory.SPIKE_CLUSTER: (3, 0.0, 0.0),
}
_GAP_WIDTHS = {
    ScenarioCategory.SHORT_GAP: (18.0, 45.0),
    ScenarioCategory.LONG_GAP: (82.0, 110.0),
    ScenarioCategory.SPIKE_BEFORE_GAP: (24.0, 49.0),
    ScenarioCategory.SPIKE_AFTER_GAP: (29.0, 52.0),
    ScenarioCategory.MIXED: (28.0, 47.0),
}


def _spike_row(
    random: Random, x: float, count: int, minimum_spacing: float, maximum_spacing: float
) -> tuple[Spike, ...]:
    result: list[Spike] = []
    for _ in range(count):
        width = _sample(random, 16, 27)
        spike = Spike(x, 0.0, width, _sample(random, 17, min(30.0, width * 1.2)))
        result.append(spike)
        x = spike.bounds.right + _sample(random, minimum_spacing, maximum_spacing)
    return tuple(result)


def _block(x: float, y: float, width: float, height: float) -> Block:
    return Block(Rect(x, y, width, height))


def _ship_level(category: ScenarioCategory, random: Random, x: float) -> tuple[Level, float]:
    ceiling = _sample(random, 152, 176)
    initial_top = ceiling
    bottom = 0.0
    length = x + _sample(random, 167, 211)
    blocks: tuple[Block, ...] = ()
    if category is ScenarioCategory.LONG_FLIGHT:
        length = _sample(random, 780, 1200)
    elif category in (ScenarioCategory.NARROW_CORRIDOR, ScenarioCategory.TIGHT_CLEARANCE):
        ceiling = _sample(random, 88, 104)
        low, high = (47.0, 64.0) if category is ScenarioCategory.NARROW_CORRIDOR else (40.0, 47.0)
        bottom = ceiling - _sample(random, low, high)
        initial_top = ceiling
    elif category is ScenarioCategory.NARROWING_CORRIDOR:
        step_width = _sample(random, 35, 48)
        length = x + 2.0 * step_width + 150.0
        high = ceiling - _sample(random, 18, 25)
        middle = high - _sample(random, 18, 24)
        low = middle - _sample(random, 18, 24)
        blocks = _ceiling_steps(ceiling, x, ((step_width, high), (step_width, middle), (95.0, low)))
    elif category is ScenarioCategory.WIDENING_CORRIDOR:
        high = ceiling - _sample(random, 18, 24)
        middle = high - _sample(random, 18, 24)
        initial_top = middle - _sample(random, 9, 14)
        blocks = _ceiling_steps(ceiling, 0.0, ((x, initial_top), (48.0, middle), (68.0, high)))
    elif category is ScenarioCategory.ALTERNATING_OBSTACLES:
        length = x + _sample(random, 305, 334)
        blocks = (
            _block(x, 0.0, 35.0, _sample(random, 45, 57)),
            _ceiling_block(ceiling, x + 86.0, 36.0, _sample(random, 90, 105)),
            _block(x + 174.0, 0.0, 39.0, _sample(random, 48, 62)),
        )
    elif category is ScenarioCategory.VERTICAL_SHIFT:
        # Two 95-unit openings whose centers differ by 48 units.
        width = _sample(random, 88, 102)
        shift = _sample(random, 42, 50)
        blocks = (
            _ceiling_block(ceiling, 0.0, x - 20.0, width),
            _block(x, 0.0, 107.0, shift),
            _ceiling_block(ceiling, x, 107.0, width + shift),
        )
        initial_top = width
    elif category is ScenarioCategory.CONSECUTIVE_OBSTACLES:
        length = x + _sample(random, 272, 316)
        blocks = tuple(
            _block(x + index * 43.0, 0.0, 28.0, _sample(random, 25, 54))
            if index % 2 == 0
            else _ceiling_block(ceiling, x + index * 43.0, 29.0, _sample(random, 94, 110))
            for index in range(5)
        )
    elif category is ScenarioCategory.BLOCKED_SHIP:
        blocks = (_block(x, 0.0, 28.0, ceiling),)
    start_y = (bottom + initial_top - _PLAYER_SIZE) / 2.0 + _sample(random, -3, 3)
    return Level(length, (FloorSegment(0.0, length, bottom),), ceiling, blocks), start_y


def _ceiling_block(ceiling: float, x: float, width: float, bottom: float) -> Block:
    return _block(x, bottom, width, ceiling - bottom)


def _ceiling_steps(
    ceiling: float, start_x: float, steps: tuple[tuple[float, float], ...]
) -> tuple[Block, ...]:
    blocks: list[Block] = []
    for width, bottom in steps:
        blocks.append(_ceiling_block(ceiling, start_x, width, bottom))
        start_x = blocks[-1].bounds.right
    return tuple(blocks)


def _transition_level(category: ScenarioCategory, random: Random, x: float) -> Level:
    ceiling = _sample(random, 159, 176)
    second_x = x + _sample(random, 121, 182)
    blocks: tuple[Block, ...] = ()
    spikes: tuple[Spike, ...] = ()
    portals: tuple[ModePortal, ...]
    if category is ScenarioCategory.SHIP_TO_CUBE:
        portals = (ModePortal(x, GameMode.CUBE),)
    elif category is ScenarioCategory.CUBE_TO_SHIP:
        portals = (ModePortal(x, GameMode.SHIP),)
    elif category is ScenarioCategory.RAPID_TRANSITIONS:
        rapid = [ModePortal(x, GameMode.SHIP)]
        for mode in (GameMode.CUBE, GameMode.SHIP, GameMode.CUBE):
            rapid.append(ModePortal(rapid[-1].x + _sample(random, 24, 48), mode))
        portals = tuple(rapid)
    else:
        portals = (ModePortal(x, GameMode.SHIP), ModePortal(second_x, GameMode.CUBE))
    length = portals[-1].x + _sample(random, 113, 155)
    if category is ScenarioCategory.TRANSITION_OBSTACLE:
        blocks = (_ceiling_block(ceiling, x + 11.0, 30.0, _sample(random, 109, 123)),)
        spikes = _spike_row(random, second_x + 102.0, 1, 0.0, 0.0)
        length = spikes[-1].bounds.right + _sample(random, 86, 103)
    return Level(length, (FloorSegment(0.0, length),), ceiling, blocks, spikes, portals)


def _validate_level(level: Level, start: ScenarioStart) -> None:
    if not 240.0 <= level.length <= 1200.0 or not 88.0 <= level.ceiling_y <= 176.0:
        raise ValueError("generated level exceeds bounds")
    if len(level.floor) + len(level.blocks) + len(level.spikes) > 24 or len(level.portals) > 4:
        raise ValueError("generated level contains too many objects")
    if any(
        not 0.0 <= floor.start_x < floor.end_x <= level.length
        or not 0.0 <= floor.height < level.ceiling_y
        for floor in level.floor
    ) or any(left.end_x > right.start_x for left, right in pairwise(level.floor)):
        raise ValueError("generated floor segments are contradictory")
    geometry = tuple(block.bounds for block in level.blocks) + tuple(
        spike.bounds for spike in level.spikes
    )
    if any(
        not 0.0 <= bounds.x < bounds.right <= level.length
        or not 0.0 <= bounds.y < bounds.top <= level.ceiling_y + 1e-8
        for bounds in geometry
    ) or any(
        bounds.overlaps(other)
        for index, bounds in enumerate(geometry)
        for other in geometry[index + 1 :]
    ):
        raise ValueError("generated obstacles exceed bounds or overlap")
    if any(
        not any(
            floor.start_x <= spike.x
            and floor.end_x >= spike.bounds.right
            and floor.height == spike.base_y
            for floor in level.floor
        )
        for spike in level.spikes
    ):
        raise ValueError("generated spike is unsupported")
    body = Rect(start.x, start.y, _PLAYER_SIZE, _PLAYER_SIZE)
    support = max(
        (
            floor.height
            for floor in level.floor
            if floor.start_x <= body.x and body.right <= floor.end_x
        ),
        default=None,
    )
    if (
        not all(isfinite(value) for value in (start.x, start.y, start.vx, start.vy))
        or not 48.0 <= body.x <= 72.0
        or not 150.0 <= start.vx <= 210.0
        or body.top >= level.ceiling_y
        or any(body.overlaps(bounds) for bounds in geometry)
        or support is None
        or (start.mode is GameMode.CUBE and body.y != support)
        or (start.mode is GameMode.SHIP and body.y <= support)
    ):
        raise ValueError("generated player spawn is invalid")
    last_x = body.right
    mode = start.mode
    for portal in level.portals:
        if not last_x < portal.x < level.length or portal.mode is mode:
            raise ValueError("generated mode portals are contradictory")
        last_x = portal.x
        mode = portal.mode


def _has_blocking_wall(level: Level) -> bool:
    return any(
        bounds.top >= level.ceiling_y
        and bounds.width >= _PLAYER_SIZE
        and any(
            floor.start_x <= bounds.x and floor.end_x >= bounds.right and floor.height >= bounds.y
            for floor in level.floor
        )
        for bounds in (block.bounds for block in level.blocks)
    )


def _gap_intervals(level: Level) -> tuple[tuple[float, float], ...]:
    surfaces = [(floor.start_x, floor.end_x) for floor in level.floor]
    surfaces.extend(
        (block.bounds.x, block.bounds.right) for block in level.blocks if block.bounds.y == 0
    )
    gaps: list[tuple[float, float]] = []
    covered = 0.0
    for left, right in sorted(surfaces):
        if left > covered:
            gaps.append((covered, left))
        covered = max(covered, right)
    return tuple(gaps)


def _difficulty_factors(
    level: Level,
    start: ScenarioStart,
    config: SimulationConfig,
    uncertainty: float,
    gaps: tuple[tuple[float, float], ...],
) -> DifficultyFactors:
    has_cube = start.mode is GameMode.CUBE or any(p.mode is GameMode.CUBE for p in level.portals)
    gravity = abs(config.cube_gravity)
    jump_speed = config.cube_jump_velocity
    air_time = 2.0 * jump_speed / gravity
    timing_windows = [
        air_time - max(0.0, right - left - _PLAYER_SIZE) / start.vx for left, right in gaps
    ]
    reaction_points = [left for left, _ in gaps]
    reaction_points.extend(block.bounds.x for block in level.blocks)
    platforms = [
        block.bounds
        for block in level.blocks
        if has_cube and block.bounds.y == 0.0 and block.bounds.top < level.ceiling_y
    ]
    for cluster in _spike_clusters(level.spikes):
        air_time_above = (
            2.0
            * sqrt(max(0.0, jump_speed**2 - 2.0 * gravity * max(spike.height for spike in cluster)))
            / gravity
        )
        width = cluster[-1].bounds.right - cluster[0].x + _PLAYER_SIZE
        timing_windows.append(air_time_above - width / start.vx)
        reaction_points.append(cluster[0].x)
    reaction_seconds = min(
        (
            (point - start.x - _PLAYER_SIZE) / start.vx
            for point in reaction_points
            if point >= start.x + _PLAYER_SIZE
        ),
        default=None,
    )
    return DifficultyFactors(
        reaction_seconds=reaction_seconds,
        timing_window_seconds=max(0.0, min(timing_windows)) if timing_windows else None,
        landing_margin=min(
            ((bounds.width - _PLAYER_SIZE) / 2.0 for bounds in platforms), default=None
        ),
        corridor_slack=_minimum_ship_slack(level, start),
        forward_speed=start.vx,
        geometry_uncertainty=uncertainty,
    )


def _spike_clusters(spikes: tuple[Spike, ...]) -> tuple[tuple[Spike, ...], ...]:
    clusters: list[list[Spike]] = []
    for spike in spikes:
        if clusters and spike.x - clusters[-1][-1].bounds.right <= 42.0:
            clusters[-1].append(spike)
        else:
            clusters.append([spike])
    return tuple(tuple(cluster) for cluster in clusters)


def _minimum_ship_slack(level: Level, start: ScenarioStart) -> float | None:
    boundaries = {start.x, level.length, *(portal.x for portal in level.portals)}
    boundaries.update(edge for floor in level.floor for edge in (floor.start_x, floor.end_x))
    boundaries.update(edge for obj in level.blocks for edge in (obj.bounds.x, obj.bounds.right))
    ship_start = start.x if start.mode is GameMode.SHIP else None
    ship_intervals: list[tuple[float, float]] = []
    for portal in level.portals:
        if portal.mode is GameMode.SHIP:
            ship_start = portal.x
        elif ship_start is not None:
            ship_intervals.append((ship_start, portal.x))
            ship_start = None
    if ship_start is not None:
        ship_intervals.append((ship_start, level.length))
    return min(
        (
            _available_height(level, (left + right) / 2.0) - _PLAYER_SIZE
            for left, right in pairwise(sorted(boundaries))
            if any(begin <= left and right <= end for begin, end in ship_intervals)
        ),
        default=None,
    )


def _available_height(level: Level, x: float) -> float:
    occupied_y = max(
        (floor.height for floor in level.floor if floor.start_x <= x < floor.end_x), default=0.0
    )
    opening = 0.0
    for low, high in sorted(
        (bounds.y, bounds.top)
        for bounds in (block.bounds for block in level.blocks)
        if bounds.x <= x < bounds.right
    ):
        opening = max(opening, low - occupied_y)
        occupied_y = max(occupied_y, high)
    return max(opening, level.ceiling_y - occupied_y)
