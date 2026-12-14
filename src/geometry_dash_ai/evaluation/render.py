"""Project synthetic worlds into pixels and separate scoring annotations."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Any

import numpy as np

from geometry_dash_ai.capture.models import CapturedFrame, CaptureRegion
from geometry_dash_ai.simulation.models import (
    GameMode,
    Level,
    SimulationConfig,
    SimulationStatus,
    StepResult,
)
from geometry_dash_ai.simulation.projection import FLOOR_Y, HEIGHT, SCALE, WIDTH
from geometry_dash_ai.vision.models import ScreenBox

if TYPE_CHECKING:
    from geometry_dash_ai.evaluation.scenarios import EvaluationScenario

_BACKGROUND = (18, 24, 40)
_FLOOR = (210, 210, 210)
_SOLID = (220, 220, 220)
_SPIKE = (250, 45, 35)
_PLAYER = {GameMode.CUBE: (255, 60, 200), GameMode.SHIP: (20, 230, 255)}
_REGION = CaptureRegion(0, 0, WIDTH, HEIGHT)
_DEFAULT_CONFIG = SimulationConfig()


@dataclass(frozen=True, slots=True)
class RenderProfile:
    contrast: float = 1.0
    occlusion_x: tuple[float, float] | None = None
    decoy_x: tuple[float, float] | None = None
    decoy_offset: int = 28
    geometry_contrast: float = 1.0

    def __post_init__(self) -> None:
        for contrast in (self.contrast, self.geometry_contrast):
            if (
                isinstance(contrast, bool)
                or not isinstance(contrast, (int, float))
                or not 0.35 <= contrast <= 1.0
            ):
                raise ValueError("render contrast must be in [0.35, 1]")
        for window in (self.occlusion_x, self.decoy_x):
            if window is None:
                continue
            if (
                not isinstance(window, tuple)
                or len(window) != 2
                or not all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and isfinite(value)
                    for value in window
                )
                or not 0.0 <= window[0] < window[1] <= 1_200.0
            ):
                raise ValueError("visual event range is invalid")
        if (
            isinstance(self.decoy_offset, bool)
            or not isinstance(self.decoy_offset, int)
            or not 20 <= self.decoy_offset <= 60
        ):
            raise ValueError("decoy offset must be between 20 and 60 pixels")


@dataclass(frozen=True, slots=True)
class GapTruth:
    left: int
    right: int
    left_y: int
    right_y: int


@dataclass(frozen=True, slots=True)
class FrameTruth:
    """Screen-space annotations from projection, independent of detector output."""

    mode: GameMode
    player: ScreenBox | None
    player_visible: bool
    floors: tuple[ScreenBox, ...] = ()
    solids: tuple[ScreenBox, ...] = ()
    spikes: tuple[ScreenBox, ...] = ()
    ceiling: ScreenBox | None = None
    gaps: tuple[GapTruth, ...] = ()
    player_occluded: bool = False


@dataclass(frozen=True, slots=True)
class RenderedObservation:
    frame: CapturedFrame
    truth: FrameTruth


@dataclass(frozen=True, slots=True)
class Projection:
    camera_x: float

    def x(self, world_x: float) -> int:
        return round((world_x - self.camera_x) * SCALE)

    @staticmethod
    def y(world_y: float) -> int:
        return FLOOR_Y - round(world_y * SCALE)


def profile_for_scenario(scenario: EvaluationScenario) -> RenderProfile:
    """Derive a repeatable visual profile near a portal or in mid-level."""
    profile = scenario.visual_profile.value
    geometry_contrast = 1.0 - 0.30 * scenario.geometry_uncertainty
    if profile == "low-contrast":
        return RenderProfile(
            contrast=0.83 + 0.02 * (scenario.case_seed % 7), geometry_contrast=geometry_contrast
        )
    start = scenario.initial_state.x
    finish = scenario.level.length
    anchor = scenario.level.portals[0].x if scenario.level.portals else (start + finish) / 2
    if profile == "occlusion":
        return RenderProfile(
            occlusion_x=(max(start + 1.0, anchor - 8.0), min(finish, anchor + 14.0)),
            geometry_contrast=geometry_contrast,
        )
    if profile == "decoy":
        return RenderProfile(
            decoy_x=(max(start + 1.0, anchor - 22.0), min(finish, anchor + 30.0)),
            decoy_offset=26 + scenario.case_seed % 17,
            geometry_contrast=geometry_contrast,
        )
    return RenderProfile(geometry_contrast=geometry_contrast)


def render_observation(
    result: StepResult,
    level: Level,
    sequence: int,
    timestamp_ns: int,
    *,
    config: SimulationConfig | None = None,
    profile: RenderProfile | None = None,
) -> RenderedObservation:
    """Return a fixed-size RGB frame and annotations for the evaluation scorer."""
    if len(level.floor) + len(level.blocks) + len(level.spikes) > 24:
        raise ValueError("evaluation renderer supports at most 24 geometry items")
    settings = config or _DEFAULT_CONFIG
    visuals = profile or RenderProfile()
    camera = Projection(result.camera_x)
    image = np.full((HEIGHT, WIDTH, 3), _BACKGROUND, dtype=np.uint8)
    geometry_contrast = visuals.contrast * visuals.geometry_contrast
    surface_color = _tint(_FLOOR, geometry_contrast)
    ceiling_y = camera.y(level.ceiling_y)
    ceiling = _visible_box(0, ceiling_y - 4, WIDTH, ceiling_y)
    _paint(image, ceiling, surface_color)

    floors: list[ScreenBox] = []
    for floor in level.floor:
        top = camera.y(floor.height)
        box = _visible_box(camera.x(floor.start_x), top, camera.x(floor.end_x), top + 5)
        if box is not None:
            floors.append(box)
            _paint(image, box, surface_color)

    solids: list[ScreenBox] = []
    solid_color = _tint(_SOLID, geometry_contrast)
    for block in level.blocks:
        bounds = block.bounds
        box = _visible_box(
            camera.x(bounds.x), camera.y(bounds.top), camera.x(bounds.right), camera.y(bounds.y)
        )
        if box is not None:
            solids.append(box)
            _paint(image, box, solid_color)

    spikes: list[ScreenBox] = []
    spike_color = _tint(_SPIKE, geometry_contrast)
    for spike in level.spikes:
        left, right = camera.x(spike.x), camera.x(spike.x + spike.width)
        top, bottom = camera.y(spike.base_y + spike.height), camera.y(spike.base_y)
        box = _visible_box(left, top, right, bottom)
        if box is not None:
            spikes.append(box)
            _triangle(image, left, right, top, bottom, spike_color)

    state = result.state
    left, right = camera.x(state.x), camera.x(state.x + settings.player_width)
    top, bottom = camera.y(state.y + settings.player_height), camera.y(state.y)
    player = (
        _visible_box(left, top, right, bottom)
        if result.status is SimulationStatus.RUNNING
        else None
    )
    occluded = player is not None and _inside(state.x, visuals.occlusion_x)
    if player is not None and not occluded:
        _paint(image, player, _tint(_PLAYER[state.mode], visuals.contrast))
    if player is not None and _inside(state.x, visuals.decoy_x):
        alternate = GameMode.SHIP if state.mode is GameMode.CUBE else GameMode.CUBE
        offset = visuals.decoy_offset if right + visuals.decoy_offset < WIDTH else -28
        decoy = _visible_box(left + offset, top - 6, right + offset, bottom - 6)
        _paint(image, decoy, _tint(_PLAYER[alternate], visuals.contrast))

    truth = FrameTruth(
        state.mode,
        player,
        player is not None and not occluded,
        tuple(floors),
        tuple(solids),
        tuple(spikes),
        ceiling,
        _visible_gaps(level, camera),
        occluded,
    )
    return RenderedObservation(CapturedFrame(image, timestamp_ns, sequence, _REGION), truth)


def _visible_gaps(level: Level, camera: Projection) -> tuple[GapTruth, ...]:
    ordered = sorted(level.floor, key=lambda floor: floor.start_x)
    if not ordered:
        return ()
    gaps = []
    previous = ordered[0]
    for floor in ordered[1:]:
        left, right = camera.x(previous.end_x), camera.x(floor.start_x)
        left_y, right_y = camera.y(previous.height), camera.y(floor.height)
        if 0 < left < right < WIDTH and 0 <= left_y < HEIGHT and 0 <= right_y < HEIGHT:
            gaps.append(GapTruth(left, right, left_y, right_y))
        if floor.end_x > previous.end_x:
            previous = floor
    return tuple(gaps)


def _visible_box(left: int, top: int, right: int, bottom: int) -> ScreenBox | None:
    left, right = max(0, left), min(WIDTH, right)
    top, bottom = max(0, top), min(HEIGHT, bottom)
    if left >= right or top >= bottom:
        return None
    return ScreenBox(float(left), float(top), float(right - left), float(bottom - top))


def _paint(image: Any, box: ScreenBox | None, color: tuple[int, int, int]) -> None:
    if box is not None:
        image[int(box.y) : int(box.bottom), int(box.x) : int(box.right)] = color


def _triangle(
    image: Any, left: int, right: int, top: int, bottom: int, color: tuple[int, int, int]
) -> None:
    center = (left + right) / 2.0
    for y in range(max(0, top), min(HEIGHT, bottom)):
        half = max(0.5, (right - left) * (y - top + 1) / (2.0 * (bottom - top)))
        start, stop = max(0, round(center - half)), min(WIDTH, round(center + half))
        if start < stop:
            image[y, start:stop] = color


def _inside(x: float, window: tuple[float, float] | None) -> bool:
    return window is not None and window[0] <= x < window[1]


def _tint(color: tuple[int, int, int], contrast: float) -> tuple[int, int, int]:
    red, green, blue = (
        round(background + (channel - background) * contrast)
        for channel, background in zip(color, _BACKGROUND, strict=True)
    )
    return red, green, blue
