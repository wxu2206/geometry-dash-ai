"""Score production perception against synthetic annotations and adapt its planner inputs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import hypot, isfinite

from geometry_dash_ai.evaluation.render import FrameTruth, GapTruth
from geometry_dash_ai.physics.geometry import AABB, FloorSegment, LocalGeometry, SolidRect, Spike
from geometry_dash_ai.simulation.models import GameMode
from geometry_dash_ai.simulation.projection import SCALE
from geometry_dash_ai.vision.models import GeometryDetection, PlayerMode, ScreenBox
from geometry_dash_ai.vision.pipeline import PerceptionSnapshot

_IOU_MIN = 0.5
_SURFACE_TOLERANCE = 4.0
_KINDS = ("floor", "solid", "spike", "ceiling")


@dataclass(frozen=True, slots=True)
class PlannerObservation:
    mode: GameMode
    geometry: LocalGeometry
    width: float
    height: float
    vx: float
    vy: float
    grounded: bool
    confidence: float


def to_planner_observation(
    snapshot: PerceptionSnapshot, *, scale: float = SCALE, fallback_speed: float = 180.0
) -> PlannerObservation | None:
    """Convert a fresh visual observation to player-relative synthetic world units."""
    if isinstance(scale, bool) or not isfinite(scale) or not 0.1 <= scale <= 10.0:
        raise ValueError("observation scale must be between 0.1 and 10")
    if (
        isinstance(fallback_speed, bool)
        or not isfinite(fallback_speed)
        or not 1.0 <= fallback_speed <= 1_000.0
    ):
        raise ValueError("fallback forward speed must be between 1 and 1000")
    player = snapshot.tracked_player
    detection = snapshot.raw_player
    geometry = snapshot.local_geometry
    if (
        snapshot.perception_unreliable
        or player.bounds is None
        or detection is None
        # Route only when fresh mode evidence agrees with the smoothed track.
        or detection.mode is not player.mode
        or player.lost_frames
        or player.frame_index != snapshot.frame.sequence
        or player.timestamp_ns != snapshot.frame.timestamp_ns
        or player.mode is PlayerMode.UNKNOWN
        or geometry is None
    ):
        return None
    mode = GameMode(player.mode.value)
    width, height = player.bounds.width / scale, player.bounds.height / scale
    vy = -player.vy / scale
    surface = _nearby_support(geometry, player.bounds.width, vy) if mode is GameMode.CUBE else None
    shift = 0.0 if surface is None else -surface
    if surface is not None:
        vy = 0.0
    # The scene velocity is signed in screen space. A stationary camera has
    # zero scene velocity, so tracked screen movement alone gives forward speed.
    scene_speed = snapshot.scroll.speed_px_s if snapshot.scroll.confidence >= 0.1 else 0.0
    observed_speed = (player.vx - scene_speed) / scale
    vx = observed_speed if 60.0 <= observed_speed <= 360.0 else fallback_speed
    return PlannerObservation(
        mode,
        _scale_geometry(geometry, scale, shift),
        width,
        height,
        vx,
        vy,
        surface is not None,
        player.confidence,
    )


def _nearby_support(geometry: LocalGeometry, width: float, vertical_speed: float) -> float | None:
    if abs(vertical_speed) > 65.0:
        return None
    surfaces = [
        floor.height for floor in geometry.floors if floor.start_x < width and floor.end_x > 0
    ]
    surfaces.extend(
        solid.bounds.top
        for solid in geometry.solids
        if solid.bounds.x < width and solid.bounds.right > 0
    )
    near = (height for height in surfaces if abs(height) <= _SURFACE_TOLERANCE)
    return min(near, key=lambda height: (abs(height), -height), default=None)


def _scale_geometry(geometry: LocalGeometry, scale: float, shift: float) -> LocalGeometry:
    floors = tuple(
        FloorSegment(
            floor.start_x / scale,
            floor.end_x / scale,
            (floor.height + shift) / scale,
            floor.obstacle_id,
        )
        for floor in geometry.floors
    )
    solids = tuple(
        SolidRect(
            AABB(
                solid.bounds.x / scale,
                (solid.bounds.y + shift) / scale,
                solid.bounds.width / scale,
                solid.bounds.height / scale,
            ),
            solid.obstacle_id,
        )
        for solid in geometry.solids
    )
    spikes = tuple(
        Spike(
            spike.x / scale,
            (spike.base_y + shift) / scale,
            spike.width / scale,
            spike.height / scale,
            spike.obstacle_id,
        )
        for spike in geometry.spikes
    )
    return LocalGeometry(
        floors, solids, spikes, (geometry.death_y + shift) / scale, geometry.uncertainty
    )


@dataclass(frozen=True, slots=True)
class FrameAssessment:
    player_missing: bool
    false_player: bool
    track_lost: bool
    mode_mismatch: bool
    spike_missed: bool
    spike_false_positive: bool
    floor_mismatch: bool
    gap_missed: bool
    coordinate_error: bool


@dataclass(slots=True)
class _Matches:
    matched: int = 0
    false: int = 0
    missed: int = 0
    total_error: float = 0.0
    maximum_error: float = 0.0

    def add(self, result: _Matches) -> None:
        self.matched += result.matched
        self.false += result.false
        self.missed += result.missed
        self.total_error += result.total_error
        self.maximum_error = max(self.maximum_error, result.maximum_error)

    def report(self) -> dict[str, object]:
        return {
            "matches": self.matched,
            "false_positives": self.false,
            "misses": self.missed,
            "precision": _ratio(self.matched, self.matched + self.false),
            "recall": _ratio(self.matched, self.matched + self.missed),
            "mean_coordinate_error_px": _ratio(self.total_error, self.matched),
        }


@dataclass(slots=True)
class _ConfidenceBin:
    samples: int = 0
    correct: int = 0
    total_score: float = 0.0


@dataclass(slots=True)
class ConfidenceDiagnostics:
    """Compare bounded heuristic scores with a defined binary correctness event."""

    _bins: list[_ConfidenceBin] = field(
        default_factory=lambda: [_ConfidenceBin() for _ in range(10)]
    )

    def add(self, score: float, correct: bool) -> None:
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not 0.0 <= score <= 1.0
            or not isinstance(correct, bool)
        ):
            raise ValueError("confidence sample must have a score in [0, 1] and a binary outcome")
        group = self._bins[min(9, int(score * 10))]
        group.samples += 1
        group.correct += int(correct)
        group.total_score += score

    def report(self) -> dict[str, object]:
        return {
            "interpretation": "heuristic_score",
            "bins": [
                {
                    "lower": index / 10,
                    "upper": (index + 1) / 10,
                    "samples": group.samples,
                    "mean_score": _ratio(group.total_score, group.samples),
                    "empirical_correctness": _ratio(group.correct, group.samples),
                }
                for index, group in enumerate(self._bins)
            ],
        }


@dataclass(slots=True)
class _OcclusionDiagnostics:
    """Track confidence around controlled occlusions using constant memory."""

    episodes: int = 0
    decay_samples: int = 0
    decay_sum: float = 0.0
    recoveries: int = 0
    recovery_frames: int = 0
    recovery_gain: float = 0.0
    pending_frames: int | None = None
    previous_score: float | None = None
    before_score: float | None = None
    occluded_score: float | None = None
    was_occluded: bool = False

    def begin_case(self) -> None:
        if self.was_occluded:
            self._record_decay()
        self.pending_frames = None
        self.previous_score = self.before_score = self.occluded_score = None
        self.was_occluded = False

    def add(self, truth: FrameTruth, score: float, reacquired: bool) -> None:
        if truth.player_occluded:
            if not self.was_occluded:
                self.episodes += 1
                self.before_score = self.previous_score
                self.pending_frames = None
            self.occluded_score = score
        elif truth.player_visible:
            if self.was_occluded:
                self._record_decay()
                self.pending_frames = 0
            if self.pending_frames is not None:
                if reacquired:
                    self.recoveries += 1
                    self.recovery_frames += self.pending_frames
                    self.recovery_gain += score - (self.occluded_score or 0.0)
                    self.pending_frames = None
                else:
                    self.pending_frames += 1
        elif self.was_occluded:
            self._record_decay()
        self.was_occluded = truth.player_occluded
        self.previous_score = score

    def _record_decay(self) -> None:
        if self.before_score is not None and self.occluded_score is not None:
            self.decay_samples += 1
            self.decay_sum += self.before_score - self.occluded_score

    def report(self) -> dict[str, object]:
        active_decay = 0.0
        active_sample = self.was_occluded and self.before_score is not None
        if active_sample and self.before_score is not None and self.occluded_score is not None:
            active_decay = self.before_score - self.occluded_score
        return {
            "episodes": self.episodes,
            "mean_confidence_drop": _ratio(
                self.decay_sum + active_decay, self.decay_samples + int(active_sample)
            ),
            "recovered": self.recoveries,
            "mean_recovery_frames": _ratio(self.recovery_frames, self.recoveries),
            "mean_recovery_gain": _ratio(self.recovery_gain, self.recoveries),
        }


class PerceptionEvaluator:
    """Accumulate detection, tracking, geometry and confidence metrics across cases."""

    def __init__(self) -> None:
        self._frames = 0
        self._player = _Matches()
        self._raw = {kind: _Matches() for kind in _KINDS}
        self._fused = {kind: _Matches() for kind in _KINDS}
        self._tracking = _Matches()
        self._mode_correct = 0
        self._mode_count = 0
        self._gaps_seen = 0
        self._gaps_missed = 0
        self._player_confidence = ConfidenceDiagnostics()
        self._track_confidence = ConfidenceDiagnostics()
        self._raw_geometry_confidence = ConfidenceDiagnostics()
        self._fused_geometry_confidence = ConfidenceDiagnostics()
        self._occlusions = _OcclusionDiagnostics()

    def begin_case(self) -> None:
        self._occlusions.begin_case()

    def add(self, truth: FrameTruth, snapshot: PerceptionSnapshot) -> FrameAssessment:
        self._frames += 1
        detection = snapshot.raw_player
        track = snapshot.tracked_player
        player_expected = truth.player if truth.player_visible else None
        detected_box = None if detection is None else detection.bounds
        raw_player = _compare(_one(player_expected), _one(detected_box), _iou)
        tracking = _compare(_one(truth.player), _one(track.bounds), _iou)
        self._player.add(raw_player)
        self._tracking.add(tracking)
        mode_correct = track.mode.value == truth.mode.value and bool(tracking.matched)
        if truth.player is not None:
            self._mode_count += 1
            self._mode_correct += int(mode_correct)
        if detection is not None:
            self._player_confidence.add(detection.confidence, bool(raw_player.matched))
        if track.bounds is not None:
            self._track_confidence.add(track.confidence, mode_correct)
        self._occlusions.add(
            truth, track.confidence, bool(tracking.matched) and not track.lost_frames
        )

        raw = self._update_geometry(truth, snapshot.raw_geometry, self._raw)
        fused = self._update_geometry(truth, snapshot.fused_geometry, self._fused)
        self._raw_geometry_confidence.add(snapshot.raw_geometry.confidence, _complete(raw))
        self._fused_geometry_confidence.add(snapshot.fused_geometry.confidence, _complete(fused))
        gaps_missed = sum(
            not _gap_observed(gap, snapshot.fused_geometry.floors) for gap in truth.gaps
        )
        self._gaps_seen += len(truth.gaps)
        self._gaps_missed += gaps_missed
        return FrameAssessment(
            player_missing=bool(raw_player.missed),
            false_player=bool(raw_player.false),
            track_lost=bool(tracking.missed),
            mode_mismatch=(
                truth.player is not None
                and track.mode is not PlayerMode.UNKNOWN
                and track.mode.value != truth.mode.value
            ),
            spike_missed=bool(fused["spike"].missed),
            spike_false_positive=bool(fused["spike"].false),
            floor_mismatch=bool(fused["floor"].missed or fused["floor"].false),
            gap_missed=bool(gaps_missed),
            coordinate_error=max(
                tracking.maximum_error, *(match.maximum_error for match in fused.values())
            )
            > _SURFACE_TOLERANCE,
        )

    @staticmethod
    def _update_geometry(
        truth: FrameTruth, detection: GeometryDetection, totals: dict[str, _Matches]
    ) -> dict[str, _Matches]:
        matches = {
            "floor": _compare(truth.floors, detection.floors, _floor_overlap),
            "solid": _compare(truth.solids, detection.solids, _iou),
            "spike": _compare(truth.spikes, detection.spikes, _iou),
            "ceiling": _compare(_one(truth.ceiling), _one(detection.ceiling), _ceiling_overlap),
        }
        for name, match in matches.items():
            totals[name].add(match)
        return matches

    def report(self) -> dict[str, object]:
        return {
            "frames": self._frames,
            "player_detection": self._player.report(),
            "tracking": {
                **self._tracking.report(),
                "continuity": _ratio(
                    self._tracking.matched, self._tracking.matched + self._tracking.missed
                ),
                "mode_correct": self._mode_correct,
                "mode_samples": self._mode_count,
                "mode_accuracy": _ratio(self._mode_correct, self._mode_count),
            },
            "raw_geometry": _geometry_report(self._raw),
            "fused_geometry": _geometry_report(self._fused),
            "gaps": {"visible": self._gaps_seen, "missed": self._gaps_missed},
            "confidence": {
                "player_detection": self._player_confidence.report(),
                "track_and_mode": self._track_confidence.report(),
                "all_raw_geometry_correct": self._raw_geometry_confidence.report(),
                "all_fused_geometry_correct": self._fused_geometry_confidence.report(),
                "occlusion": self._occlusions.report(),
            },
        }


def _geometry_report(totals: dict[str, _Matches]) -> dict[str, object]:
    combined = _Matches()
    for match in totals.values():
        combined.add(match)
    return {
        "overall": combined.report(),
        **{name: match.report() for name, match in totals.items()},
    }


def _complete(matches: dict[str, _Matches]) -> bool:
    return all(not match.missed and not match.false for match in matches.values())


def _ratio(value: int | float, count: int) -> float | None:
    return value / count if count else None


def _one(box: ScreenBox | None) -> tuple[ScreenBox, ...]:
    return () if box is None else (box,)


def _compare(
    expected: tuple[ScreenBox, ...],
    observed: tuple[ScreenBox, ...],
    overlap: Callable[[ScreenBox, ScreenBox], float],
) -> _Matches:
    # Process candidate edges in stable score order. Augmenting an assignment
    # preserves a one-to-one match when a detection overlaps two objects.
    choices: list[list[int]] = []
    for target in expected:
        scores = ((overlap(target, item), index) for index, item in enumerate(observed))
        eligible = sorted((-score, index) for score, index in scores if score >= _IOU_MIN)
        choices.append([index for _, index in eligible])
    assigned: dict[int, int] = {}
    for index in range(len(expected)):
        _assign(index, choices, assigned, set())
    error = tuple(
        _coordinate_error(expected[index], observed[other]) for other, index in assigned.items()
    )
    return _Matches(
        len(assigned),
        len(observed) - len(assigned),
        len(expected) - len(assigned),
        sum(error),
        max(error, default=0.0),
    )


def _assign(todo: int, choices: list[list[int]], assigned: dict[int, int], seen: set[int]) -> bool:
    for index in choices[todo]:
        if index in seen:
            continue
        seen.add(index)
        if index not in assigned or _assign(assigned[index], choices, assigned, seen):
            assigned[index] = todo
            return True
    return False


def _coordinate_error(target: ScreenBox, detected: ScreenBox) -> float:
    tx, ty = target.center
    dx, dy = detected.center
    return hypot(tx - dx, ty - dy)


def _iou(a: ScreenBox, b: ScreenBox) -> float:
    width = max(0.0, min(a.right, b.right) - max(a.x, b.x))
    height = max(0.0, min(a.bottom, b.bottom) - max(a.y, b.y))
    area = width * height
    return area / (a.width * a.height + b.width * b.height - area)


def _floor_overlap(a: ScreenBox, b: ScreenBox) -> float:
    return _surface_overlap(a, b, a.y, b.y)


def _ceiling_overlap(a: ScreenBox, b: ScreenBox) -> float:
    return _surface_overlap(a, b, a.bottom, b.bottom)


def _surface_overlap(a: ScreenBox, b: ScreenBox, y1: float, y2: float) -> float:
    if abs(y1 - y2) > _SURFACE_TOLERANCE:
        return 0.0
    width = max(0.0, min(a.right, b.right) - max(a.x, b.x))
    return width / (max(a.right, b.right) - min(a.x, b.x))


def _gap_observed(gap: GapTruth, floors: tuple[ScreenBox, ...]) -> bool:
    tolerance = _SURFACE_TOLERANCE
    left = any(
        abs(box.right - gap.left) <= tolerance and abs(box.y - gap.left_y) <= tolerance
        for box in floors
    )
    right = any(
        abs(box.x - gap.right) <= tolerance and abs(box.y - gap.right_y) <= tolerance
        for box in floors
    )
    middle = (gap.left + gap.right) / 2.0
    bridged = any(
        box.x < middle < box.right
        and min(abs(box.y - gap.left_y), abs(box.y - gap.right_y)) <= tolerance
        for box in floors
    )
    return left and right and not bridged
