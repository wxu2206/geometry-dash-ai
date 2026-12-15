"""Timestamp-driven player tracking with bounded velocity and mode smoothing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite

from geometry_dash_ai.capture.models import CapturedFrame
from geometry_dash_ai.vision.models import PlayerDetection, PlayerMode, ScreenBox


@dataclass(frozen=True, slots=True)
class TrackedPlayer:
    bounds: ScreenBox | None
    vx: float
    vy: float
    mode: PlayerMode
    confidence: float
    lost_seconds: float
    frame_index: int
    timestamp_ns: int
    ax: float = 0.0
    ay: float = 0.0
    age_frames: int = 0
    lost_frames: int = 0

    def __post_init__(self) -> None:
        if self.bounds is not None and not isinstance(self.bounds, ScreenBox):
            raise ValueError("tracked bounds are invalid")
        if not isinstance(self.mode, PlayerMode):
            raise ValueError("tracked player mode is invalid")
        for name in ("vx", "vy", "ax", "ay", "confidence", "lost_seconds"):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not isfinite(value)
            ):
                raise ValueError(f"tracked {name} must be finite")
        if not 0.0 <= self.confidence <= 1.0 or self.lost_seconds < 0.0:
            raise ValueError("tracked confidence/lost duration is invalid")


class PlayerTracker:
    """Filters detections without letting one missed or bad frame create huge velocity."""

    def __init__(
        self,
        maximum_velocity_px_s: float = 5_000.0,
        mode_history_frames: int = 5,
        maximum_missing_seconds: float = 0.5,
    ) -> None:
        if (
            isinstance(maximum_velocity_px_s, bool)
            or
            not isinstance(maximum_velocity_px_s, (int, float))
            or not 1.0 <= maximum_velocity_px_s <= 100_000
        ):
            raise ValueError("maximum velocity is invalid")
        if (
            isinstance(mode_history_frames, bool)
            or not isinstance(mode_history_frames, int)
            or not 1 <= mode_history_frames <= 30
        ):
            raise ValueError("mode history must be in [1, 30]")
        if (
            not isinstance(maximum_missing_seconds, (int, float))
            or isinstance(maximum_missing_seconds, bool)
            or not 0.01 <= maximum_missing_seconds <= 10.0
        ):
            raise ValueError("maximum missing duration is invalid")
        self._maximum_velocity = float(maximum_velocity_px_s)
        self._maximum_missing_seconds = float(maximum_missing_seconds)
        self._mode_history: deque[tuple[PlayerMode, float]] = deque(maxlen=mode_history_frames)
        self._previous: TrackedPlayer | None = None
        self._last_mode = PlayerMode.UNKNOWN
        self._last_detection_mode: PlayerMode | None = None

    @property
    def maximum_missing_seconds(self) -> float:
        return self._maximum_missing_seconds

    @property
    def predicted_bounds(self) -> ScreenBox | None:
        return None if self._previous is None else self._previous.bounds

    def predicted_bounds_at(self, timestamp_ns: int) -> ScreenBox | None:
        """Return a detector prior only while the track is fresh for this frame."""
        previous = self._previous
        if previous is None or self._track_expired(previous, timestamp_ns):
            return None
        return previous.bounds

    def _track_expired(self, previous: TrackedPlayer, timestamp_ns: int) -> bool:
        elapsed = (timestamp_ns - previous.timestamp_ns) / 1_000_000_000.0
        return previous.lost_seconds + elapsed > self._maximum_missing_seconds

    def update(self, frame: CapturedFrame, detection: PlayerDetection | None) -> TrackedPlayer:
        if detection is not None and not isinstance(detection, PlayerDetection):
            raise ValueError("tracker detection is invalid")
        if detection is not None and (
            detection.timestamp_ns != frame.timestamp_ns or detection.frame_index != frame.sequence
        ):
            raise ValueError("detection metadata does not match frame")
        previous = self._previous
        if previous is not None and frame.timestamp_ns <= previous.timestamp_ns:
            raise ValueError("frame timestamps must increase for tracking")
        delta_seconds = (
            0.0
            if previous is None
            else (frame.timestamp_ns - previous.timestamp_ns) / 1_000_000_000.0
        )
        if previous is not None and self._track_expired(previous, frame.timestamp_ns):
            # A stale position and mode can outlive an attempt. Drop that prior
            # so the next detection can start a new track at its own location.
            self._mode_history.clear()
            self._last_mode = PlayerMode.UNKNOWN
            self._last_detection_mode = None
            tracked = (
                self._missing(frame, previous, delta_seconds)
                if detection is None else self._detected(detection, None, delta_seconds)
            )
        elif detection is None:
            tracked = self._missing(frame, previous, delta_seconds)
        elif not self._motion_is_plausible(detection, previous, delta_seconds):
            # A colour-matched UI element or particle can be a valid component
            # while being physically impossible relative to the current track.
            # Do not publish its discontinuous bounds to a future planner: use
            # the same bounded, confidence-decaying path as a missed frame and
            # wait for a plausible reacquisition instead.
            tracked = self._missing(frame, previous, delta_seconds)
        else:
            tracked = self._detected(detection, previous, delta_seconds)
        self._previous = tracked
        return tracked

    def _detected(
        self, detection: PlayerDetection, previous: TrackedPlayer | None, delta_seconds: float
    ) -> TrackedPlayer:
        self._mode_history.append((detection.mode, detection.confidence))
        mode, mode_confidence = self._smoothed_mode()
        vx = vy = ax = ay = 0.0
        if previous is not None and previous.bounds is not None and not previous.lost_frames:
            prior_x, prior_y = previous.bounds.center
            current_x, current_y = detection.bounds.center
            raw_vx = (current_x - prior_x) / delta_seconds
            vx = self._bounded_velocity(raw_vx, previous.vx)
            ax = self._bounded_velocity((vx - previous.vx) / delta_seconds, previous.ax)
            # A portal can reposition the player vertically in a single frame.
            if detection.mode is self._last_detection_mode:
                raw_vy = (current_y - prior_y) / delta_seconds
                vy = self._bounded_velocity(raw_vy, previous.vy)
                ay = self._bounded_velocity((vy - previous.vy) / delta_seconds, previous.ay)
        self._last_detection_mode = detection.mode
        confidence = min(1.0, 0.75 * detection.confidence + 0.25 * mode_confidence)
        return TrackedPlayer(
            detection.bounds,
            vx,
            vy,
            mode,
            confidence,
            0.0,
            detection.frame_index,
            detection.timestamp_ns,
            ax,
            ay,
            1 if previous is None else previous.age_frames + 1,
            0,
        )

    def _missing(
        self, frame: CapturedFrame, previous: TrackedPlayer | None, delta_seconds: float
    ) -> TrackedPlayer:
        if previous is None:
            return TrackedPlayer(
                None, 0.0, 0.0, PlayerMode.UNKNOWN, 0.0, 0.0, frame.sequence, frame.timestamp_ns
            )
        lost = previous.lost_seconds + delta_seconds
        if lost > self._maximum_missing_seconds:
            return TrackedPlayer(
                None, 0.0, 0.0, PlayerMode.UNKNOWN, 0.0, lost, frame.sequence, frame.timestamp_ns,
                age_frames=previous.age_frames + 1, lost_frames=previous.lost_frames + 1,
            )
        confidence = previous.confidence * 0.85
        mode = previous.mode if confidence >= 0.15 else PlayerMode.UNKNOWN
        bounds = previous.bounds
        if bounds is not None:
            # Keep the temporal prior useful during short occlusions, without
            # extending it beyond the reacquisition window.
            bounds = ScreenBox(
                bounds.x + previous.vx * delta_seconds,
                bounds.y + previous.vy * delta_seconds,
                bounds.width,
                bounds.height,
            )
        return TrackedPlayer(
            bounds,
            previous.vx * 0.8,
            previous.vy * 0.8,
            mode,
            confidence,
            lost,
            frame.sequence,
            frame.timestamp_ns,
            previous.ax * 0.5,
            previous.ay * 0.5,
            previous.age_frames + 1,
            previous.lost_frames + 1,
        )

    def _motion_is_plausible(
        self,
        detection: PlayerDetection,
        previous: TrackedPlayer | None,
        delta_seconds: float,
    ) -> bool:
        """Reject detections requiring a speed outside the configured bound."""
        if previous is None or previous.bounds is None or delta_seconds <= 0.0:
            return True
        prior_x, prior_y = previous.bounds.center
        current_x, current_y = detection.bounds.center
        raw_vx = (current_x - prior_x) / delta_seconds
        raw_vy = (current_y - prior_y) / delta_seconds
        return (
            isfinite(raw_vx)
            and isfinite(raw_vy)
            and abs(raw_vx) <= self._maximum_velocity
            and abs(raw_vy) <= self._maximum_velocity
        )

    def _bounded_velocity(self, raw: float, prior: float) -> float:
        if not isfinite(raw):
            return 0.0
        bounded = max(-self._maximum_velocity, min(self._maximum_velocity, raw))
        return 0.6 * bounded + 0.4 * prior

    def _smoothed_mode(self) -> tuple[PlayerMode, float]:
        scores = {mode: 0.0 for mode in PlayerMode}
        for mode, confidence in self._mode_history:
            scores[mode] += confidence
        mode = max(PlayerMode, key=lambda item: (scores[item], item.value))
        if (
            self._last_mode is not PlayerMode.UNKNOWN
            and scores[mode] <= scores[self._last_mode] * 1.1
        ):
            mode = self._last_mode
        total = sum(scores.values())
        self._last_mode = mode
        return mode, 0.0 if total == 0.0 else scores[mode] / total
