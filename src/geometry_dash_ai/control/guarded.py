"""Fail-closed arming, rate limiting, deadline checks, and stuck-key watchdog."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from threading import Event, RLock
from typing import Concatenate, ParamSpec, TypeVar

from geometry_dash_ai.control.backend import ActionBackend, ControlUnavailable

_Parameters = ParamSpec("_Parameters")
_Result = TypeVar("_Result")


def _serialized(
    operation: Callable[Concatenate[GuardedActionController, _Parameters], _Result],
) -> Callable[Concatenate[GuardedActionController, _Parameters], _Result]:
    @wraps(operation)
    def invoke(
        controller: GuardedActionController, /,
        *args: _Parameters.args, **kwargs: _Parameters.kwargs,
    ) -> _Result:
        with controller._lock:
            return operation(controller, *args, **kwargs)

    return invoke


class ControlSafetyError(ControlUnavailable):
    """A request violated the live-control safety envelope."""


@dataclass(frozen=True, slots=True)
class ActionReceipt:
    """Monotonic bounds for a completed backend call."""

    dispatch_ns: int
    acknowledged_ns: int


@dataclass(frozen=True, slots=True)
class ControlLimits:
    tap_duration_ms: float = 35.0
    maximum_hold_ms: float = 250.0
    maximum_actions_per_second: int = 8
    heartbeat_timeout_ms: float = 250.0
    maximum_session_seconds: float = 1_800.0
    arming_timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if not 10.0 <= self.tap_duration_ms <= self.maximum_hold_ms <= 1_000.0:
            raise ValueError("tap/hold limits are invalid")
        if not 1 <= self.maximum_actions_per_second <= 20:
            raise ValueError("action rate limit is invalid")
        if not 50.0 <= self.heartbeat_timeout_ms <= 2_000.0:
            raise ValueError("heartbeat timeout is invalid")
        if not 30.0 <= self.maximum_session_seconds <= 7_200.0:
            raise ValueError("control session duration is invalid")
        if not 3.0 <= self.arming_timeout_seconds <= 120.0:
            raise ValueError("arming timeout is invalid")


class GuardedActionController:
    """Own the only path from a planner decision to the action backend."""

    def __init__(self, backend: ActionBackend, limits: ControlLimits | None = None) -> None:
        # The watchdog must be able to revoke input while planning is stalled.
        self._lock = RLock()
        self._closing = Event()
        self._backend = backend
        self._limits = limits or ControlLimits()
        self._armed_at_ns: int | None = None
        self._running_at_ns: int | None = None
        self._session_started_ns: int | None = None
        self._has_started = False
        self._heartbeat_ns: int | None = None
        self._pressed_at_ns: int | None = None
        self._release_due_ns: int | None = None
        self._actions: deque[int] = deque(maxlen=20)
        self._closed = False

    @property
    @_serialized
    def armed(self) -> bool:
        return self._armed_at_ns is not None

    @property
    @_serialized
    def running(self) -> bool:
        return self._running_at_ns is not None

    @property
    @_serialized
    def held(self) -> bool:
        return self._pressed_at_ns is not None

    @property
    @_serialized
    def permission_healthy(self) -> bool:
        return (
            self._backend.permission_granted and self._backend.healthy
            and not self._closing.is_set() and not self._closed
        )

    @_serialized
    def arm(self, now_ns: int) -> None:
        self._require_time(now_ns)
        if self._closed or not self._backend.permission_granted or not self._backend.healthy:
            raise ControlSafetyError("keyboard permission is not healthy; control remains disarmed")
        self._armed_at_ns = now_ns
        self._has_started = False

    @_serialized
    def start(self, now_ns: int) -> None:
        self._require_time(now_ns)
        if self._armed_at_ns is None:
            raise ControlSafetyError("live control must be armed before it can start")
        if not self.permission_healthy:
            self.fail_closed()
            raise ControlSafetyError("keyboard permission was lost; input released")
        if (
            not self._has_started
            and now_ns - self._armed_at_ns
            > self._seconds_ns(self._limits.arming_timeout_seconds)
        ):
            self.disarm()
            raise ControlSafetyError("live-control arming expired; arm again")
        self._check_session_limit(now_ns)
        self._running_at_ns = now_ns
        if self._session_started_ns is None:
            self._session_started_ns = now_ns
        self._has_started = True
        self._heartbeat_ns = now_ns

    @_serialized
    def heartbeat(self, now_ns: int) -> None:
        self.tick(now_ns)
        if self.running:
            self._heartbeat_ns = now_ns

    @_serialized
    def tap(
        self, now_ns: int, decision_deadline_ns: int, *, clock_ns: Callable[[], int] | None = None,
    ) -> None:
        now_ns = self._validate_dispatch(now_ns, decision_deadline_ns, clock_ns)
        if self.held:
            return
        self._rate_limit(now_ns)
        try:
            self._backend.press_action()
        except Exception:
            self.fail_closed()
            raise
        self._pressed_at_ns = now_ns
        self._release_due_ns = now_ns + int(self._limits.tap_duration_ms * 1_000_000.0)

    @_serialized
    def set_held(
        self, held: bool, now_ns: int, decision_deadline_ns: int, *,
        clock_ns: Callable[[], int] | None = None,
    ) -> ActionReceipt | None:
        now_ns = self._validate_dispatch(now_ns, decision_deadline_ns, clock_ns)
        if held == self.held:
            return None
        self._rate_limit(now_ns)
        try:
            if held:
                self._backend.press_action()
                self._pressed_at_ns = now_ns
                self._release_due_ns = None
            else:
                self._release()
            acknowledged = now_ns if clock_ns is None else clock_ns()
            self._require_time(acknowledged)
            if acknowledged < now_ns:
                raise ControlSafetyError("keyboard acknowledgement clock moved backwards")
        except Exception:
            self.fail_closed()
            raise
        return ActionReceipt(now_ns, acknowledged)

    @_serialized
    def tick(self, now_ns: int) -> None:
        self._require_time(now_ns)
        if self._closed:
            return
        if self.running and not self.permission_healthy:
            self.fail_closed()
            raise ControlSafetyError("keyboard permission was lost; input released")
        if self.held and self._pressed_at_ns is not None:
            maximum = int(self._limits.maximum_hold_ms * 1_000_000.0)
            if self._release_due_ns is not None and now_ns >= self._release_due_ns:
                try:
                    self._release()
                except Exception:
                    self.fail_closed()
                    raise
            elif now_ns - self._pressed_at_ns >= maximum:
                self.fail_closed()
                raise ControlSafetyError("maximum action hold exceeded; input released")
        if self.running:
            assert self._session_started_ns is not None and self._heartbeat_ns is not None
            self._check_session_limit(now_ns)
            heartbeat_limit = int(self._limits.heartbeat_timeout_ms * 1_000_000.0)
            if now_ns - self._heartbeat_ns > heartbeat_limit:
                self.fail_closed()
                raise ControlSafetyError("controller heartbeat expired; input released")

    @_serialized
    def pause(self) -> None:
        try:
            self._release()
        except Exception:
            try:
                self._backend.close()
            finally:
                self._closed = True
                self._armed_at_ns = None
            raise
        finally:
            self._running_at_ns = None
            self._heartbeat_ns = None

    @_serialized
    def disarm(self) -> None:
        try:
            self.pause()
        finally:
            self._armed_at_ns = None
            self._session_started_ns = None
            self._has_started = False

    @_serialized
    def fail_closed(self) -> None:
        try:
            self.disarm()
        except Exception:
            pass
        else:
            if self._closed or self.permission_healthy:
                return
        # A press may have reached the compositor before the reply failed.
        try:
            self._backend.close()
        finally:
            self._closed = True

    def close(self) -> None:
        self._closing.set()
        self._close_locked()

    @_serialized
    def _close_locked(self) -> None:
        if self._closed:
            return
        self.fail_closed()
        if self._closed:
            return
        try:
            self._backend.close()
        finally:
            self._closed = True

    def _validate_dispatch(
        self, now_ns: int, deadline_ns: int, clock_ns: Callable[[], int] | None,
    ) -> int:
        self._require_time(now_ns)
        self._require_time(deadline_ns)
        if not self.running:
            raise ControlSafetyError("live control is not running; no input was sent")
        try:
            started = now_ns if clock_ns is None else clock_ns()
            self._check_dispatch_time(started, now_ns, deadline_ns)
            self.tick(started)
            dispatch = started if clock_ns is None else clock_ns()
            self._check_dispatch_time(dispatch, started, deadline_ns)
        except Exception:
            if self.armed or self.running:
                self.fail_closed()
            raise
        return dispatch

    def _check_dispatch_time(self, timestamp: int, previous: int, deadline_ns: int) -> None:
        self._require_time(timestamp)
        if self._closing.is_set():
            raise ControlSafetyError("keyboard control is closing; input released")
        if timestamp < previous:
            raise ControlSafetyError("keyboard dispatch clock moved backwards; input released")
        if timestamp > deadline_ns:
            raise ControlSafetyError("planner decision is stale; input released")

    def _check_session_limit(self, now_ns: int) -> None:
        limit = self._seconds_ns(self._limits.maximum_session_seconds)
        if self._session_started_ns is not None and now_ns - self._session_started_ns > limit:
            self.fail_closed()
            raise ControlSafetyError("maximum live-control session expired; input released")

    def _rate_limit(self, now_ns: int) -> None:
        cutoff = now_ns - 1_000_000_000
        while self._actions and self._actions[0] <= cutoff:
            self._actions.popleft()
        if len(self._actions) >= self._limits.maximum_actions_per_second:
            self.fail_closed()
            raise ControlSafetyError("action rate limit exceeded; input released")
        self._actions.append(now_ns)

    def _release(self) -> None:
        try:
            self._backend.release_action()
        finally:
            self._pressed_at_ns = None
            self._release_due_ns = None

    @staticmethod
    def _require_time(value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("control timestamps must be non-negative integers")

    @staticmethod
    def _seconds_ns(value: float) -> int:
        return int(value * 1_000_000_000.0)
