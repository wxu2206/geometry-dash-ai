"""Central live-runtime safety supervisor and mode-specific controller routing."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from time import monotonic_ns

from geometry_dash_ai.app.models import (
    DashboardSnapshot,
    Readiness,
    has_fresh_mode_evidence,
    readiness_from_snapshot,
)
from geometry_dash_ai.app.state import ApplicationStateMachine, AppState
from geometry_dash_ai.control.backend import ActionBackend
from geometry_dash_ai.control.guarded import (
    ControlLimits,
    ControlSafetyError,
    GuardedActionController,
)
from geometry_dash_ai.learning import PhysicsCalibration
from geometry_dash_ai.physics import CubePhysicsParameters
from geometry_dash_ai.physics.ship import (
    MAX_SHIP_PENDING_EDGES,
    ShipInputEdge,
    ShipInputState,
    ShipPhysicsParameters,
    ShipState,
)
from geometry_dash_ai.planning import CubePlannerConfig
from geometry_dash_ai.planning.ship import ShipDecision, plan_ship_action
from geometry_dash_ai.telemetry import RunHistoryStore, RunSummary
from geometry_dash_ai.vision.models import PlayerMode
from geometry_dash_ai.vision.pipeline import PerceptionSnapshot
from geometry_dash_ai.vision.planner_preview import preview_cube_plan
from geometry_dash_ai.vision.run_state import RunObservation, RunPhase, VisualRunStateObserver
from geometry_dash_ai.vision.shadow import ShadowDecision


@dataclass(frozen=True, slots=True)
class SupervisorLimits:
    decision_maximum_age_ms: float = 100.0
    maximum_attempts: int = 25
    retry_cooldown_seconds: float = 1.0

    def __post_init__(self) -> None:
        if not 20.0 <= self.decision_maximum_age_ms <= 500.0:
            raise ValueError("decision age limit is invalid")
        if not 1 <= self.maximum_attempts <= 200:
            raise ValueError("attempt limit is invalid")
        if not 0.25 <= self.retry_cooldown_seconds <= 10.0:
            raise ValueError("retry cooldown is invalid")


@dataclass(frozen=True, slots=True)
class _ShipCommand:
    dispatched_ns: int
    notified_ns: int
    held: bool


class _ShipInputTimeline:
    """Reconstruct modeled input at a capture timestamp within one ship segment."""

    def __init__(self, latency_seconds: float, *, settled_ns: int = 0) -> None:
        self.latency_ns = int(latency_seconds * 1_000_000_000)
        self.settled_ns = settled_ns
        self._pending: deque[_ShipCommand] = deque()
        self._effective_held = False
        self._last_command: _ShipCommand | None = None
        self._last_frame_ns: int | None = None

    @property
    def commanded_held(self) -> bool:
        return self._pending[-1].held if self._pending else self._effective_held

    def observe(self, frame_ns: int, controller_held: bool) -> ShipInputState | None:
        if (
            frame_ns < self.settled_ns
            or (self._last_command is not None and frame_ns < self._last_command.notified_ns)
            or (self._last_frame_ns is not None and frame_ns <= self._last_frame_ns)
            or controller_held is not self.commanded_held
        ):
            return None
        self._last_frame_ns = frame_ns
        while self._pending and self._pending[0].dispatched_ns + self.latency_ns <= frame_ns:
            self._effective_held = self._pending.popleft().held
        return ShipInputState(
            self._effective_held,
            self.commanded_held,
            tuple(
                ShipInputEdge(
                    (command.dispatched_ns + self.latency_ns - frame_ns) / 1e9, command.held,
                )
                for command in self._pending
            ),
        )

    def record(self, dispatched_ns: int, notified_ns: int, held: bool) -> None:
        if dispatched_ns > notified_ns or (
            self._last_command is not None and dispatched_ns < self._last_command.notified_ns
        ):
            raise RuntimeError("ship input timing moved backwards")
        if held is self.commanded_held:
            raise RuntimeError("ship input edge disagrees with the guarded controller")
        command = _ShipCommand(dispatched_ns, notified_ns, held)
        if self._pending and dispatched_ns == self._pending[-1].dispatched_ns:
            self._pending.pop()
        else:
            if len(self._pending) >= MAX_SHIP_PENDING_EDGES:
                raise RuntimeError("ship pending input exceeds bounds")
            self._pending.append(command)
        self._last_command = command


class RuntimeSupervisor:
    """Own lifecycle, readiness, planning, action scheduling, and cleanup."""

    def __init__(
        self,
        *,
        setup_complete: bool,
        limits: SupervisorLimits | None = None,
        run_history: RunHistoryStore | None = None,
        physics_ready: bool = True,
        cube_physics: CubePhysicsParameters | None = None,
        cube_planner: CubePlannerConfig | None = None,
        action_latency_seconds: float = 0.04,
        ship_response_latency_seconds: float = 0.0,
        planning_clock_ns: Callable[[], int] | None = None,
    ) -> None:
        self.state = ApplicationStateMachine()
        self.limits = limits or SupervisorLimits()
        self.state.transition(
            AppState.READY if setup_complete else AppState.SETUP_REQUIRED,
            "configuration validated" if setup_complete else "first-run setup is required",
        )
        self._controller: GuardedActionController | None = None
        self._run_history = run_history
        self._physics_ready = physics_ready
        self._cube_physics = cube_physics or CubePhysicsParameters()
        self._cube_planner = cube_planner or CubePlannerConfig()
        if not 0.0 <= action_latency_seconds <= 0.5:
            raise ValueError("action latency is outside bounds")
        self._action_latency_seconds = action_latency_seconds
        self._ship_physics = ShipPhysicsParameters(
            response_latency_seconds=ship_response_latency_seconds,
        )
        self._ship_input = _ShipInputTimeline(ship_response_latency_seconds)
        self._planning_clock_ns = planning_clock_ns or monotonic_ns
        self._run_observer = VisualRunStateObserver()
        self._attempt = 0
        self._last_mode = PlayerMode.UNKNOWN
        self._last_planner_ns: int | None = None
        self._planner_hz = 0.0
        self._planner_confidence = 0.0
        self._predicted_action = "NONE"
        self._risk = "unknown"
        self._last_error: str | None = None
        self._last_death_ns: int | None = None
        self._retry_started_ns: int | None = None
        self._attempt_started_ns: int | None = None
        self._cube_shadow: ShadowDecision | None = None
        self._ship_shadow: ShipDecision | None = None

    @property
    def controller(self) -> GuardedActionController | None:
        return self._controller

    def begin_capture(self) -> None:
        self.state.transition(AppState.CAPTURE_CONNECTING, "requesting capture permission")

    def setup_completed(self) -> None:
        if self.state.state is not AppState.SETUP_REQUIRED:
            raise RuntimeError("setup completion is only valid during first-run setup")
        self.state.transition(AppState.READY, "validated local configuration saved")

    def capture_ready(self) -> None:
        self.state.transition(AppState.OBSERVING, "capture stream is healthy")

    def enter_shadow(self) -> None:
        self.state.transition(AppState.SHADOW, "shadow mode selected")

    def attach_control(self, backend: ActionBackend, limits: ControlLimits | None = None) -> None:
        if self.state.state is not AppState.SHADOW:
            raise RuntimeError("live-control permission may only be requested from Shadow mode")
        if self._controller is not None:
            if self._controller.permission_healthy:
                raise RuntimeError("live-control permission is already attached")
            self._controller.close()
        self.state.transition(AppState.CONTROL_PERMISSION, "requesting keyboard-only permission")
        if not backend.permission_granted or not backend.healthy:
            backend.close()
            self.state.transition(AppState.SHADOW, "keyboard permission was not granted")
            raise RuntimeError("keyboard permission was not granted; no input was enabled")
        self._controller = GuardedActionController(backend, limits)
        self.state.transition(AppState.SHADOW, "keyboard permission granted; not armed")

    def arm(self, now_ns: int, readiness: Readiness) -> None:
        if self.state.state is not AppState.SHADOW or self._controller is None:
            raise RuntimeError("Shadow mode and keyboard permission are required before arming")
        if not readiness.ready:
            raise RuntimeError(f"live readiness failed: {', '.join(readiness.failures)}")
        self._controller.arm(now_ns)
        self.state.transition(AppState.CONTROL_PERMISSION, "arming requested")
        self.state.transition(AppState.ARMED, "live AI armed; waiting for explicit start")

    def readiness(self, snapshot: PerceptionSnapshot, now_ns: int) -> Readiness:
        readiness = readiness_from_snapshot(
            snapshot,
            now_ns,
            control_healthy=(
                self._controller is not None and self._controller.permission_healthy
            ),
            physics_ready=self._physics_ready,
            planner_healthy=True,
            maximum_frame_age_ms=self.limits.decision_maximum_age_ms,
        )
        return replace(readiness, mode=readiness.mode and has_fresh_mode_evidence(snapshot))

    def start(self, now_ns: int) -> None:
        if self.state.state is not AppState.ARMED or self._controller is None:
            raise RuntimeError("live AI is not armed")
        self._start_armed_controller(now_ns)
        self._attempt += 1
        self._attempt_started_ns = now_ns
        self.state.transition(AppState.RUNNING, "explicit live AI start")

    def process(
        self,
        snapshot: PerceptionSnapshot,
        now_ns: int | None = None,
        *,
        completion_visual_cue: bool = False,
    ) -> tuple[Readiness, RunObservation]:
        try:
            now = self._clock_ns() if now_ns is None else now_ns
        except Exception as exc:
            self._fail_closed(f"controller clock error: {exc}")
            raise
        controller_healthy = (
            self._controller is not None and self._controller.running
            and self._controller.permission_healthy
        )
        readiness = readiness_from_snapshot(
            snapshot,
            now,
            control_healthy=controller_healthy,
            physics_ready=self._physics_ready,
            planner_healthy=True,
            maximum_frame_age_ms=self.limits.decision_maximum_age_ms,
        )
        run = self._run_observer.update(snapshot, completion_visual_cue=completion_visual_cue)
        if self.state.state is AppState.RETRYING:
            assert self._controller is not None
            self._controller.heartbeat(now)
            if run.phase is RunPhase.ACTIVE:
                self._release_for_ship_timing(now, recovery=True)
                self._attempt += 1
                self._attempt_started_ns = now
                self._retry_started_ns = None
                self.state.transition(AppState.RUNNING, "visual restart confirmed")
            elif (
                self._retry_started_ns is not None
                and now - self._retry_started_ns > 3_000_000_000
            ):
                self._controller.pause()
                self._last_error = "visual retry confirmation timed out"
                self.state.transition(AppState.PAUSED, "visual retry confirmation timed out")
            return readiness, run
        if self.state.state is not AppState.RUNNING:
            return readiness, run
        assert self._controller is not None
        if run.phase is RunPhase.COMPLETE:
            self._clear_ship_input()
            self._controller.disarm()
            self._record_run(snapshot, now, "complete", None)
            self.state.transition(AppState.COMPLETED, "visual completion confirmed")
            return readiness, run
        if run.phase is RunPhase.DEAD:
            self._clear_ship_input()
            self._controller.pause()
            self._last_death_ns = now
            self._record_run(
                snapshot,
                now,
                "dead",
                None if run.death_cause is None else run.death_cause.value,
            )
            self.state.transition(AppState.DEAD, "visual death confirmed")
            return readiness, run
        if not readiness.ready:
            self._fail_closed(f"live readiness lost: {', '.join(readiness.failures)}")
            return readiness, run
        try:
            if not has_fresh_mode_evidence(snapshot):
                # A portal can change the raw mode before the tracker settles.
                self._release_for_ship_timing(now, recovery=True)
                self._last_mode = PlayerMode.UNKNOWN
                self._predicted_action = "WAIT FOR CURRENT PLAYER MODE"
                self._risk = "unknown"
                return replace(readiness, mode=False), run
            self._controller.heartbeat(self._plan_and_dispatch(snapshot, now))
        except Exception as exc:
            self._fail_closed(f"controller/planner error: {exc}")
        return readiness, run

    def set_physics_ready(self, ready: bool) -> None:
        self._physics_ready = bool(ready)

    def set_cube_calibration(self, calibration: PhysicsCalibration) -> None:
        self._cube_physics = CubePhysicsParameters(
            gravity=calibration.gravity,
            jump_velocity=calibration.jump_velocity,
            horizontal_speed=calibration.horizontal_speed,
            collision_width=calibration.collision_width,
            collision_height=calibration.collision_height,
        )
        self._action_latency_seconds = calibration.action_latency_seconds
        self._physics_ready = calibration.sample_count > 0

    @property
    def cube_shadow(self) -> ShadowDecision | None:
        return self._cube_shadow

    @property
    def ship_shadow(self) -> ShipDecision | None:
        return self._ship_shadow

    def plan_shadow(self, snapshot: PerceptionSnapshot) -> None:
        """Update planner diagnostics without crossing the action boundary."""
        if self.state.state not in {AppState.SHADOW, AppState.ARMED, AppState.PAUSED}:
            return
        started = self._clock_ns()
        player = snapshot.tracked_player
        if player.mode is PlayerMode.CUBE:
            cube_decision = preview_cube_plan(
                snapshot,
                self._cube_physics,
                self._cube_planner,
            )
            self._cube_shadow = ShadowDecision(
                cube_decision,
                snapshot.frame.sequence,
                snapshot.frame.timestamp_ns,
            )
            self._ship_shadow = None
            if cube_decision is not None:
                self._planner_confidence = cube_decision.confidence
                self._predicted_action = self._cube_shadow.recommendation
                self._risk = (
                    "collision" if cube_decision.predicted_collision else "safe"
                )
        elif player.mode is PlayerMode.SHIP:
            ship_decision = self._ship_decision(snapshot)
            self._ship_shadow = ship_decision
            self._cube_shadow = None
            self._planner_confidence = ship_decision.confidence
            self._predicted_action = "HOLD" if ship_decision.hold else "RELEASE"
            self._risk = "collision" if ship_decision.all_candidates_unsafe else "safe"
        else:
            self._cube_shadow = None
            self._ship_shadow = None
            self._planner_confidence = 0.0
            self._predicted_action = "NO RECOMMENDATION"
            self._risk = "unknown"
        self._update_planner_rate(started)

    def retry(self, now_ns: int) -> None:
        if self.state.state is not AppState.DEAD or self._controller is None:
            raise RuntimeError("retry requires a visually confirmed death")
        if self._attempt >= self.limits.maximum_attempts:
            self._controller.disarm()
            self.state.transition(AppState.SHADOW, "attempt limit reached; re-arm explicitly")
            raise RuntimeError("attempt limit reached")
        if self._last_death_ns is None or now_ns - self._last_death_ns < int(
            self.limits.retry_cooldown_seconds * 1_000_000_000.0
        ):
            raise RuntimeError("retry cooldown has not elapsed")
        if not self._controller.permission_healthy:
            raise RuntimeError("retry requires healthy keyboard permission")
        self.state.transition(AppState.RETRYING, "visual reset action requested")
        self._run_observer.reset_for_retry()
        self._controller.start(now_ns)
        self._controller.tap(now_ns, now_ns + 50_000_000)
        self._controller.heartbeat(now_ns)
        self._retry_started_ns = now_ns

    def maybe_retry(self, now_ns: int) -> bool:
        """Retry only after visual death, cooldown, and within the attempt limit."""
        if self.state.state is not AppState.DEAD or self._last_death_ns is None:
            return False
        if self._controller is None or not self._controller.permission_healthy:
            return False
        if self._attempt >= self.limits.maximum_attempts:
            assert self._controller is not None
            self._controller.disarm()
            self._last_error = "attempt limit reached"
            self.state.transition(AppState.SHADOW, "attempt limit reached; re-arm explicitly")
            return False
        cooldown = int(self.limits.retry_cooldown_seconds * 1_000_000_000.0)
        if now_ns - self._last_death_ns < cooldown:
            return False
        self.retry(now_ns)
        return True

    def pause(self, reason: str = "user paused live AI") -> None:
        if self._controller is not None:
            was_running = self._controller.running
            self._clear_ship_input(self._ship_input.settled_ns)
            self._controller.pause()
            if was_running:
                self._clear_ship_input(self._clock_ns() + self._ship_input.latency_ns)
        if self.state.state is AppState.RUNNING:
            self.state.transition(AppState.PAUSED, reason)

    def resume(self, now_ns: int) -> None:
        if self.state.state is not AppState.PAUSED or self._controller is None:
            raise RuntimeError("live AI is not paused")
        self._start_armed_controller(now_ns)
        self.state.transition(AppState.RUNNING, "user resumed live AI")

    def _start_armed_controller(self, now_ns: int) -> None:
        assert self._controller is not None
        try:
            self._controller.start(now_ns)
        except ControlSafetyError as exc:
            if not self._controller.armed:
                self._clear_ship_input()
                target = (
                    AppState.SHADOW if self._controller.permission_healthy else AppState.DEGRADED
                )
                self.state.transition(target, str(exc))
            raise

    def emergency_stop(self) -> None:
        self._clear_ship_input()
        try:
            if self._controller is not None:
                self._controller.close()
        finally:
            self.state.stop("EMERGENCY STOP")

    def degrade(self, reason: str) -> None:
        self._clear_ship_input()
        if self._controller is not None:
            self._controller.fail_closed()
        current = self.state.state
        if current in {
            AppState.CAPTURE_CONNECTING,
            AppState.OBSERVING,
            AppState.SHADOW,
            AppState.ARMED,
            AppState.RUNNING,
            AppState.PAUSED,
            AppState.RETRYING,
        }:
            self.state.transition(AppState.DEGRADED, reason)
        self._last_error = reason

    def close(self) -> None:
        self._clear_ship_input()
        try:
            if self._controller is not None:
                self._controller.close()
        finally:
            self.state.stop("application shutdown")

    def check_control_deadlines(self, now_ns: int) -> None:
        """Release expired input even when no new observation can be processed."""
        if self._controller is not None:
            try:
                self._controller.tick(now_ns)
            except Exception as exc:
                self.degrade(f"controller watchdog: {exc}")

    def dashboard(self, snapshot: PerceptionSnapshot | None = None) -> DashboardSnapshot:
        player = None if snapshot is None else snapshot.tracked_player
        geometry = None if snapshot is None else snapshot.fused_geometry
        perception_fps = 0.0 if snapshot is None else snapshot.metrics.processing_fps
        latency = 0.0 if snapshot is None else snapshot.metrics.processing_latency_ms
        if self._controller is not None and self._controller.running:
            control_status = "running"
        elif self._controller is not None and self._controller.permission_healthy:
            control_status = (
                "permission granted — armed"
                if self.state.state is AppState.ARMED
                else "permission granted — not armed"
            )
        else:
            control_status = "not granted"
        return DashboardSnapshot(
            status=self.state.state.value.upper(),
            capture_status="healthy" if snapshot is not None else "not connected",
            control_status=control_status,
            ai_mode=self.state.state.value,
            game_mode="unknown" if player is None else player.mode.value,
            attempt=self._attempt,
            capture_fps=0.0,
            perception_fps=perception_fps,
            planner_hz=self._planner_hz,
            latency_ms=latency,
            player_confidence=0.0 if player is None else player.confidence,
            geometry_confidence=0.0 if geometry is None else geometry.confidence,
            planner_confidence=self._planner_confidence,
            physics_ready=self._physics_ready,
            predicted_action=self._predicted_action,
            risk=self._risk,
            last_error=self._last_error,
        )

    def _plan_and_dispatch(self, snapshot: PerceptionSnapshot, now_ns: int) -> int:
        assert self._controller is not None
        mode = snapshot.tracked_player.mode
        if self._last_mode is not mode:
            self._release_for_ship_timing(
                now_ns,
                recovery=self._controller.held or (
                    bool(self._ship_input.latency_ns) and self._last_mode is not PlayerMode.UNKNOWN
                ),
            )
            self._last_mode = mode
        frame_ns = snapshot.frame.timestamp_ns
        age_limit_ns = int(self.limits.decision_maximum_age_ms * 1_000_000.0)
        deadline = frame_ns + age_limit_ns
        started = self._clock_ns()
        if not frame_ns <= started <= deadline:
            raise RuntimeError("planner missed its real-time deadline")
        should_tap = False
        desired_hold: bool | None = None
        if mode is PlayerMode.CUBE:
            cube_decision = preview_cube_plan(
                snapshot,
                self._cube_physics,
                self._cube_planner,
            )
            if cube_decision is None:
                raise RuntimeError("cube planner has no reliable decision")
            self._cube_shadow = ShadowDecision(
                cube_decision,
                snapshot.frame.sequence,
                snapshot.frame.timestamp_ns,
            )
            self._ship_shadow = None
            self._planner_confidence = cube_decision.confidence
            self._risk = (
                "collision" if cube_decision.predicted_collision is not None else "safe"
            )
            latency_frames = round(
                self._action_latency_seconds / self._cube_physics.time_step
            )
            if (
                cube_decision.selected_candidate.trajectory.samples[0].grounded
                and cube_decision.jump_delay_frames is not None
                and cube_decision.jump_delay_frames <= latency_frames
            ):
                should_tap = True
                self._predicted_action = (
                    "JUMP NOW"
                    if cube_decision.jump_delay_frames == 0
                    else f"JUMP NOW (latency for +{cube_decision.jump_delay_frames})"
                )
            else:
                self._predicted_action = (
                    "WAIT"
                    if cube_decision.jump_delay_frames is None
                    else f"JUMP +{cube_decision.jump_delay_frames} frames"
                )
        elif mode is PlayerMode.SHIP:
            controls = self._ship_input.observe(frame_ns, self._controller.held)
            if controls is None:
                self._ship_shadow = None
                self._cube_shadow = None
                self._planner_confidence = 0.0
                self._predicted_action = "WAIT FOR FRESH SHIP INPUT TIMING"
                self._risk = "unknown"
                return self._release_for_ship_timing(
                    started, recovery=frame_ns >= self._ship_input.settled_ns,
                )
            ship_decision = self._ship_decision(
                snapshot, input_state=controls, command_start_seconds=(started - frame_ns) / 1e9,
            )
            self._ship_shadow = ship_decision
            self._cube_shadow = None
            desired_hold = ship_decision.hold
            self._planner_confidence = ship_decision.confidence
            self._predicted_action = "HOLD" if ship_decision.hold else "RELEASE"
            self._risk = "collision" if ship_decision.all_candidates_unsafe else "safe"
        else:
            raise RuntimeError("unknown game mode")
        finished = self._update_planner_rate(started)
        if finished - started > age_limit_ns or finished > deadline:
            raise RuntimeError("planner missed its real-time deadline")
        if should_tap:
            self._controller.tap(finished, deadline, clock_ns=self._clock_ns)
        elif desired_hold is not None:
            return self._dispatch_ship_command(desired_hold, finished, deadline)
        return finished

    def _dispatch_ship_command(self, held: bool, decision_ns: int, deadline_ns: int) -> int:
        assert self._controller is not None
        receipt = self._controller.set_held(held, decision_ns, deadline_ns, clock_ns=self._clock_ns)
        if receipt is None:
            return decision_ns
        if receipt.acknowledged_ns > deadline_ns:
            raise RuntimeError("ship input notification exceeded the decision deadline")
        # A successful backend notification is a receipt. The estimated effect
        # comes from dispatch time plus the configured response delay.
        self._ship_input.record(receipt.dispatch_ns, receipt.acknowledged_ns, held)
        return receipt.acknowledged_ns

    def _release_for_ship_timing(self, now_ns: int, *, recovery: bool) -> int:
        assert self._controller is not None
        self._controller.set_held(False, now_ns, now_ns)
        if not recovery:
            return now_ns
        released_ns = self._clock_ns()
        if released_ns < now_ns:
            raise RuntimeError("ship release clock moved backwards")
        settled_ns = max(self._ship_input.settled_ns, released_ns + self._ship_input.latency_ns)
        self._clear_ship_input(settled_ns)
        return released_ns

    def _clear_ship_input(self, settled_ns: int = 0) -> None:
        self._ship_input = _ShipInputTimeline(
            self._ship_physics.response_latency_seconds, settled_ns=settled_ns,
        )

    def _update_planner_rate(self, started_ns: int) -> int:
        finished = self._clock_ns()
        if self._last_planner_ns is not None and finished > self._last_planner_ns:
            self._planner_hz = 1_000_000_000.0 / (finished - self._last_planner_ns)
        self._last_planner_ns = finished
        if finished < started_ns:
            raise RuntimeError("planner clock moved backwards")
        return finished

    def _clock_ns(self) -> int:
        value = self._planning_clock_ns()
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RuntimeError("planner clock returned an invalid timestamp")
        return value

    def _ship_decision(
        self, snapshot: PerceptionSnapshot, *, input_state: ShipInputState | None = None,
        command_start_seconds: float = 0.0,
    ) -> ShipDecision:
        player = snapshot.tracked_player
        if player.bounds is None or snapshot.local_geometry is None:
            raise RuntimeError("ship planner lacks player or geometry")
        state = ShipState(
            0.0,
            0.0,
            max(20.0, player.vx - snapshot.scroll.speed_px_s),
            -player.vy,
            player.bounds.width,
            player.bounds.height,
            input_state is not None and input_state.effective_held,
            player.confidence,
        )
        return plan_ship_action(
            state, snapshot.local_geometry, self._ship_physics, input_state=input_state,
            command_start_seconds=command_start_seconds,
        )

    def _fail_closed(self, reason: str) -> None:
        self._last_error = reason
        self._clear_ship_input()
        if self._controller is not None:
            self._controller.fail_closed()
        if self.state.state is AppState.RUNNING:
            self.state.transition(AppState.DEGRADED, reason)

    def _record_run(
        self,
        snapshot: PerceptionSnapshot,
        ended_ns: int,
        outcome: str,
        cause: str | None,
    ) -> None:
        if self._run_history is None or self._attempt_started_ns is None:
            return
        try:
            self._run_history.append(
                RunSummary(
                    self._attempt,
                    self._attempt_started_ns,
                    ended_ns,
                    outcome,
                    snapshot.tracked_player.mode.value,
                    cause,
                    self._planner_confidence,
                    0,
                )
            )
        except (OSError, ValueError) as exc:
            self._last_error = f"run summary could not be saved: {exc}"
