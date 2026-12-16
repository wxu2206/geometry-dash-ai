"""Loopback-only browser UI for the local usable-alpha application.

The active Bazzite Python may be built without Tk. This presentation layer uses
only the standard library, binds an ephemeral listener to ``127.0.0.1``, and
contains no external assets, remote API, or browser-launch side effect.
"""

# ruff: noqa: E501

from __future__ import annotations

import json
import secrets
import threading
from collections import deque
from contextlib import suppress
from dataclasses import asdict, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import ceil
from pathlib import Path
from socket import SHUT_RDWR, socket
from time import monotonic, monotonic_ns
from typing import Any, ClassVar, cast

import numpy as np

from geometry_dash_ai.app.doctor import run_doctor
from geometry_dash_ai.app.ipc import LocalRuntimeFiles
from geometry_dash_ai.app.state import AppState
from geometry_dash_ai.app.supervisor import RuntimeSupervisor, SupervisorLimits
from geometry_dash_ai.app.ui_model import ButtonState, buttons_for, prominent_status
from geometry_dash_ai.capture import (
    CaptureRegion,
    FrameSource,
    MssFrameSource,
    PipeWirePortalFrameSource,
    SyntheticFrameSource,
)
from geometry_dash_ai.config.persistence import save_local_config
from geometry_dash_ai.config.settings import AppConfig
from geometry_dash_ai.control import (
    ActionBackend,
    ControlLimits,
    GuardedActionController,
    KdeRemoteDesktopActionBackend,
    MockActionBackend,
)
from geometry_dash_ai.learning import CalibrationStore, VisualCubeCalibrationCollector
from geometry_dash_ai.physics import CubePhysicsParameters
from geometry_dash_ai.planning import CubePlannerConfig
from geometry_dash_ai.safe_io import remove_local_files
from geometry_dash_ai.telemetry import RunHistoryStore
from geometry_dash_ai.ui.overlay import render_debug_overlay
from geometry_dash_ai.ui.viewer import scale_preview
from geometry_dash_ai.vision.__main__ import build_pipeline
from geometry_dash_ai.vision.pipeline import PerceptionSnapshot
from geometry_dash_ai.vision.run_state import detect_completion_visual_cue

LOOPBACK_HOST = "127.0.0.1"
MAX_REQUEST_BYTES = 4_096
MAX_PREVIEW_BYTES = 4 * 1024 * 1024
_MAX_HTTP_WORKERS = 16
_HTTP_IDLE_SECONDS = 2.0
_CONTROL_POLL_SECONDS = 0.01
_LIVE_COUNTDOWN_NS = 3_000_000_000
_LIVE_ACTIONS = {"arm": "Arming", "start": "Starting", "resume": "Resuming"}


class AlphaUiUnavailable(RuntimeError):
    """Presentation startup failed; retained as a public error category."""


class _LoopbackServer(ThreadingHTTPServer):
    """Fixed loopback listener. Request workers are joined at shutdown."""

    daemon_threads = False
    allow_reuse_address = False

    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler]) -> None:
        self._connections: set[socket] = set()
        self._connections_lock = threading.Lock()
        super().__init__(address, handler)

    def process_request(
        self, request: socket | tuple[bytes, socket], client_address: tuple[str, int],
    ) -> None:
        connection = cast(socket, request)  # ThreadingHTTPServer uses stream sockets.
        with self._connections_lock:
            if len(self._connections) >= _MAX_HTTP_WORKERS:
                self.shutdown_request(connection)
                return
            self._connections.add(connection)
        try:
            super().process_request(request, client_address)
        except BaseException:
            with self._connections_lock:
                self._connections.discard(connection)
            raise

    def process_request_thread(
        self, request: socket | tuple[bytes, socket], client_address: tuple[str, int],
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._connections_lock:
                self._connections.discard(cast(socket, request))

    def server_close(self) -> None:
        with self._connections_lock:
            for connection in self._connections:
                with suppress(OSError):
                    connection.shutdown(SHUT_RDWR)
        super().server_close()


class AlphaLocalWebApplication:
    """Run the alpha supervisor with a local browser dashboard."""

    def __init__(
        self,
        config: AppConfig,
        project_root: Path,
        runtime_files: LocalRuntimeFiles | None = None,
    ) -> None:
        self._project_root = project_root.resolve()
        self._calibration_store = CalibrationStore(self._project_root)
        self._run_history = RunHistoryStore(self._project_root)
        self._configure_runtime(
            config, setup_complete=(self._project_root / "config" / "local.toml").exists(),
            load_saved_calibration=True,
        )
        self._supervisor_lock = threading.RLock()
        try:
            self._runtime_files = runtime_files or LocalRuntimeFiles()
        except OSError as exc:
            raise AlphaUiUnavailable(
                "could not create user-local emergency-stop files under XDG_RUNTIME_DIR"
            ) from exc
        self._stop = threading.Event()
        self._capture_cancel = threading.Event()
        self._calibration_lock = threading.Lock()
        self._resetting = False
        self._worker: threading.Thread | None = None
        self._control_watchdog: threading.Thread | None = None
        self._control_request_pending = False
        self._live_countdown: tuple[str, int] | None = None
        self._source: FrameSource | None = None
        self._latest: deque[tuple[PerceptionSnapshot, np.ndarray[Any, Any]]] = deque(maxlen=1)
        self._latest_lock = threading.Lock()
        self._last_snapshot: PerceptionSnapshot | None = None
        self._last_error: str | None = None
        self._token = secrets.token_urlsafe(32)
        self._server: _LoopbackServer | None = None
        self._serving = False

    def _configure_runtime(
        self, config: AppConfig, *, setup_complete: bool, load_saved_calibration: bool = False,
    ) -> None:
        self._config = config
        self._calibration = VisualCubeCalibrationCollector(
            self._calibration_store,
            minimum_samples=config.calibration.minimum_observations,
            learning_rate=config.calibration.learning_rate,
            load_saved=load_saved_calibration,
        )
        self._supervisor = RuntimeSupervisor(
            setup_complete=setup_complete,
            limits=SupervisorLimits(
                maximum_attempts=config.control.maximum_attempts,
                retry_cooldown_seconds=config.control.retry_cooldown_seconds,
            ),
            run_history=self._run_history,
            physics_ready=self._calibration.ready,
            cube_physics=CubePhysicsParameters(
                gravity=self._calibration.current.gravity,
                jump_velocity=self._calibration.current.jump_velocity,
                horizontal_speed=self._calibration.current.horizontal_speed,
                collision_width=self._calibration.current.collision_width,
                collision_height=self._calibration.current.collision_height,
            ),
            cube_planner=CubePlannerConfig(
                horizon_seconds=config.planning.horizon_seconds,
                maximum_jump_delay_frames=config.planning.maximum_jump_delay_frames,
                delay_increment_frames=config.planning.delay_increment_frames,
                maximum_candidates=config.planning.maximum_candidates,
                maximum_obstacles=config.planning.maximum_obstacles,
                robustness_window_frames=config.planning.robustness_window_frames,
                uncertainty_weight=min(1_000.0, config.planning.uncertainty_weight * 400.0),
            ),
            ship_response_latency_seconds=config.control.ship_response_latency_seconds,
            action_latency_seconds=self._calibration.current.action_latency_seconds,
        )

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("local UI server has not been started")
        host, port = self._server.server_address[:2]
        if host != LOOPBACK_HOST:
            raise RuntimeError("refusing a non-loopback UI address")
        return f"http://{host}:{port}/"

    def start_server(self) -> str:
        """Start a random-port loopback server; this never opens a browser."""
        if self._server is None:
            try:
                self._server = _LoopbackServer((LOOPBACK_HOST, 0), self._handler_type())
            except OSError as exc:
                raise AlphaUiUnavailable(
                    "could not bind the local 127.0.0.1 UI server; "
                    "check local socket permissions"
                ) from exc
        return self.url

    def run(self) -> None:
        print(f"Geometry Dash AI local interface: {self.start_server()}")
        print("Open this address in a local browser. Press Ctrl+C to stop safely.")
        assert self._server is not None
        try:
            self._serving = True
            self._server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            print("Stopping Geometry Dash AI.")
        finally:
            self._serving = False
            self.close()

    def close(self) -> None:
        # Release control before joining HTTP workers or tearing down capture.
        self._interrupt_input()
        with self._supervisor_lock:
            self._live_countdown = None
            try:
                self._supervisor.close()
            finally:
                if not self._control_request_pending:
                    self._runtime_files.release_control()
        server = self._server
        self._server = None
        if server is not None:
            if self._serving:
                server.shutdown()
            server.server_close()
        source = self._source
        if source is not None:
            source.close()
        if self._control_watchdog is not None:
            self._control_watchdog.join(timeout=1.0)
        if self._worker is not None:
            self._worker.join(timeout=3.5)

    def status_payload(self) -> dict[str, object]:
        """JSON-safe status; it intentionally contains no pixels or portal tokens."""
        with self._supervisor_lock:
            dashboard = self._supervisor.dashboard(self._last_snapshot)
            buttons = self._buttons()
            resetting = self._resetting and not self._stop.is_set()
            countdown = self._live_countdown if not self._stop.is_set() else None
            setup = _setup_values(self._config)
            if (
                self._config.control.backend == "mock"
                and self._supervisor.state.state in {AppState.ARMED, AppState.RUNNING, AppState.RETRYING}
            ):
                banner = "SIMULATED INPUT"
            else:
                banner = prominent_status(AppState(dashboard.status.lower()))
        source = self._source
        with self._latest_lock:
            preview_available = bool(self._latest)
        result = asdict(dashboard)
        result.update(
            {
                "banner": (
                    "RESETTING LOCAL DATA" if resetting
                    else _countdown_banner(countdown) if countdown is not None
                    else banner
                ),
                "live_countdown": countdown is not None,
                "setup": setup,
                "capture_fps": 0.0 if source is None else round(source.capture_fps, 2),
                "dropped_frames": 0 if source is None else source.dropped_frames,
                "buttons": asdict(buttons),
                "preview_available": preview_available,
                "last_ui_error": self._last_error,
            }
        )
        return result

    def _buttons(self) -> ButtonState:
        controller = self._supervisor.controller
        stopped = self._stop.is_set()
        state = AppState.STOPPED if stopped or self._resetting else self._supervisor.state.state
        buttons = buttons_for(
            state, control_permission=controller is not None and controller.permission_healthy,
        )
        if self._resetting and not stopped:
            return replace(buttons, emergency_stop=True)
        if self._live_countdown is not None:
            return replace(buttons, arm=False, start=False, resume=False)
        return buttons

    def diagnostics_payload(self) -> dict[str, object]:
        return {
            "checks": [asdict(check) for check in run_doctor(self._project_root)],
            "capture_worker": "alive"
            if self._worker is not None and self._worker.is_alive()
            else "stopped",
        }

    def dispatch(self, action: str, payload: dict[str, object]) -> dict[str, object]:
        """Dispatch a fixed allowlist of UI actions, never arbitrary methods."""
        supervisor = self._supervisor
        try:
            if action == "emergency_stop":
                self._emergency_stop()
                return {"ok": True, "status": self.status_payload()}
            button_name = {
                "setup": "setup",
                "reset": "reset",
                "observe": "observe",
                "shadow": "shadow",
                "request_control": "request_control",
                "arm": "arm",
                "start": "start",
                "pause": "pause",
                "resume": "resume",
            }.get(action)
            if button_name is None:
                raise ValueError("unknown local UI action")
            with self._supervisor_lock:
                available = self._buttons()
            if not getattr(available, button_name):
                raise RuntimeError(f"{action} is unavailable in the current application state")
            if action == "setup":
                self._save_setup(payload)
            elif action == "reset":
                self._reset_local(payload)
            elif action == "observe":
                self._start_observe()
            elif action == "shadow":
                with self._supervisor_lock:
                    self._supervisor.enter_shadow()
            elif action == "request_control":
                self._request_control(payload)
            elif action in _LIVE_ACTIONS:
                self._schedule_live_action(action, payload)
            elif action == "pause":
                with self._supervisor_lock:
                    self._supervisor.pause()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            with self._supervisor_lock:
                if action == "reset" or self._supervisor is supervisor:
                    self._last_error = str(exc)
            return {"ok": False, "error": str(exc), "status": self.status_payload()}
        return {"ok": True, "status": self.status_payload()}

    def preview_bmp(self) -> bytes | None:
        """Return only the latest local overlay as a bounded BMP response."""
        image = self._preview_image()
        if image is None:
            return None
        height, width, channels = image.shape
        if channels != 3 or height <= 0 or width <= 0:
            return None
        row_bytes = width * 3
        padded = (row_bytes + 3) & ~3
        payload_size = padded * height
        total_size = 54 + payload_size
        if total_size > MAX_PREVIEW_BYTES:
            return None
        header = bytearray(54)
        header[0:2] = b"BM"
        header[2:6] = total_size.to_bytes(4, "little")
        header[10:14] = (54).to_bytes(4, "little")
        header[14:18] = (40).to_bytes(4, "little")
        header[18:22] = width.to_bytes(4, "little", signed=True)
        header[22:26] = height.to_bytes(4, "little", signed=True)
        header[26:28] = (1).to_bytes(2, "little")
        header[28:30] = (24).to_bytes(2, "little")
        header[34:38] = payload_size.to_bytes(4, "little")
        bgr = np.ascontiguousarray(image[:, :, ::-1])
        if padded == row_bytes:
            return bytes(header) + cast(bytes, bgr.tobytes())
        pixels = bytearray(payload_size)
        for index in range(height):
            start = index * padded
            pixels[start : start + row_bytes] = cast(bytes, bgr[index].tobytes())
        return bytes(header) + bytes(pixels)

    def _preview_image(self) -> np.ndarray[Any, Any] | None:
        with self._latest_lock:
            if not self._latest:
                return None
            image = self._latest[-1][1]
        scale = min(1.0, 900.0 / image.shape[1], 600.0 / image.shape[0])
        try:
            return np.ascontiguousarray(scale_preview(image, scale))
        except ValueError:
            return None

    def _save_setup(self, payload: dict[str, object]) -> None:
        values = {
            key: _payload_int(payload, key)
            for key in (
                "crop_left",
                "crop_top",
                "crop_width",
                "crop_height",
                "target_fps",
                "color_tolerance",
                "maximum_attempts",
            )
        }
        with self._supervisor_lock:
            if not self._buttons().setup:
                raise RuntimeError("setup is unavailable in the current application state")
            candidate = replace(
                self._config,
                capture=replace(
                    self._config.capture,
                    left=values["crop_left"], top=values["crop_top"],
                    width=values["crop_width"], height=values["crop_height"],
                    target_fps=values["target_fps"],
                ),
                vision=replace(self._config.vision, color_tolerance=values["color_tolerance"]),
                control=replace(
                    self._config.control,
                    enabled=_payload_bool(payload, "live_control"),
                    auto_retry=_payload_bool(payload, "auto_retry"),
                    maximum_attempts=values["maximum_attempts"],
                ),
                recording=replace(self._config.recording, enabled=_payload_bool(payload, "recording")),
                calibration=replace(self._config.calibration, enabled=_payload_bool(payload, "calibration")),
            )
            save_local_config(self._project_root, candidate)
            self._config = candidate
            self._supervisor.limits = replace(
                self._supervisor.limits, maximum_attempts=candidate.control.maximum_attempts,
            )
            if self._supervisor.state.state is AppState.SETUP_REQUIRED:
                self._supervisor.setup_completed()

    def _reset_local(self, payload: dict[str, object]) -> None:
        clear_history = payload.get("clear_history", False)
        if not isinstance(clear_history, bool):
            raise ValueError("clear_history must be a boolean")
        with self._supervisor_lock:
            self._poll_control_safety()
            if self._stop.is_set() or self._resetting:
                raise RuntimeError("reset is unavailable in the current application state")
            self._resetting = True
            self._live_countdown = None
        try:
            with self._supervisor_lock:
                self._capture_cancel.set()
                source = self._source
                self._source = None
                self._last_snapshot = None
                self._last_error = None
                with self._latest_lock:
                    self._latest.clear()
                try:
                    self._supervisor.close()
                finally:
                    self._configure_runtime(AppConfig(), setup_complete=False)
                    if self._stop.is_set():
                        self._supervisor.emergency_stop()
            if source is not None:
                source.close()
            # A frame already saving calibration must complete before removing its file.
            with self._calibration_lock:
                if self._stop.is_set():
                    raise RuntimeError("reset interrupted by emergency stop")
                remove_local_files(
                    self._project_root / "config" / "local.toml", self._calibration_store.path,
                )
                if clear_history:
                    self._run_history.clear()
        finally:
            with self._supervisor_lock:
                try:
                    self._poll_control_safety()
                finally:
                    if not self._control_request_pending:
                        self._runtime_files.release_control()
                    self._resetting = False

    def _start_observe(self) -> None:
        with self._supervisor_lock:
            if not self._buttons().observe:
                raise RuntimeError("observe is unavailable in the current application state")
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError("previous capture is still closing")
            self._supervisor.begin_capture()
            self._capture_cancel = threading.Event()
            self._worker = threading.Thread(
                target=self._capture_worker,
                args=(self._capture_cancel, self._config, self._calibration),
                name="gdai-capture",
            )
            self._worker.start()

    def _capture_worker(
        self,
        cancelled: threading.Event,
        config: AppConfig,
        calibration: VisualCubeCalibrationCollector,
    ) -> None:
        source: FrameSource | None = None
        try:
            source = self._make_source(config)
            with self._supervisor_lock:
                if cancelled.is_set() or self._stop.is_set():
                    return
                self._source = source
            pipeline = build_pipeline(config)
            first = True
            interval = 1.0 / config.capture.target_fps
            while not cancelled.is_set() and not self._stop.is_set():
                started = monotonic()
                frame = source.capture_once()
                snapshot = pipeline.process(frame)
                fitted = None
                if config.calibration.enabled:
                    with self._calibration_lock:
                        if cancelled.is_set() or self._stop.is_set():
                            return
                        fitted = calibration.update(snapshot)
                with self._supervisor_lock:
                    self._poll_control_safety()
                    if cancelled.is_set() or self._stop.is_set():
                        return
                    if first:
                        self._supervisor.capture_ready()
                        first = False
                    self._last_snapshot = snapshot
                    if fitted is not None:
                        self._supervisor.set_cube_calibration(fitted)
                    self._supervisor.process(
                        snapshot, completion_visual_cue=detect_completion_visual_cue(frame)
                    )
                    if config.control.auto_retry:
                        self._supervisor.maybe_retry(monotonic_ns())
                    if self._supervisor.state.state in {
                        AppState.SHADOW, AppState.ARMED, AppState.PAUSED,
                    }:
                        self._supervisor.plan_shadow(snapshot)
                    shadow = self._supervisor.cube_shadow
                    ship_shadow = self._supervisor.ship_shadow
                overlay = render_debug_overlay(
                    frame.image, snapshot.tracked_player.bounds, snapshot.fused_geometry, shadow, ship_shadow
                )
                with self._latest_lock:
                    if not cancelled.is_set() and not self._stop.is_set():
                        self._latest.append((snapshot, overlay))
                cancelled.wait(max(0.0, interval - (monotonic() - started)))
        except Exception as exc:
            with self._supervisor_lock:
                if not cancelled.is_set() and not self._stop.is_set():
                    self._supervisor.degrade(f"capture/runtime stopped: {exc}")
                    self._last_error = str(exc)
        finally:
            try:
                if source is not None:
                    source.close()
            finally:
                with self._supervisor_lock:
                    if self._source is source:
                        self._source = None

    def _make_source(self, config: AppConfig) -> FrameSource:
        capture = config.capture
        region = CaptureRegion(capture.left, capture.top, capture.width, capture.height, capture.monitor)
        if capture.backend == "portal":
            return PipeWirePortalFrameSource(region, capture.target_fps)
        if capture.backend == "mss":
            return MssFrameSource(region, capture.target_fps)
        return SyntheticFrameSource(region, (np.zeros((region.height, region.width, 3), dtype=np.uint8),))

    def _request_control(self, payload: dict[str, object]) -> None:
        _require_focus_acknowledgement(payload)
        with self._supervisor_lock:
            if not self._config.control.enabled:
                raise RuntimeError("enable the live-control workflow in Setup first")
            if not self._buttons().request_control:
                raise RuntimeError("keyboard permission cannot be requested in the current state")
            if self._control_request_pending:
                raise RuntimeError("a keyboard permission request is already in progress")
            control = self._config.control
            if control.backend == "portal" and self._config.capture.backend == "synthetic":
                raise RuntimeError("synthetic capture requires the mock input backend")
            self._runtime_files.acquire_control()
            self._control_request_pending = True
            supervisor = self._supervisor
        backend: ActionBackend | None = None
        try:
            with self._supervisor_lock:
                self._poll_control_safety()
                if self._stop.is_set() or self._resetting or supervisor is not self._supervisor:
                    raise RuntimeError("keyboard permission request was cancelled")
                if self._control_watchdog is None:
                    watchdog = threading.Thread(
                        target=self._watch_control, name="gdai-control-watchdog", daemon=True,
                    )
                    watchdog.start()
                    self._control_watchdog = watchdog
            backend = MockActionBackend() if control.backend == "mock" else KdeRemoteDesktopActionBackend()
            with self._supervisor_lock:
                self._poll_control_safety()
                if self._stop.is_set() or self._resetting or supervisor is not self._supervisor:
                    raise RuntimeError("keyboard permission request was cancelled")
                supervisor.attach_control(
                    backend,
                    ControlLimits(
                        control.tap_duration_ms, control.maximum_hold_ms,
                        control.maximum_actions_per_second, control.heartbeat_timeout_ms,
                        control.maximum_session_seconds, control.arming_timeout_seconds,
                    ),
                )
                self._control_request_pending = False
                self._poll_control_safety()
        except Exception:
            try:
                if backend is not None:
                    backend.close()
            finally:
                with self._supervisor_lock:
                    self._runtime_files.release_control()
                    self._control_request_pending = False
            raise

    def _watch_control(self) -> None:
        failure: tuple[GuardedActionController, str] | None = None
        while not self._stop.wait(_CONTROL_POLL_SECONDS):
            if self._stop_if_requested():
                return
            controller = self._supervisor.controller
            if controller is not None:
                try:
                    controller.tick(monotonic_ns())
                except Exception as exc:
                    failure = controller, str(exc)
            if not self._supervisor_lock.acquire(blocking=False):
                continue
            try:
                if failure is not None and failure[0] is self._supervisor.controller:
                    self._supervisor.degrade(f"controller watchdog: {failure[1]}")
                failure = None
                self._finish_live_countdown()
            finally:
                self._supervisor_lock.release()

    def _poll_control_safety(self) -> None:
        """Check the owner-only stop request and input deadlines under the supervisor lock."""
        if not self._stop_if_requested() and self._runtime_files.owns_control:
            self._supervisor.check_control_deadlines(monotonic_ns())

    def _stop_if_requested(self) -> bool:
        if self._stop.is_set():
            return True
        try:
            should_stop = self._runtime_files.consume_stop()
        except (OSError, RuntimeError) as exc:
            self._last_error = f"emergency-stop channel failed: {exc}"
            should_stop = True
        if should_stop:
            self._emergency_stop()
        return should_stop

    def _schedule_live_action(self, action: str, payload: dict[str, object]) -> None:
        _require_focus_acknowledgement(payload)
        with self._supervisor_lock:
            self._poll_control_safety()
            if not self._runtime_files.owns_control or not getattr(self._buttons(), action):
                raise RuntimeError(f"{action} is unavailable in the current application state")
            self._live_countdown = (action, monotonic_ns() + _LIVE_COUNTDOWN_NS)
            self._last_error = None

    def _finish_live_countdown(self) -> None:
        countdown = self._live_countdown
        if countdown is None:
            return
        action, end_ns = countdown
        now = monotonic_ns()
        if now < end_ns:
            return
        self._live_countdown = None
        if self._stop_if_requested() or not getattr(self._buttons(), action):
            return
        try:
            if now - end_ns > self._supervisor.limits.decision_maximum_age_ms * 1_000_000:
                raise RuntimeError("live countdown expired before dispatch")
            snapshot = self._last_snapshot
            if snapshot is None:
                raise RuntimeError("no validated perception snapshot is available")
            readiness = self._supervisor.readiness(snapshot, now)
            if not readiness.ready:
                raise RuntimeError(f"live readiness failed: {', '.join(readiness.failures)}")
            if action == "arm":
                self._supervisor.arm(now, readiness)
            elif action == "start":
                self._supervisor.start(now)
            else:
                self._supervisor.resume(now)
        except (OSError, RuntimeError, ValueError) as exc:
            self._last_error = str(exc)

    def _interrupt_input(self) -> None:
        self._stop.set()
        self._capture_cancel.set()
        controller = self._supervisor.controller
        if controller is not None:
            try:
                controller.close()
            except Exception as exc:
                self._last_error = f"keyboard session cleanup failed: {exc}"

    def _emergency_stop(self) -> None:
        self._interrupt_input()
        with self._supervisor_lock:
            self._live_countdown = None
            try:
                self._supervisor.emergency_stop()
            finally:
                if not self._control_request_pending:
                    self._runtime_files.release_control()

    def _handler_type(self) -> type[BaseHTTPRequestHandler]:
        application = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "GeometryDashAI/0.2"
            sys_version = ""
            timeout = _HTTP_IDLE_SECONDS
            _application: ClassVar[AlphaLocalWebApplication] = application

            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_GET(self) -> None:  # noqa: N802
                if not self._trusted_origin():
                    self._send(HTTPStatus.FORBIDDEN, "text/plain; charset=utf-8", b"forbidden")
                    return
                path = self.path.partition("?")[0]
                if path == "/":
                    self._send(
                        HTTPStatus.OK,
                        "text/html; charset=utf-8",
                        _page(application._token, application._config),
                    )
                    return
                if not self._authorized() or path not in {"/api/status", "/api/preview", "/api/diagnostics"}:
                    self._send(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"not found")
                elif path == "/api/status":
                    self._json(HTTPStatus.OK, application.status_payload())
                elif path == "/api/diagnostics":
                    self._json(HTTPStatus.OK, application.diagnostics_payload())
                else:
                    preview = application.preview_bmp()
                    self._send(
                        HTTPStatus.NO_CONTENT if preview is None else HTTPStatus.OK,
                        "image/bmp" if preview is not None else "text/plain; charset=utf-8",
                        b"" if preview is None else preview,
                    )

            def do_POST(self) -> None:  # noqa: N802
                if not self._trusted_origin():
                    self._send(HTTPStatus.FORBIDDEN, "text/plain; charset=utf-8", b"forbidden")
                    return
                if self.path.partition("?")[0] != "/api/action" or not self._authorized():
                    self._send(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"not found")
                    return
                try:
                    lengths = self.headers.get_all("Content-Length", [])
                    if len(lengths) != 1 or self.headers.get_all("Transfer-Encoding"):
                        raise ValueError("request must have one Content-Length header")
                    if not lengths[0].isascii() or not lengths[0].isdecimal():
                        raise ValueError("request size is invalid")
                    length = int(lengths[0])
                    if not 1 <= length <= MAX_REQUEST_BYTES:
                        raise ValueError("request size is invalid")
                    body = self.rfile.read(length)
                    if len(body) != length:
                        raise ValueError("request body ended early")
                    decoded = json.loads(body)
                    if not isinstance(decoded, dict):
                        raise ValueError("request payload must be an object")
                    action = decoded.get("action")
                    payload = decoded.get("payload", {})
                    if not isinstance(action, str) or not isinstance(payload, dict):
                        raise ValueError("request action is invalid")
                    self._json(HTTPStatus.OK, application.dispatch(action, payload))
                except (ValueError, RecursionError) as exc:
                    self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})

            def _trusted_origin(self) -> bool:
                """Check the local authority before disclosing the page's API token."""
                hosts = self.headers.get_all("Host", [])
                if len(hosts) != 1:
                    return False
                authority = hosts[0].lower()
                port = cast(_LoopbackServer, self.server).server_port
                if authority not in {f"{LOOPBACK_HOST}:{port}", f"localhost:{port}"}:
                    return False
                origins = self.headers.get_all("Origin", [])
                if len(origins) > 1 or (origins and origins[0] != f"http://{authority}"):
                    return False
                sites = self.headers.get_all("Sec-Fetch-Site", [])
                return not sites or (len(sites) == 1 and sites[0] in {"none", "same-origin"})

            def _authorized(self) -> bool:
                tokens = self.headers.get_all("X-GDAI-Token", [])
                return (
                    len(tokens) == 1 and tokens[0].isascii()
                    and secrets.compare_digest(tokens[0], application._token)
                )

            def _json(self, status: HTTPStatus, payload: dict[str, object]) -> None:
                self._send(status, "application/json; charset=utf-8", json.dumps(payload, separators=(",", ":")).encode())

            def _send(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(body)

        return Handler


def _payload_int(payload: dict[str, object], name: str) -> int:
    value = payload.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _payload_bool(payload: dict[str, object], name: str) -> bool:
    value = payload.get(name)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _require_focus_acknowledgement(payload: dict[str, object]) -> None:
    if payload.get("acknowledge_live_control") is not True:
        raise RuntimeError("acknowledge that the dashboard cannot verify keyboard focus")


def _countdown_banner(countdown: tuple[str, int]) -> str:
    action, end_ns = countdown
    seconds = max(0, ceil((end_ns - monotonic_ns()) / 1_000_000_000))
    instruction = "SHADOW ONLY" if action == "arm" else "FOCUS GEOMETRY DASH NOW"
    return f"{_LIVE_ACTIONS[action].upper()} IN {seconds} — {instruction}"


def _setup_values(config: AppConfig) -> dict[str, int | bool]:
    return {
        "crop_left": config.capture.left,
        "crop_top": config.capture.top,
        "crop_width": config.capture.width,
        "crop_height": config.capture.height,
        "target_fps": config.capture.target_fps,
        "color_tolerance": config.vision.color_tolerance,
        "maximum_attempts": config.control.maximum_attempts,
        "live_control": config.control.enabled,
        "auto_retry": config.control.auto_retry,
        "recording": config.recording.enabled,
        "calibration": config.calibration.enabled,
    }


def _page(token: str, config: AppConfig) -> bytes:
    """Self-contained local UI; the process-local token is neither logged nor saved."""
    script_token = json.dumps(token)
    setup = json.dumps(_setup_values(config), separators=(",", ":"))
    return f"""<!doctype html><meta charset=utf-8><title>Geometry Dash AI</title>
<style>body{{font:14px system-ui;background:#111827;color:#e5e7eb;margin:20px}}#banner{{padding:12px;background:#374151;font-weight:bold}}.live{{background:#b91c1c!important}}main{{display:grid;grid-template-columns:1fr 2fr;gap:16px}}section{{background:#1f2937;padding:14px}}dl{{display:grid;grid-template-columns:170px 1fr;gap:5px}}dt{{color:#9ca3af}}button{{margin:3px;padding:8px}}.danger{{background:#b91c1c;color:#fff;font-weight:bold}}img{{max-width:100%;background:#000}}fieldset{{display:grid;grid-template-columns:1fr 1fr;gap:5px}}label{{display:grid;gap:2px}}pre{{white-space:pre-wrap}} </style>
<h1>Geometry Dash AI</h1><div id="banner" role="status">STARTING</div><p id="message" role="status"></p>
<main><section>
<h2>Dashboard</h2><dl id="status"></dl>
<h2>Controls</h2>
<p class="danger"><strong>Keyboard focus is unverified.</strong> Select Geometry Dash in the
KDE capture chooser. Focus the game during the Start or Resume countdown.
Use Emergency Stop before switching applications.</p>
<label><input id="ack" type="checkbox" autocomplete="off"> I will keep Geometry Dash focused
and supervise this live session.</label>
<div id="controls"></div>
<h2>Setup</h2><fieldset id="setup"></fieldset>
<label><input id="clear-history" type="checkbox"> Include run history when resetting</label>
<button id="save-setup">Save validated setup</button><button id="diagnostics">Diagnostics</button>
<pre id="diag"></pre></section>
<section><h2>Validated local preview</h2><img id="preview" alt="No captured preview yet"></section></main>
<script>
const token = {script_token}, saved = {setup};
const $ = id => document.getElementById(id);
const ack = $('ack'), preview = $('preview'), clearHistory = $('clear-history');
const labels = {{
  status: 'App status', capture_status: 'Capture', control_status: 'Control permission',
  game_mode: 'Game mode', attempt: 'Attempt', capture_fps: 'Capture FPS',
  perception_fps: 'Perception FPS', planner_hz: 'Planner Hz', latency_ms: 'Latency ms',
  player_confidence: 'Player confidence', geometry_confidence: 'Geometry confidence',
  planner_confidence: 'Planner confidence', physics_ready: 'Physics calibration',
  dropped_frames: 'Dropped frames', predicted_action: 'Recommendation',
  risk: 'Predicted risk', last_error: 'Last error', last_ui_error: 'Dashboard error'
}};
const actions = [
  ['observe', 'Start Observe'], ['shadow', 'Start Shadow'],
  ['request_control', 'Request Live Control'], ['arm', 'Arm AI'], ['start', 'Start AI'],
  ['pause', 'Pause'], ['resume', 'Resume'], ['reset', 'Reset Local Data'],
  ['emergency_stop', 'EMERGENCY STOP']
];
const focusActions = new Set(['request_control', 'arm', 'start', 'resume']);
const fields = [
  ['crop_left', 'Crop left'], ['crop_top', 'Crop top'], ['crop_width', 'Crop width'],
  ['crop_height', 'Crop height'], ['target_fps', 'Target FPS'],
  ['color_tolerance', 'Player tolerance'], ['maximum_attempts', 'Maximum attempts']
];
const toggles = [
  ['live_control', 'Enable live-control workflow'], ['auto_retry', 'Auto retry while supervised'],
  ['recording', 'Diagnostic recording'], ['calibration', 'Learn calibration']
];
const buttons = {{}};
for (const [action, label] of actions) {{
  const button = document.createElement('button');
  button.textContent = label;
  button.disabled = true;
  if (action === 'emergency_stop') button.className = 'danger';
  button.onclick = () => act(action);
  $('controls').append(button);
  buttons[action] = button;
}}
function setupField(id, name, type) {{
  const label = document.createElement('label'), input = document.createElement('input');
  label.textContent = name;
  input.id = id;
  input.type = type;
  label.append(input);
  $('setup').append(label);
}}
for (const [id, name] of fields) setupField(id, name, 'number');
for (const [id, name] of toggles) setupField(id, name, 'checkbox');
function fillSetup(values) {{
  for (const [id] of fields) $(id).value = values[id];
  for (const [id] of toggles) $(id).checked = values[id];
}}
fillSetup(saved);
ack.checked = false;
const headers = {{'X-GDAI-Token': token}};
function get(path) {{ return fetch(path, {{headers}}); }}
async function send(action, payload = {{}}) {{
  try {{
    const response = await fetch('/api/action', {{
      method: 'POST', headers: {{...headers, 'Content-Type': 'application/json'}},
      body: JSON.stringify({{action, payload}})
    }});
    const data = await response.json();
    $('message').textContent = data.ok ? '' : data.error;
    render(data.status);
    if (action === 'reset' && data.status) {{
      fillSetup(data.status.setup);
      clearHistory.checked = false;
      ack.checked = false;
    }}
  }} catch (error) {{
    $('message').textContent = 'Local UI error: ' + error;
  }}
}}
function render(data) {{
  if (!data || !data.buttons) return;
  const banner = $('banner');
  banner.textContent = data.banner;
  banner.className = data.live_countdown || data.status === 'RUNNING' || data.status === 'ARMED'
    ? 'live' : '';
  const status = $('status');
  status.replaceChildren();
  for (const [key, name] of Object.entries(labels)) {{
    const term = document.createElement('dt'), value = document.createElement('dd');
    term.textContent = name;
    value.textContent = String(data[key] ?? '—');
    status.append(term, value);
  }}
  for (const [action, button] of Object.entries(buttons)) button.disabled = !data.buttons[action];
  $('save-setup').disabled = !data.buttons.setup;
}}
function act(action) {{
  if (action === 'reset') {{
    const clear_history = clearHistory.checked;
    const message = clear_history ? 'Reset local settings and calibration and delete run history?'
      : 'Reset local settings and calibration?';
    if (confirm(message)) send(action, {{clear_history}});
  }} else if (focusActions.has(action)) {{
    if (!ack.checked) {{
      $('message').textContent = 'Acknowledge the keyboard-focus limitation first.';
      return;
    }}
    ack.checked = false;
    send(action, {{acknowledge_live_control: true}});
  }} else {{
    send(action);
  }}
}}
$('save-setup').onclick = () => {{
  const payload = {{}};
  for (const [id] of fields) payload[id] = Number($(id).value);
  for (const [id] of toggles) payload[id] = $(id).checked;
  send('setup', payload);
}};
$('diagnostics').onclick = async () => {{
  $('diag').textContent = JSON.stringify(await (await get('/api/diagnostics')).json(), null, 2);
}};
let objectUrl = '';
async function refresh() {{
  try {{
    render(await (await get('/api/status')).json());
    const response = await get('/api/preview');
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = '';
    if (response.status === 200) {{
      objectUrl = URL.createObjectURL(await response.blob());
      preview.src = objectUrl;
    }} else {{
      preview.removeAttribute('src');
    }}
  }} catch (error) {{
    $('message').textContent = 'Local UI error: ' + error;
  }}
  setTimeout(refresh, 250);
}}
refresh();
</script>""".encode()


# Compatibility alias: callers of the prior main-app class now receive the web UI.
AlphaTkApplication = AlphaLocalWebApplication
