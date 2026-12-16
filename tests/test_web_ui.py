from __future__ import annotations

import http.client
import json
import threading
import unittest
from dataclasses import replace
from email.message import Message
from http import HTTPStatus
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np

from geometry_dash_ai.app.ipc import LocalRuntimeFiles
from geometry_dash_ai.app.models import Readiness
from geometry_dash_ai.app.state import AppState
from geometry_dash_ai.app.ui import LOOPBACK_HOST, MAX_PREVIEW_BYTES, AlphaLocalWebApplication
from geometry_dash_ai.capture import CaptureRegion, CaptureUnavailable
from geometry_dash_ai.config.settings import AppConfig
from geometry_dash_ai.control import ControlUnavailable, MockActionBackend
from geometry_dash_ai.learning import CalibrationStore, PhysicsCalibration
from geometry_dash_ai.telemetry import RunHistoryStore, RunSummary
from geometry_dash_ai.vision.pipeline import PerceptionSnapshot, build_pipeline
from tests.visual_fixtures import frame, scene


class LocalWebUiTests(unittest.TestCase):
    def test_http_origin_checks_protect_the_token_page_and_actions(self) -> None:
        with TemporaryDirectory() as directory:
            application = self._application(Path(directory))
            application.start_server()
            server = application._server
            assert server is not None
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = server.server_port
            authority = f"{LOOPBACK_HOST}:{port}"

            def request(
                method: str, path: str, headers: dict[str, str], body: str | None = None
            ) -> tuple[int, bytes]:
                connection = http.client.HTTPConnection(LOOPBACK_HOST, port, timeout=3)
                try:
                    connection.request(method, path, body=body, headers=headers)
                    response = connection.getresponse()
                    return response.status, response.read()
                finally:
                    connection.close()

            try:
                for host in [
                    "audit.invalid", f"audit.invalid:{port}", "localhost", authority + "."
                ]:
                    status, body = request("GET", "/", {"Host": host})
                    self.assertEqual(status, 403)
                    self.assertNotIn(application._token.encode(), body)
                for headers in [
                    {"Host": authority, "Origin": "http://audit.invalid"},
                    {"Host": authority, "Origin": "null"},
                    {"Host": authority, "Sec-Fetch-Site": "cross-site"},
                    {"Host": authority, "Sec-Fetch-Site": "same-site"},
                ]:
                    self.assertEqual(request("GET", "/", headers)[0], 403)
                self.assertEqual(request("GET", "/", {"Host": authority})[0], 200)
                self.assertEqual(request("GET", "/", {"Host": f"localhost:{port}"})[0], 200)
                self.assertEqual(request("GET", "/api/status", {"Host": authority})[0], 404)
                with patch.object(application, "dispatch", return_value={"ok": True}) as dispatch:
                    payload = json.dumps({"action": "fixture", "payload": {}})
                    headers = {
                        "Host": authority,
                        "X-GDAI-Token": application._token,
                        "Content-Type": "application/json",
                        "Origin": "http://audit.invalid",
                    }
                    self.assertEqual(request("POST", "/api/action", headers, payload)[0], 403)
                    dispatch.assert_not_called()
                    headers["Origin"] = f"http://{authority}"
                    self.assertEqual(request("POST", "/api/action", headers, payload)[0], 200)
                    dispatch.assert_called_once_with("fixture", {})
                connection = http.client.HTTPConnection(LOOPBACK_HOST, port, timeout=3)
                try:
                    connection.putrequest("GET", "/", skip_host=True)
                    connection.putheader("Host", authority)
                    connection.putheader("Host", "audit.invalid")
                    connection.endheaders()
                    response = connection.getresponse()
                    self.assertEqual(response.status, 403)
                    response.read()
                finally:
                    connection.close()
            finally:
                server.shutdown()
                thread.join(timeout=3)
                application.close()

    def _application(
        self, root: Path, config: AppConfig | None = None
    ) -> AlphaLocalWebApplication:
        (root / "config").mkdir()
        return AlphaLocalWebApplication(
            AppConfig() if config is None else config, root, LocalRuntimeFiles(root / "runtime")
        )

    @staticmethod
    def _setup_payload() -> dict[str, object]:
        return {
            "crop_left": 0,
            "crop_top": 0,
            "crop_width": 320,
            "crop_height": 180,
            "target_fps": 60,
            "color_tolerance": 72,
            "maximum_attempts": 3,
            "live_control": False,
            "auto_retry": True,
            "recording": False,
            "calibration": True,
        }

    def test_starts_without_tk_and_binds_only_loopback(self) -> None:
        class FakeServer:
            def __init__(self, address: tuple[str, int], handler: object) -> None:
                self.requested_address = address
                self.handler = handler
                self.server_address = (LOOPBACK_HOST, 49152)
                self.closed = False

            def server_close(self) -> None:
                self.closed = True

        with TemporaryDirectory() as directory:
            application = self._application(Path(directory))
            self.assertEqual(application.status_payload()["status"], "SETUP_REQUIRED")
            with patch("geometry_dash_ai.app.ui._LoopbackServer", FakeServer):
                url = application.start_server()
            self.assertTrue(url.startswith(f"http://{LOOPBACK_HOST}:"))
            self.assertNotIn("0.0.0.0", url)
            application.close()

    def test_status_setup_reset_and_emergency_routing_are_serializable(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            application = self._application(root)
            initial = application.status_payload()
            json.dumps(initial)
            self.assertFalse(initial["buttons"]["observe"])
            saved = application.dispatch("setup", self._setup_payload())
            self.assertTrue(saved["ok"])
            self.assertEqual(application._supervisor.limits.maximum_attempts, 3)
            self.assertTrue((root / "config" / "local.toml").exists())
            self.assertEqual(application.status_payload()["status"], "READY")
            self.assertTrue(application.dispatch("reset", {})["ok"])
            self.assertFalse((root / "config" / "local.toml").exists())
            self.assertEqual(application.status_payload()["status"], "SETUP_REQUIRED")
            self.assertEqual(application._config, AppConfig())
            stopped = application.dispatch("emergency_stop", {})
            self.assertTrue(stopped["ok"])
            self.assertEqual(application.status_payload()["status"], "STOPPED")
            application.close()

    def test_reset_restores_runtime_and_keeps_history_unless_selected(self) -> None:
        for state in (AppState.READY, AppState.OBSERVING, AppState.SHADOW, AppState.ARMED):
            with self.subTest(state=state), TemporaryDirectory() as directory:
                root = Path(directory)
                calibration = CalibrationStore(root)
                fitted = PhysicsCalibration(sample_count=45, revision=3)
                calibration.save(fitted, fitted)
                history = RunHistoryStore(root)
                saved_run = RunSummary(1, 0, 1, "dead", "cube", "spike", 0.8, 3)
                history.append(saved_run)
                application = self._application(root)
                self.addCleanup(application.close)
                self.assertTrue(application.dispatch("setup", self._setup_payload())["ok"])
                supervisor = application._supervisor
                backend = MockActionBackend()
                if state is not AppState.READY:
                    supervisor.begin_capture()
                    supervisor.capture_ready()
                if state in (AppState.SHADOW, AppState.ARMED):
                    supervisor.enter_shadow()
                if state is AppState.ARMED:
                    supervisor.attach_control(backend)
                    supervisor.arm(monotonic_ns(), Readiness(*([True] * 10)))
                self.assertTrue(application._calibration.ready)
                application._latest.append((
                    cast(PerceptionSnapshot, None), np.zeros((2, 2, 3), dtype=np.uint8),
                ))
                result = application.dispatch("reset", {})
                self.assertTrue(result["ok"])
                self.assertEqual(result["status"]["status"], "SETUP_REQUIRED")
                self.assertEqual(result["status"]["setup"]["crop_width"], AppConfig().capture.width)
                self.assertIs(supervisor.state.state, AppState.STOPPED)
                if state is AppState.ARMED:
                    self.assertTrue(backend.closed)
                self.assertFalse(calibration.path.exists())
                self.assertFalse(application._calibration.ready)
                self.assertEqual(application._calibration.current, PhysicsCalibration())
                self.assertIsNone(application._supervisor.controller)
                self.assertIsNone(application.preview_bmp())
                self.assertEqual(history.recent(), (saved_run,))
                self.assertTrue(application.dispatch("reset", {"clear_history": True})["ok"])
                self.assertEqual(history.recent(), ())
                self.assertTrue(application.dispatch("reset", {})["ok"])
                application.close()

    def test_reset_after_permission_failure_returns_to_setup(self) -> None:
        with TemporaryDirectory() as directory:
            application = self._application(Path(directory))
            self.addCleanup(application.close)
            application.dispatch("setup", {**self._setup_payload(), "live_control": True})
            application._supervisor.begin_capture()
            application._supervisor.capture_ready()
            application._supervisor.enter_shadow()
            with patch(
                "geometry_dash_ai.app.ui.KdeRemoteDesktopActionBackend",
                side_effect=ControlUnavailable("permission denied"),
            ):
                result = application.dispatch("request_control", {"acknowledge_live_control": True})
            self.assertFalse(result["ok"])
            self.assertFalse(application._runtime_files.owns_control)
            self.assertTrue(application.dispatch("reset", {})["ok"])
            self.assertIsNone(application.status_payload()["last_ui_error"])
            self.assertEqual(application.status_payload()["status"], "SETUP_REQUIRED")

    def test_failed_reset_releases_held_input_before_disk_cleanup(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            application = self._application(root)
            self.addCleanup(application.close)
            application.dispatch("setup", {**self._setup_payload(), "live_control": True})
            supervisor = application._supervisor
            supervisor.begin_capture()
            supervisor.capture_ready()
            supervisor.enter_shadow()
            backend = MockActionBackend()
            supervisor.attach_control(backend)
            now = monotonic_ns()
            supervisor.arm(now, Readiness(*([True] * 10)))
            supervisor.start(now)
            controller = supervisor.controller
            assert controller is not None
            controller.set_held(True, now, now)

            def fail_removal(*paths: Path) -> None:
                self.assertFalse(backend.held)
                self.assertTrue(backend.closed)
                self.assertFalse(controller.armed)
                raise OSError("cleanup failed")

            with patch("geometry_dash_ai.app.ui.remove_local_files", side_effect=fail_removal):
                result = application.dispatch("reset", {})
            self.assertFalse(result["ok"])
            self.assertEqual(result["status"]["status"], "SETUP_REQUIRED")
            self.assertIn("cleanup failed", result["error"])
            self.assertFalse(application._config.control.enabled)
            self.assertTrue((root / "config" / "local.toml").exists())
            self.assertFalse(application.dispatch("start", {})["ok"])
            self.assertTrue(application.dispatch("reset", {})["ok"])
            self.assertFalse((root / "config" / "local.toml").exists())

    def test_emergency_stop_preempts_a_reset_waiting_on_disk(self) -> None:
        with TemporaryDirectory() as directory:
            application = self._application(Path(directory))
            self.addCleanup(application.close)
            application._runtime_files.acquire_control()
            started, finish = threading.Event(), threading.Event()

            def wait_for_disk(*paths: Path) -> None:
                started.set()
                if not finish.wait(timeout=2):
                    raise RuntimeError("test did not complete reset")

            with patch("geometry_dash_ai.app.ui.remove_local_files", side_effect=wait_for_disk):
                worker = threading.Thread(target=application.dispatch, args=("reset", {}))
                worker.start()
                try:
                    self.assertTrue(started.wait(timeout=1))
                    self.assertTrue(application.status_payload()["buttons"]["emergency_stop"])
                    self.assertTrue(application._runtime_files.owns_control)
                    application._runtime_files.request_stop()
                    application._poll_control_safety()
                    self.assertTrue(application.dispatch("emergency_stop", {})["ok"])
                    self.assertEqual(application.status_payload()["status"], "STOPPED")
                finally:
                    finish.set()
                    worker.join(timeout=2)
            self.assertEqual(application.status_payload()["status"], "STOPPED")
            self.assertFalse(application.dispatch("reset", {})["ok"])

    def test_invalid_setup_and_disallowed_actions_fail_without_side_effects(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            application = self._application(root)
            malformed = self._setup_payload()
            malformed["crop_width"] = True
            result = application.dispatch("setup", malformed)
            self.assertFalse(result["ok"])
            self.assertFalse((root / "config" / "local.toml").exists())
            result = application.dispatch("start", {})
            self.assertFalse(result["ok"])
            self.assertIn("unavailable", str(result["error"]))
            application.close()

    def test_shadow_state_renders_the_no_input_banner_and_control_route(self) -> None:
        with TemporaryDirectory() as directory:
            application = self._application(Path(directory))
            application.dispatch("setup", self._setup_payload())
            with application._supervisor_lock:
                application._supervisor.begin_capture()
                application._supervisor.capture_ready()
                application._supervisor.enter_shadow()
            status = application.status_payload()
            self.assertEqual(status["banner"], "SHADOW MODE — NO INPUT")
            self.assertTrue(status["buttons"]["request_control"])
            self.assertFalse(status["buttons"]["start"])
            application.close()

    def test_preview_is_bounded_and_diagnostics_are_sanitized(self) -> None:
        with TemporaryDirectory() as directory:
            application = self._application(Path(directory))
            image = np.zeros((180, 320, 3), dtype=np.uint8)
            application._latest.append((cast(PerceptionSnapshot, None), image))
            preview = application.preview_bmp()
            assert preview is not None
            self.assertTrue(preview.startswith(b"BM"))
            self.assertLessEqual(len(preview), MAX_PREVIEW_BYTES)
            diagnostics = application.diagnostics_payload()
            json.dumps(diagnostics)
            self.assertNotIn("token", json.dumps(diagnostics).lower())
            application.close()

    def test_capture_worker_publishes_latest_snapshot_for_dashboard_actions(self) -> None:
        with TemporaryDirectory() as directory:
            config = replace(
                AppConfig(),
                capture=replace(AppConfig().capture, backend="synthetic", width=320, height=180),
            )
            application = self._application(Path(directory), config)
            application.dispatch("setup", self._setup_payload())
            application.dispatch("observe", {})
            assert application._worker is not None
            application._worker.join(timeout=1.0)
            self.assertIsNotNone(application._last_snapshot)
            application.close()

    def test_close_unblocks_a_capture_worker_and_remains_idempotent(self) -> None:
        class BlockingSource:
            def __init__(self) -> None:
                self._closed = threading.Event()
                self.started = threading.Event()

            @property
            def region(self) -> CaptureRegion:
                return CaptureRegion(0, 0, 320, 180)

            @property
            def capture_fps(self) -> float:
                return 0.0

            @property
            def dropped_frames(self) -> int:
                return 0

            @property
            def capture_latency_ms(self) -> float:
                return 0.0

            @property
            def maximum_recent_capture_latency_ms(self) -> float:
                return 0.0

            def capture_once(self) -> object:
                self.started.set()
                self._closed.wait()
                raise CaptureUnavailable("test source closed")

            def close(self) -> None:
                self._closed.set()

        with TemporaryDirectory() as directory:
            application = self._application(Path(directory))
            source = BlockingSource()
            application._make_source = lambda config: source  # type: ignore[method-assign]
            application.dispatch("setup", self._setup_payload())
            application.dispatch("observe", {})
            self.assertTrue(source.started.wait(timeout=1.0))
            application.close()
            application.close()
            assert application._worker is not None
            self.assertFalse(application._worker.is_alive())

    def test_watchdog_releases_tap_and_routes_stop_to_control_owner_without_frames(self) -> None:
        class NotifyingBackend(MockActionBackend):
            tap_released = threading.Event()
            session_closed = threading.Event()

            def release_action(self) -> None:
                if self.held:
                    super().release_action()
                    self.tap_released.set()

            def close(self) -> None:
                super().close()
                self.session_closed.set()

        with TemporaryDirectory() as directory:
            root = Path(directory)
            owner = self._application(root)
            observer = AlphaLocalWebApplication(
                AppConfig(), root, LocalRuntimeFiles(root / "runtime"),
            )
            backend = NotifyingBackend()
            try:
                setup = {**self._setup_payload(), "live_control": True}
                self.assertTrue(owner.dispatch("setup", setup)["ok"])
                owner._supervisor.begin_capture()
                owner._supervisor.capture_ready()
                owner._supervisor.enter_shadow()
                with patch(
                    "geometry_dash_ai.app.ui.KdeRemoteDesktopActionBackend", return_value=backend,
                ):
                    reply = owner.dispatch("request_control", {"acknowledge_live_control": True})
                self.assertTrue(reply["ok"])
                with owner._supervisor_lock:
                    supervisor = owner._supervisor
                    controller = supervisor.controller
                    assert controller is not None
                    now = monotonic_ns()
                    supervisor.arm(now, Readiness(*([True] * 10)))
                    supervisor.start(now)
                    controller.tap(now, now)
                self.assertTrue(backend.tap_released.wait(timeout=1))
                with owner._supervisor_lock:
                    now = monotonic_ns()
                    controller.heartbeat(now)
                    controller.set_held(True, now, now)
                    observer._runtime_files.request_stop()
                    observer._poll_control_safety()
                    self.assertFalse(observer._stop.is_set())
                    # A stalled planner would be holding this same lock.
                    self.assertTrue(backend.session_closed.wait(timeout=1))
                    self.assertFalse(backend.held)
                assert owner._control_watchdog is not None
                owner._control_watchdog.join(timeout=1)
                with owner._supervisor_lock:
                    self.assertIs(owner._supervisor.state.state, AppState.STOPPED)
                    self.assertFalse(backend.held)
                    self.assertTrue(backend.closed)
                    self.assertFalse(owner._runtime_files.owns_control)
            finally:
                owner.close()
                observer.close()

    def test_live_actions_require_fresh_acknowledgement_and_focus_countdowns(self) -> None:
        with TemporaryDirectory() as directory:
            application = self._application(Path(directory))
            backend = MockActionBackend()
            clock = 1_000_000_000
            payload = {"acknowledge_live_control": True}
            try:
                application.dispatch("setup", {**self._setup_payload(), "live_control": True})
                supervisor = application._supervisor
                supervisor.begin_capture()
                supervisor.capture_ready()
                supervisor.enter_shadow()
                supervisor.attach_control(backend)
                supervisor.set_physics_ready(True)
                application._runtime_files.acquire_control()
                pipeline = build_pipeline(AppConfig())
                with patch("geometry_dash_ai.app.ui.monotonic_ns", side_effect=lambda: clock):
                    self.assertFalse(application.dispatch("arm", {})["ok"])
                    self.assertTrue(application.dispatch("arm", payload)["ok"])
                    self.assertIn("ARMING IN 3", application.status_payload()["banner"])
                    with application._supervisor_lock:
                        clock += 1_000_000_000
                        application._finish_live_countdown()
                    self.assertIs(supervisor.state.state, AppState.SHADOW)
                    clock += 2_000_000_000
                    application._last_snapshot = pipeline.process(frame(scene(), 0, clock))
                    with application._supervisor_lock:
                        application._finish_live_countdown()
                    self.assertIs(supervisor.state.state, AppState.ARMED)
                    self.assertFalse(application.dispatch("start", {})["ok"])
                    self.assertTrue(application.dispatch("start", payload)["ok"])
                    self.assertIn("FOCUS GEOMETRY DASH", application.status_payload()["banner"])
                    clock += 3_000_000_000
                    application._last_snapshot = pipeline.process(frame(scene(), 1, clock))
                    with application._supervisor_lock:
                        application._finish_live_countdown()
                    self.assertIs(supervisor.state.state, AppState.RUNNING)
                    self.assertTrue(application.dispatch("pause", {})["ok"])
                    self.assertFalse(application.dispatch("resume", {})["ok"])
                    self.assertTrue(application.dispatch("resume", payload)["ok"])
                    clock += 3_000_000_000
                    application._last_snapshot = pipeline.process(frame(scene(), 2, clock))
                    application._runtime_files.request_stop()
                    with application._supervisor_lock:
                        application._finish_live_countdown()
                    self.assertIs(supervisor.state.state, AppState.STOPPED)
                    self.assertEqual(backend.events, [])
            finally:
                application.close()

    def test_http_handler_rejects_ambiguous_headers_and_deep_json_without_sockets(self) -> None:
        with TemporaryDirectory() as directory:
            application = self._application(Path(directory))
            handler = object.__new__(application._handler_type())
            handler.server = SimpleNamespace(server_port=49152)
            handler.path = "/api/action"
            token = application._token
            for tokens, lengths, body, expected in (
                (("\xff",), ("2",), b"{}", HTTPStatus.NOT_FOUND),
                ((token, token), ("2",), b"{}", HTTPStatus.NOT_FOUND),
                ((token,), ("2", "2"), b"{}", HTTPStatus.BAD_REQUEST),
                ((token,), ("3",), b"{}", HTTPStatus.BAD_REQUEST),
                ((token,), ("2200",), b"[" * 1100 + b"]" * 1100, HTTPStatus.BAD_REQUEST),
            ):
                with self.subTest(status=expected, contents=len(body)):
                    handler.headers = Message()
                    handler.headers.add_header("Host", f"{LOOPBACK_HOST}:49152")
                    for value in tokens:
                        handler.headers.add_header("X-GDAI-Token", value)
                    for value in lengths:
                        handler.headers.add_header("Content-Length", value)
                    handler.rfile = BytesIO(body)
                    with (
                        patch.object(handler, "_send") as send,
                        patch.object(application, "dispatch") as dispatch,
                    ):
                        handler.do_POST()
                        self.assertEqual(send.call_args.args[0], expected)
                        dispatch.assert_not_called()
            body = b'{"action":"fixture"}'
            handler.headers = Message()
            handler.headers.add_header("Host", f"{LOOPBACK_HOST}:49152")
            handler.headers.add_header("X-GDAI-Token", token)
            handler.headers.add_header("Content-Length", str(len(body)))
            handler.headers.add_header("Origin", "http://audit.invalid")
            handler.rfile = BytesIO(body)
            with (
                patch.object(handler, "_send") as send,
                patch.object(application, "dispatch", return_value={"ok": True}) as dispatch,
            ):
                handler.do_POST()
                self.assertEqual(send.call_args.args[0], HTTPStatus.FORBIDDEN)
                dispatch.assert_not_called()
                handler.headers.replace_header("Origin", f"http://{LOOPBACK_HOST}:49152")
                handler.do_POST()
                self.assertEqual(send.call_args.args[0], HTTPStatus.OK)
                dispatch.assert_called_once_with("fixture", {})
            application.close()

    def test_permission_arriving_after_emergency_stop_is_closed(self) -> None:
        self._assert_late_permission_closed("emergency_stop", "STOPPED")

    def test_configured_mock_input_never_opens_a_keyboard_portal(self) -> None:
        with TemporaryDirectory() as directory:
            config = AppConfig()
            config = replace(config, control=replace(config.control, backend="mock"))
            application = self._application(Path(directory), config)
            try:
                application.dispatch("setup", {**self._setup_payload(), "live_control": True})
                application._supervisor.begin_capture()
                application._supervisor.capture_ready()
                application._supervisor.enter_shadow()
                with patch("geometry_dash_ai.app.ui.KdeRemoteDesktopActionBackend") as portal:
                    reply = application.dispatch(
                        "request_control", {"acknowledge_live_control": True},
                    )
                self.assertTrue(reply["ok"])
                portal.assert_not_called()
            finally:
                application.close()

    def test_permission_arriving_after_reset_is_closed(self) -> None:
        self._assert_late_permission_closed("reset", "SETUP_REQUIRED")

    def _assert_late_permission_closed(self, action: str, status: str) -> None:
        with TemporaryDirectory() as directory:
            application = self._application(Path(directory))
            backend = MockActionBackend()
            opening, finish = threading.Event(), threading.Event()
            replies: list[dict[str, object]] = []

            def await_permission() -> MockActionBackend:
                opening.set()
                if not finish.wait(timeout=2):
                    raise RuntimeError("test did not complete permission request")
                return backend

            def request() -> None:
                replies.append(application.dispatch(
                    "request_control", {"acknowledge_live_control": True},
                ))

            application.dispatch("setup", {**self._setup_payload(), "live_control": True})
            application._supervisor.begin_capture()
            application._supervisor.capture_ready()
            application._supervisor.enter_shadow()
            with patch(
                "geometry_dash_ai.app.ui.KdeRemoteDesktopActionBackend",
                side_effect=await_permission,
            ) as create_backend:
                worker = threading.Thread(target=request)
                worker.start()
                try:
                    self.assertTrue(opening.wait(timeout=1))
                    duplicate = application.dispatch(
                        "request_control", {"acknowledge_live_control": True},
                    )
                    self.assertFalse(duplicate["ok"])
                    create_backend.assert_called_once()
                    self.assertTrue(application.dispatch(action, {})["ok"])
                    self.assertEqual(application.status_payload()["status"], status)
                finally:
                    finish.set()
                    worker.join(timeout=2)
            self.assertEqual(len(replies), 1)
            self.assertFalse(replies[0]["ok"])
            self.assertTrue(backend.closed)
            self.assertFalse(application._runtime_files.owns_control)
            self.assertIsNone(application._supervisor.controller)
            self.assertEqual(application.status_payload()["status"], status)
            application.close()

    def test_shutdown_releases_input_before_waiting_for_http_workers(self) -> None:
        with TemporaryDirectory() as directory:
            application = self._application(Path(directory))
            application.dispatch("setup", self._setup_payload())
            supervisor = application._supervisor
            supervisor.begin_capture()
            supervisor.capture_ready()
            supervisor.enter_shadow()
            backend = MockActionBackend()
            supervisor.attach_control(backend)
            now = monotonic_ns()
            supervisor.arm(now, Readiness(*([True] * 10)))
            supervisor.start(now)
            controller = supervisor.controller
            assert controller is not None
            controller.set_held(True, now, now)
            self.assertTrue(backend.held)

            def close_server() -> None:
                self.assertFalse(backend.held)
                self.assertTrue(backend.closed)

            with patch("geometry_dash_ai.app.ui._LoopbackServer") as server:
                server.return_value.server_address = (LOOPBACK_HOST, 49152)
                server.return_value.server_close.side_effect = close_server
                application.start_server()
                application.close()
                server.return_value.server_close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
