import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from geometry_dash_ai.calibrate import _write_local, sample_player_color
from geometry_dash_ai.capture import CaptureRegion
from geometry_dash_ai.config.persistence import save_local_config
from geometry_dash_ai.config.settings import (
    MAX_CONFIG_BYTES,
    ConfigError,
    config_from_dict,
    load_config,
)


class ConfigTests(unittest.TestCase):
    def test_default_configuration_loads_safely(self) -> None:
        config = load_config(Path("config/default.toml"))

        self.assertEqual(config.capture.target_fps, 60)
        self.assertEqual(config.capture.width, 1280)
        self.assertFalse(config.control.enabled)
        self.assertFalse(config.control.auto_retry)
        self.assertEqual(config.control.ship_response_latency_seconds, 0.0)
        self.assertEqual(config.planning.maximum_candidates, 16)
        self.assertEqual(config.planning.maximum_jump_delay_frames, 24)
        self.assertEqual(config.vision.cube_color, (255, 60, 200))
        self.assertEqual(config.capture.backend, "portal")

    def test_local_configuration_overrides_one_value(self) -> None:
        with TemporaryDirectory() as directory:
            local = Path(directory) / "local.toml"
            local.write_text("[capture]\nleft = 42\n", encoding="utf-8")

            config = load_config(Path("config/default.toml"), local)

        self.assertEqual(config.capture.left, 42)
        self.assertEqual(config.capture.height, 720)

    def test_missing_optional_config_and_existing_invalid_files_are_distinct(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "local.toml"
            default = Path("config/default.toml")
            self.assertEqual(load_config(default, path), load_config(default))
            for payload in (b"", b"\xff", b"[control", b" " * (MAX_CONFIG_BYTES + 1)):
                with self.subTest(payload_size=len(payload)):
                    path.write_bytes(payload)
                    with self.assertRaises(ConfigError):
                        load_config(default, path)
            path.unlink()
            path.symlink_to(Path(directory) / "missing.toml")
            with self.assertRaises(ConfigError):
                load_config(default, path)

    def test_invalid_capture_size_is_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "capture.width"):
            config_from_dict({"capture": {"width": 0}})

    def test_unknown_setting_is_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unknown setting"):
            config_from_dict({"control": {"unsafe_magic": True}})

    def test_non_finite_planner_config_is_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "finite"):
            config_from_dict({"planning": {"horizon_seconds": math.nan}})

    def test_invalid_control_key_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "non-empty string"):
            config_from_dict({"control": {"emergency_stop_key": 12}})

    def test_old_control_hotkeys_load_without_becoming_active_settings(self) -> None:
        control = {"emergency_stop_key": "f12", "pause_key": "f10", "manual_override": True}
        config = config_from_dict({"control": control})
        self.assertEqual(config, config_from_dict({}))
        self.assertEqual(len(control), 3)

    def test_ship_response_latency_is_bounded(self) -> None:
        for value in (True, -0.01, 0.251, math.nan, math.inf, "0.05"):
            with self.subTest(value=value), self.assertRaisesRegex(ConfigError, "ship_response"):
                config_from_dict({"control": {"ship_response_latency_seconds": value}})
        config = config_from_dict({"control": {"ship_response_latency_seconds": 0.25}})
        self.assertEqual(config.control.ship_response_latency_seconds, 0.25)

    def test_extreme_numeric_config_is_rejected_without_overflow(self) -> None:
        with self.assertRaisesRegex(ConfigError, "finite"):
            config_from_dict({"control": {"action_interval_ms": 10**10_000}})

    def test_capture_and_vision_bounds_are_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "target_fps"):
            config_from_dict({"capture": {"target_fps": 241}})
        with self.assertRaisesRegex(ConfigError, "finite"):
            config_from_dict({"vision": {"maximum_velocity_px_s": math.inf}})
        with self.assertRaisesRegex(ConfigError, "preview_scale"):
            config_from_dict({"capture": {"preview_scale": 0.01}})
        with self.assertRaisesRegex(ConfigError, "RGB"):
            config_from_dict({"vision": {"cube_color": [True, 60, 200]}})
        with self.assertRaisesRegex(ConfigError, "capture.backend"):
            config_from_dict({"capture": {"backend": "untrusted"}})

    def test_player_color_sampling_is_bounded_and_robust(self) -> None:
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        image[1:3, 1:3] = (250, 50, 200)
        self.assertEqual(sample_player_color(image, (1, 1, 2, 2)), (250, 50, 200))
        with self.assertRaisesRegex(ValueError, "exceed"):
            sample_player_color(image, (3, 3, 2, 2))

    def test_local_configuration_round_trip_is_valid_and_owner_only(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            original = load_config(Path("config/default.toml"))
            path = save_local_config(root, original)
            restored = load_config(Path("config/default.toml"), path)
            self.assertEqual(restored, original)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_failed_local_configuration_write_preserves_the_last_valid_file(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            original = load_config(Path("config/default.toml"))
            path = save_local_config(root, original)
            original_content = path.read_bytes()
            with (
                patch("geometry_dash_ai.safe_io.os.write", side_effect=OSError("injected")),
                self.assertRaisesRegex(OSError, "injected"),
            ):
                save_local_config(root, original)
            self.assertEqual(path.read_bytes(), original_content)
            self.assertEqual(tuple(path.parent.glob(".*.tmp")), ())

    def test_manual_capture_calibration_merges_existing_config_atomically(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_dir = root / "config"
            config_dir.mkdir()
            default = config_dir / "default.toml"
            default.write_bytes(Path("config/default.toml").read_bytes())
            local = config_dir / "local.toml"
            local.write_text("[control]\nship_response_latency_seconds = 0.05\n", encoding="utf-8")
            region = CaptureRegion(4, 5, 640, 360)
            with patch("geometry_dash_ai.calibrate.Path.cwd", return_value=root):
                _write_local(region, 30, "portal", (20, 40, 60))
                original = local.read_bytes()
                with (
                    patch("geometry_dash_ai.safe_io.os.replace", side_effect=OSError("injected")),
                    self.assertRaisesRegex(OSError, "injected"),
                ):
                    _write_local(region, 60, "portal", None)
            self.assertEqual(local.read_bytes(), original)
            saved = load_config(default, local)
            self.assertEqual(saved.capture.target_fps, 30)
            self.assertEqual(saved.vision.cube_color, (20, 40, 60))
            self.assertEqual(saved.control.ship_response_latency_seconds, 0.05)


if __name__ == "__main__":
    unittest.main()
