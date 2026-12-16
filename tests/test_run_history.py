from __future__ import annotations

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from geometry_dash_ai.telemetry import RunHistoryStore, RunSummary


class RunHistoryTests(unittest.TestCase):
    def test_history_is_bounded_validated_and_skips_corrupt_lines(self) -> None:
        with TemporaryDirectory() as directory:
            store = RunHistoryStore(Path(directory), maximum_bytes=4_096)
            for attempt in range(1, 40):
                store.append(
                    RunSummary(attempt, attempt, attempt + 1, "dead", "cube", "spike", 0.8, 1)
                )
            self.assertLessEqual(store.path.stat().st_size, 4_096)
            with store.path.open("ab") as stream:
                stream.write(b"not-json\n")
            recent = store.recent(10)
            self.assertLessEqual(len(recent), 9)
            self.assertTrue(all(isinstance(item, RunSummary) for item in recent))

    def test_invalid_summary_and_read_limit_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RunSummary(0, 0, 0, "dead", "cube", None, 0.5, 0)
        with TemporaryDirectory() as directory, self.assertRaises(ValueError):
            RunHistoryStore(Path(directory)).recent(501)

    def test_oversized_or_unexpected_history_content_cannot_become_run_data(self) -> None:
        with TemporaryDirectory() as directory:
            store = RunHistoryStore(Path(directory), maximum_bytes=4_096)
            store.path.parent.mkdir(parents=True)
            store.path.write_bytes(b'{"attempt":"not-an-integer"}\n[]\n')
            self.assertEqual(store.recent(), ())
            store.path.write_bytes(b"x" * 4_097)
            with self.assertRaisesRegex(ValueError, "storage bound"):
                store.recent()

    def test_compaction_write_failure_keeps_the_previous_history(self) -> None:
        with TemporaryDirectory() as directory:
            store = RunHistoryStore(Path(directory), maximum_bytes=4_096)
            store.path.parent.mkdir(parents=True)
            previous = b'{"attempt":1}\n' * 285
            store.path.write_bytes(previous)
            with (
                patch("geometry_dash_ai.safe_io.os.write", side_effect=OSError("full")),
                self.assertRaisesRegex(OSError, "full"),
            ):
                store.append(RunSummary(1, 0, 1, "dead", "cube", "spike", 0.8, 1))
            self.assertEqual(store.path.read_bytes(), previous)
            self.assertEqual(tuple(store.path.parent.glob(".*.tmp")), ())

    def test_concurrent_appends_keep_each_summary(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def append(attempt: int) -> None:
                RunHistoryStore(root).append(
                    RunSummary(attempt, attempt, attempt + 1, "dead", "cube", None, 0.8, 1),
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(append, range(1, 25)))
            history = RunHistoryStore(root).recent()
            self.assertCountEqual((summary.attempt for summary in history), range(1, 25))

    def test_history_rejects_fifo_and_symlink_substitutions(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = RunHistoryStore(root)
            store.path.parent.mkdir(parents=True)
            target = root / "target.jsonl"
            target.write_bytes(b"unchanged")
            store.path.symlink_to(target)
            with self.assertRaises(OSError):
                store.recent()
            with self.assertRaises(OSError):
                store.clear()
            self.assertEqual(target.read_bytes(), b"unchanged")
            store.path.unlink()
            os.mkfifo(store.path)
            with self.assertRaisesRegex(OSError, "regular file"):
                store.recent()
            with self.assertRaisesRegex(OSError, "regular file"):
                store.append(RunSummary(1, 0, 1, "dead", "cube", None, 0.8, 1))


if __name__ == "__main__":
    unittest.main()
