"""Bounded, local-only run summary history without captured pixels."""

from __future__ import annotations

import fcntl
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from geometry_dash_ai.safe_io import (
    FileTooLarge,
    atomic_owner_write,
    open_local_directory,
    read_bounded_file,
    require_regular_local_file,
)

MAX_HISTORY_BYTES = 5 * 1024 * 1024
MAX_LOADED_RUNS = 500
MAX_SUMMARY_BYTES = 8_192


@dataclass(frozen=True, slots=True)
class RunSummary:
    attempt: int
    started_ns: int
    ended_ns: int
    outcome: str
    mode: str
    estimated_death_cause: str | None
    prediction_confidence: float
    calibration_revision: int

    def __post_init__(self) -> None:
        if type(self.attempt) is not int or not 1 <= self.attempt <= 1_000_000:
            raise ValueError("run attempt is outside bounds")
        if (
            type(self.started_ns) is not int
            or type(self.ended_ns) is not int
            or not 0 <= self.started_ns <= self.ended_ns
        ):
            raise ValueError("run timestamps are invalid")
        if self.outcome not in ("dead", "complete", "stopped"):
            raise ValueError("run outcome is invalid")
        if self.mode not in ("cube", "ship", "unknown"):
            raise ValueError("run mode is invalid")
        if self.estimated_death_cause is not None and not isinstance(
            self.estimated_death_cause, str,
        ):
            raise ValueError("death cause is invalid")
        if (
            type(self.prediction_confidence) not in (int, float)
            or not 0.0 <= self.prediction_confidence <= 1.0
        ):
            raise ValueError("prediction confidence is invalid")
        if (
            type(self.calibration_revision) is not int
            or not 0 <= self.calibration_revision <= 1_000_000
        ):
            raise ValueError("calibration revision is invalid")


class RunHistoryStore:
    """Append compact summaries below ``data/runs`` and cap storage/read size."""

    def __init__(self, project_root: Path, maximum_bytes: int = MAX_HISTORY_BYTES) -> None:
        if not 4_096 <= maximum_bytes <= 100 * 1024 * 1024:
            raise ValueError("run-history storage bound is invalid")
        root = project_root.resolve()
        data = root / "data"
        lexical_runs = data / "runs"
        if data.is_symlink() or lexical_runs.is_symlink():
            raise ValueError("run history directory is unsafe")
        self.path = lexical_runs / "history.jsonl"
        if self.path.is_symlink():
            raise ValueError("run history path is unsafe")
        self._maximum_bytes = maximum_bytes

    def append(self, summary: RunSummary) -> None:
        line = json.dumps(asdict(summary), separators=(",", ":"), sort_keys=True).encode() + b"\n"
        if len(line) > min(MAX_SUMMARY_BYTES, self._maximum_bytes):
            raise ValueError("run summary is unexpectedly large")
        with open_local_directory(self.path.parent, create=True) as parent:
            # Serialize the entire read-modify-replace sequence across processes.
            fcntl.flock(parent, fcntl.LOCK_EX)
            name = Path(self.path.name)
            try:
                existing = read_bounded_file(name, self._maximum_bytes, directory_fd=parent)
            except FileNotFoundError:
                existing = b""
            if existing and not existing.endswith(b"\n"):
                existing += b"\n"
            if len(existing) + len(line) > self._maximum_bytes:
                retention = min(self._maximum_bytes // 2, self._maximum_bytes - len(line))
                start = len(existing) - retention
                if start and existing[start - 1 : start] != b"\n":
                    start = existing.index(b"\n", start) + 1
                existing = existing[start:]
            atomic_owner_write(name, existing + line, directory_fd=parent)

    def recent(self, limit: int = 100) -> tuple[RunSummary, ...]:
        if not 1 <= limit <= MAX_LOADED_RUNS:
            raise ValueError("run history read limit is invalid")
        try:
            data = read_bounded_file(self.path, self._maximum_bytes, nofollow_parents=True)
        except FileNotFoundError:
            return ()
        except FileTooLarge as exc:
            raise ValueError("run history exceeds its storage bound") from exc
        summaries: list[RunSummary] = []
        for raw in data.removesuffix(b"\n").rsplit(b"\n", limit)[-limit:]:
            if len(raw) > MAX_SUMMARY_BYTES:
                continue
            try:
                decoded = json.loads(raw)
                if isinstance(decoded, dict):
                    summaries.append(RunSummary(**decoded))
            except (TypeError, ValueError, RecursionError):
                continue
        return tuple(summaries)

    def clear(self) -> None:
        """Remove saved history, serializing with a concurrent append."""
        try:
            with open_local_directory(self.path.parent) as parent:
                fcntl.flock(parent, fcntl.LOCK_EX)
                require_regular_local_file(self.path.name, parent)
                os.unlink(self.path.name, dir_fd=parent)
        except FileNotFoundError:
            return
