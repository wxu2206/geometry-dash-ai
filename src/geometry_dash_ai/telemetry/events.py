"""Versioned JSON Lines telemetry primitives."""

from __future__ import annotations

import fcntl
import gzip
import json
import os
import stat
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import Any, cast

from geometry_dash_ai.safe_io import open_local_directory

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class TelemetryEvent:
    event: str
    monotonic_ns: int
    payload: Mapping[str, Any]
    wall_time: str | None = None
    schema_version: int = SCHEMA_VERSION

    def as_dict(self) -> dict[str, Any]:
        wall_time = self.wall_time or datetime.now(UTC).isoformat()
        return {
            "schema_version": self.schema_version,
            "event": self.event,
            "wall_time": wall_time,
            "monotonic_ns": self.monotonic_ns,
            "payload": dict(self.payload),
        }


def _json_default(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(cast(Any, value))
    raise TypeError(f"cannot serialize {type(value).__name__}")


class JsonlTelemetryWriter:
    """Append versioned events to plain or gzip-compressed JSON Lines."""

    def __init__(
        self, path: Path, *, compress: bool | None = None, maximum_bytes: int | None = None,
    ) -> None:
        self.path = path
        self.compress = path.suffix == ".gz" if compress is None else compress
        self._maximum_bytes = maximum_bytes
        self._descriptor: int | None = None

    def __enter__(self) -> JsonlTelemetryWriter:
        if self._descriptor is not None:
            raise RuntimeError("telemetry writer is already open")
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
        with open_local_directory(self.path.parent, create=True) as parent:
            descriptor = os.open(self.path.name, flags, 0o600, dir_fd=parent)
            try:
                status = os.fstat(descriptor)
                if (
                    not stat.S_ISREG(status.st_mode) or status.st_uid != os.getuid()
                    or status.st_nlink != 1
                ):
                    raise ValueError("telemetry destination must be an owned regular file")
                os.fchmod(descriptor, 0o600)
            except BaseException:
                os.close(descriptor)
                raise
        self._descriptor = descriptor
        return self

    def write(self, event: TelemetryEvent) -> bool:
        descriptor = self._descriptor
        if descriptor is None:
            raise RuntimeError("telemetry writer must be used as a context manager")
        line = json.dumps(
            event.as_dict(), default=_json_default, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8") + b"\n"
        payload = gzip.compress(line, mtime=0) if self.compress else line
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        try:
            before = os.fstat(descriptor).st_size
            if self._maximum_bytes is not None and before + len(payload) > self._maximum_bytes:
                return False
            remaining = memoryview(payload)
            try:
                while remaining:
                    written = os.write(descriptor, remaining)
                    if written <= 0:
                        raise OSError("telemetry write did not complete")
                    remaining = remaining[written:]
            except OSError:
                with suppress(OSError):
                    os.ftruncate(descriptor, before)
                raise
            return True
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._descriptor is not None:
            descriptor, self._descriptor = self._descriptor, None
            os.close(descriptor)
