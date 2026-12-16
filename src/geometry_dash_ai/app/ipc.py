"""User-local emergency-stop flag and exclusive live-control lock."""

from __future__ import annotations

import fcntl
import os
import stat
from contextlib import suppress
from pathlib import Path
from threading import Lock
from types import TracebackType


class ControlInstanceBusy(RuntimeError):
    """Another local process owns the live-control lock."""


class LocalRuntimeFiles:
    """No-network IPC restricted to an owner-only runtime directory."""

    def __init__(self, root: Path | None = None) -> None:
        runtime = root
        if runtime is None:
            configured = os.environ.get("XDG_RUNTIME_DIR")
            if not configured:
                raise RuntimeError("XDG_RUNTIME_DIR is unavailable; local stop IPC is disabled")
            runtime = Path(configured) / "geometry-dash-ai"
        runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = runtime.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise RuntimeError("runtime directory must be a private directory owned by this user")
        self.root = runtime.resolve()
        self.stop_path = self.root / "stop.request"
        self.lock_path = self.root / "control.lock"
        self._mutex = Lock()
        self._lock_descriptor: int | None = None

    def request_stop(self) -> None:
        try:
            descriptor = os.open(
                self.stop_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
            )
        except FileExistsError:
            # The owner may consume the existing request concurrently.
            with suppress(FileNotFoundError):
                _require_private_file(self.stop_path.lstat())
            return
        os.close(descriptor)

    def consume_stop(self) -> bool:
        with self._mutex:
            if self._lock_descriptor is None:
                return False
            try:
                _require_private_file(self.stop_path.lstat())
                self.stop_path.unlink()
            except FileNotFoundError:
                return False
            return True

    @property
    def owns_control(self) -> bool:
        with self._mutex:
            return self._lock_descriptor is not None

    def acquire_control(self) -> None:
        with self._mutex:
            if self._lock_descriptor is not None:
                return
            descriptor = os.open(
                self.lock_path,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                0o600,
            )
            try:
                _require_private_file(os.fstat(descriptor))
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ControlInstanceBusy(
                        "another Geometry Dash AI process owns live control"
                    ) from exc
            except BaseException:
                os.close(descriptor)
                raise
            self._lock_descriptor = descriptor

    def release_control(self) -> None:
        with self._mutex:
            if self._lock_descriptor is None:
                return
            descriptor = self._lock_descriptor
            self._lock_descriptor = None
            os.close(descriptor)

    def __enter__(self) -> LocalRuntimeFiles:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release_control()


def _require_private_file(info: os.stat_result) -> None:
    if stat.S_ISLNK(info.st_mode):
        raise RuntimeError("refusing a symlink IPC file")
    if (
        not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
        or info.st_nlink != 1 or info.st_mode & 0o077
    ):
        raise RuntimeError("IPC file must be a private regular file owned by this user")
