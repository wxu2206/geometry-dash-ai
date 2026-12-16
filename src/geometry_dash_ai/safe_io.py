"""Bounded reads and owner-only atomic writes for local files."""

from __future__ import annotations

import os
import secrets
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path


class FileTooLarge(OSError):
    """A local file exceeds the caller's size limit."""


@contextmanager
def open_local_directory(directory: Path, *, create: bool = False) -> Iterator[int]:
    """Open a directory without following symlinks in its path."""
    path = directory.absolute()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:]:
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except FileNotFoundError:
                if not create:
                    raise
                with suppress(FileExistsError):
                    os.mkdir(component, 0o700, dir_fd=descriptor)
                child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        yield descriptor
    finally:
        os.close(descriptor)


def read_bounded_file(
    path: Path,
    maximum_bytes: int,
    *,
    nofollow_parents: bool = False,
    directory_fd: int | None = None,
) -> bytes:
    """Read a regular file through a verified descriptor up to a strict limit."""
    if nofollow_parents:
        with open_local_directory(path.parent) as parent:
            return read_bounded_file(Path(path.name), maximum_bytes, directory_fd=parent)
    location = path if directory_fd is None else Path(path.name)
    descriptor = os.open(
        location, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd,
    )
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise OSError(f"expected a regular file: {path}")
        if metadata.st_size > maximum_bytes:
            raise FileTooLarge(f"file exceeds the {maximum_bytes}-byte limit: {path}")
        data = bytearray()
        while len(data) <= maximum_bytes:
            chunk = os.read(descriptor, min(65_536, maximum_bytes + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
        if len(data) > maximum_bytes:
            raise FileTooLarge(f"file exceeds the {maximum_bytes}-byte limit: {path}")
        if (
            len(data) != metadata.st_size
            or os.fstat(descriptor).st_mtime_ns != metadata.st_mtime_ns
        ):
            raise OSError(f"file changed while reading: {path}")
        return bytes(data)
    finally:
        os.close(descriptor)


def require_regular_local_file(name: str, directory_fd: int) -> None:
    """Accept an existing regular file or an unused name."""
    try:
        metadata = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(metadata.st_mode):
        raise OSError(f"refusing a symlink or non-regular file: {name}")


def remove_local_files(*paths: Path) -> None:
    """Validate all cleanup targets before removing any of them."""
    with ExitStack() as stack:
        targets = []
        for path in paths:
            try:
                directory = stack.enter_context(open_local_directory(path.parent))
            except FileNotFoundError:
                continue
            require_regular_local_file(path.name, directory)
            targets.append((path.name, directory))
        for name, directory in targets:
            with suppress(FileNotFoundError):
                os.unlink(name, dir_fd=directory)


def atomic_owner_write(
    destination: Path, payload: bytes, *, directory_fd: int | None = None,
) -> None:
    """Atomically publish a complete owner-only file in a verified directory."""
    if not isinstance(payload, bytes):
        raise TypeError("atomic local payload must be bytes")
    with atomic_owner_descriptor(destination, directory_fd=directory_fd) as descriptor:
        remaining = memoryview(payload)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("atomic local write did not complete")
            remaining = remaining[written:]


@contextmanager
def atomic_owner_descriptor(
    destination: Path, *, directory_fd: int | None = None,
) -> Iterator[int]:
    """Provide a temporary file descriptor and publish it after a successful write."""
    if directory_fd is None:
        with (
            open_local_directory(destination.parent) as parent,
            atomic_owner_descriptor(Path(destination.name), directory_fd=parent) as descriptor,
        ):
            yield descriptor
        return
    name = destination.name
    require_regular_local_file(name, directory_fd)
    temporary = f".{name}.{secrets.token_hex(16)}.tmp"
    descriptor = os.open(
        temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
        dir_fd=directory_fd,
    )
    replaced = False
    try:
        try:
            os.fchmod(descriptor, 0o600)
            yield descriptor
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
        replaced = True
    finally:
        if not replaced:
            with suppress(OSError):
                os.unlink(temporary, dir_fd=directory_fd)
