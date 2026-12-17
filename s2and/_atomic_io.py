"""Cross-platform primitives for durable artifact publication."""

from __future__ import annotations

import errno
import gc
import json
import logging
import math
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Never
from uuid import uuid4

logger = logging.getLogger(__name__)

_DEFAULT_LOCK_TIMEOUT_SECONDS = 60.0
_DEFAULT_LOCK_POLL_SECONDS = 0.05


def _lock_contention_errno() -> tuple[int, ...]:
    """Return error numbers that mean another process owns the lock."""

    if os.name == "nt":
        return (errno.EACCES,)
    return (errno.EACCES, errno.EAGAIN)


@contextmanager
def exclusive_file_lock(
    path: str | Path,
    *,
    timeout_seconds: float = _DEFAULT_LOCK_TIMEOUT_SECONDS,
    poll_interval_seconds: float = _DEFAULT_LOCK_POLL_SECONDS,
) -> Iterator[None]:
    """Hold a bounded exclusive process lock on one persistent lock file.

    Args:
        path: Persistent file whose first byte is used for the process lock.
        timeout_seconds: Maximum time to wait for another process to release the
            lock. A zero timeout performs one non-blocking acquisition attempt.
        poll_interval_seconds: Delay between acquisition attempts.

    Raises:
        ValueError: If either timing argument is outside its supported range.
        TimeoutError: If the lock remains held for ``timeout_seconds``.
    """

    if not math.isfinite(timeout_seconds) or timeout_seconds < 0:
        raise ValueError(f"timeout_seconds must be finite and non-negative, got {timeout_seconds}")
    if not math.isfinite(poll_interval_seconds) or poll_interval_seconds <= 0:
        raise ValueError(f"poll_interval_seconds must be finite and positive, got {poll_interval_seconds}")

    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        lock_file.seek(0)
        started_at = time.monotonic()
        deadline = started_at + timeout_seconds
        attempts = 0
        if os.name == "nt":
            import msvcrt

            while True:
                attempts += 1
                lock_file.seek(0)
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in _lock_contention_errno():
                        raise
                    _wait_for_lock_retry(
                        lock_path,
                        started_at=started_at,
                        deadline=deadline,
                        attempts=attempts,
                        poll_interval_seconds=poll_interval_seconds,
                        cause=exc,
                    )
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            while True:
                attempts += 1
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in _lock_contention_errno():
                        raise
                    _wait_for_lock_retry(
                        lock_path,
                        started_at=started_at,
                        deadline=deadline,
                        attempts=attempts,
                        poll_interval_seconds=poll_interval_seconds,
                        cause=exc,
                    )
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _wait_for_lock_retry(
    lock_path: Path,
    *,
    started_at: float,
    deadline: float,
    attempts: int,
    poll_interval_seconds: float,
    cause: OSError,
) -> None:
    """Wait for another lock attempt or raise the final timeout error."""

    now = time.monotonic()
    remaining_seconds = deadline - now
    if remaining_seconds <= 0:
        _raise_lock_timeout(
            lock_path,
            started_at=started_at,
            now=now,
            attempts=attempts,
            cause=cause,
        )
    time.sleep(min(poll_interval_seconds, remaining_seconds))
    now = time.monotonic()
    if now >= deadline:
        _raise_lock_timeout(
            lock_path,
            started_at=started_at,
            now=now,
            attempts=attempts,
            cause=cause,
        )


def _raise_lock_timeout(
    lock_path: Path,
    *,
    started_at: float,
    now: float,
    attempts: int,
    cause: OSError,
) -> Never:
    """Raise and log one contextual lock-acquisition timeout."""

    elapsed_seconds = now - started_at
    message = (
        f"timed out acquiring exclusive file lock {lock_path} after "
        f"{elapsed_seconds:.3f} seconds and {attempts} attempts"
    )
    logger.error(message)
    raise TimeoutError(message) from cause


def write_fresh_json(
    path: str | Path, payload: Mapping[str, Any] | Sequence[Any], *, private: bool = False, sort_keys: bool = True
) -> None:
    """Publish one new JSON report; refuse an existing output and leave no staging file behind.

    The staging file is linked into place, so the output appears whole or not
    at all, and a concurrent writer of the same path fails instead of
    replacing it.

    Args:
        path: Destination for the published report.
        payload: Report data to serialize.
        private: Use mode 0600 instead of 0666 before applying the umask.
        sort_keys: Sort object keys before writing.

    Raises:
        FileExistsError: The output path already exists.
    """

    _publish_json(Path(path), payload, private=private, sort_keys=sort_keys, replace=False)


def replace_json(path: Path, payload: Mapping[str, Any] | Sequence[Any], *, private: bool = False) -> None:
    """Replace UTF-8 JSON atomically, with mode 0600 before umask when private."""
    _publish_json(path, payload, private=private, sort_keys=True, replace=True)


def _publish_json(
    path: Path, payload: Mapping[str, Any] | Sequence[Any], *, private: bool, sort_keys: bool, replace: bool
) -> None:
    if not replace and path.exists():
        raise FileExistsError(f"Report output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = (json.dumps(payload, indent=2, sort_keys=sort_keys) + "\n").encode("utf-8")
    staging = path.with_name(f".s2and-{uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    descriptor = os.open(staging, flags, 0o600 if private else 0o666)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(contents)
            output.flush()
            os.fsync(output.fileno())
        if replace:
            staging.replace(path)
        else:
            os.link(staging, path)
        fsync_directory(path.parent)
    finally:
        staging.unlink(missing_ok=True)


def fsync_directory(path: str | Path) -> None:
    """Durably flush directory-entry changes where the platform supports it."""

    if os.name == "nt":
        return
    descriptor = os.open(Path(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def rename_with_retry(src: Path, dst: Path, *, attempts: int = 8) -> None:
    """Rename a staged directory into place, retrying while Windows still holds a file inside it open.

    A scanner or an Arrow buffer awaiting collection can keep a handle for a moment after the writer closes.

    Args:
        src: Staged directory or file.
        dst: Final path, which must not exist.
        attempts: Total tries before the last error propagates.
    """
    for attempt in range(attempts):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            gc.collect()
            time.sleep(0.05 * (attempt + 1))
