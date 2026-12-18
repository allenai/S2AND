"""Tests for cross-platform durable publication primitives, SHA-256 helpers, and lazy path config."""

from __future__ import annotations

import errno
import importlib
import multiprocessing
import os
import stat
import time
from pathlib import Path
from typing import Any

import pytest

import s2and._atomic_io as atomic_io_module
import s2and.consts as consts_module
from s2and._atomic_io import exclusive_file_lock, rename_with_retry, replace_json, write_fresh_json
from s2and._sha256 import is_lowercase_sha256, sha256_file


def test_write_fresh_json_publishes_lf_and_refuses_replacement(tmp_path: Path) -> None:
    target = tmp_path / "reports" / "report.json"
    write_fresh_json(target, {"z": 1, "a": "é"})
    expected = b'{\n  "a": "\\u00e9",\n  "z": 1\n}\n'
    assert b"\r" not in target.read_bytes()
    assert target.read_bytes() == expected
    with pytest.raises(FileExistsError, match="Report output already exists"):
        write_fresh_json(target, {})
    assert target.read_bytes() == expected
    assert list(target.parent.iterdir()) == [target]

    replace_json(target, {"replaced": True})
    assert target.read_bytes() == b'{\n  "replaced": true\n}\n'
    assert list(target.parent.iterdir()) == [target]


def test_write_fresh_json_publishes_240_character_basename(tmp_path: Path) -> None:
    if os.name == "nt":
        # Bypass the full-path limit to exercise the filesystem's component limit.
        tmp_path = Path(f"\\\\?\\{tmp_path}")
    probe = tmp_path / ("p" * 240)
    try:
        probe.touch(exist_ok=False)
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG or getattr(exc, "winerror", None) == 206:
            pytest.skip("Filesystem does not allow a 240-character basename")
        raise

    target = tmp_path / ("r" * 235 + ".json")
    write_fresh_json(target, {"published": True})
    assert target.read_bytes() == b'{\n  "published": true\n}\n'
    assert set(tmp_path.iterdir()) == {probe, target}


@pytest.mark.skipif(os.name != "posix", reason="file modes depend on POSIX umask")
@pytest.mark.parametrize("replace", [False, True])
def test_json_publication_applies_umask(tmp_path: Path, replace: bool) -> None:
    report = tmp_path / "report.json"
    private = tmp_path / "private.json"
    previous = os.umask(0o027)
    try:
        write_fresh_json(report, {})
        write_fresh_json(private, {}, private=True)
        if replace:
            replace_json(report, {"replaced": True})
            replace_json(private, {"replaced": True}, private=True)
    finally:
        os.umask(previous)

    assert stat.S_IMODE(report.stat().st_mode) == 0o640
    assert stat.S_IMODE(private.stat().st_mode) == 0o600


def test_write_fresh_json_cleans_up_after_concurrent_create(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    link = os.link
    target = tmp_path / "report.json"
    winner = b'{"winner": true}\n'

    def create_before_link(staging: Path, destination: Path) -> None:
        destination.write_bytes(winner)
        link(staging, destination)

    monkeypatch.setattr(atomic_io_module.os, "link", create_before_link)
    with pytest.raises(FileExistsError):
        write_fresh_json(target, {"winner": False})
    assert target.read_bytes() == winner
    assert list(tmp_path.iterdir()) == [target]


def test_rename_with_retry_outlasts_a_briefly_held_handle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    staged = tmp_path / "block.partial"
    staged.mkdir()
    (staged / "signatures.arrow").write_bytes(b"rows")
    rename = Path.rename
    held = {"until": time.monotonic() + 0.05}

    def rename_after_release(self: Path, target: Path) -> Path:
        # Windows refuses to rename a directory while a file inside it is open (WinError 5).
        if time.monotonic() < held["until"]:
            raise PermissionError(5, "Access is denied")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", rename_after_release)
    rename_with_retry(staged, tmp_path / "block")
    assert (tmp_path / "block" / "signatures.arrow").read_bytes() == b"rows" and not staged.exists()

    other = tmp_path / "other.partial"
    other.mkdir()
    held["until"] = float("inf")
    with pytest.raises(PermissionError):
        rename_with_retry(other, tmp_path / "other", attempts=2)
    assert other.is_dir()


def _hold_lock_until_released(path: Path, ready: Any, release: Any, retry: Any, reacquired: Any) -> None:
    """Hold a lock until the parent has observed a bounded timeout."""
    with exclusive_file_lock(path):
        ready.set()
        if not release.wait(timeout=10):
            raise RuntimeError("contending test process did not release holder")

    if not retry.wait(timeout=10):
        raise RuntimeError("contending test process did not signal retry")
    with exclusive_file_lock(path, timeout_seconds=0.0):
        reacquired.set()


def test_exclusive_file_lock_real_contention_and_error_release(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    ready, release, retry, reacquired = (context.Event() for _ in range(4))
    lock_path = tmp_path / "publication.lock"
    holder = context.Process(target=_hold_lock_until_released, args=(lock_path, ready, release, retry, reacquired))
    holder.start()
    try:
        assert ready.wait(timeout=5)
        with pytest.raises(TimeoutError, match="1 attempts"):
            with exclusive_file_lock(lock_path, timeout_seconds=0.0):
                pytest.fail("acquired a held lock")
        started_at = time.monotonic()
        with pytest.raises(TimeoutError, match="timed out acquiring exclusive file lock"):
            with exclusive_file_lock(lock_path, timeout_seconds=0.12, poll_interval_seconds=0.02):
                pytest.fail("acquired a held lock")
        assert 0.10 <= time.monotonic() - started_at < 2.0

        release.set()
        with pytest.raises(RuntimeError, match="publication failure"):
            with exclusive_file_lock(lock_path, timeout_seconds=2.0):
                raise RuntimeError("publication failure")
        retry.set()
        assert reacquired.wait(timeout=5)
    finally:
        release.set()
        retry.set()
        holder.join(timeout=5)
        if holder.is_alive():
            holder.terminate()
            holder.join(timeout=5)
    assert holder.exitcode == 0


def test_exclusive_file_lock_deadlines_validation_and_windows_crt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    with subtests.test("unbounded-timing-rejected"):
        for timeout_seconds, poll_interval_seconds in (
            (float("inf"), 0.05),
            (1.0, 0.0),
        ):
            with pytest.raises(ValueError, match="must be finite"):
                with exclusive_file_lock(
                    tmp_path / "invalid.lock",
                    timeout_seconds=timeout_seconds,
                    poll_interval_seconds=poll_interval_seconds,
                ):
                    pass

    with subtests.test("no-retry-after-deadline"):
        clock = 0.0
        attempts = 0
        monkeypatch.setattr(atomic_io_module.time, "monotonic", lambda: clock)

        def oversleep(_seconds: float) -> None:
            nonlocal clock
            clock = 2.0

        monkeypatch.setattr(atomic_io_module.time, "sleep", oversleep)
        if os.name == "nt":
            import msvcrt

            def contend(_fd: int, mode: int, _len: int) -> None:
                nonlocal attempts
                if mode == msvcrt.LK_NBLCK:
                    attempts += 1
                    raise OSError(errno.EACCES, "simulated contention")

            monkeypatch.setattr(msvcrt, "locking", contend)
        else:
            import fcntl

            def contend_posix(_fd: int, _op: int) -> None:
                nonlocal attempts
                attempts += 1
                raise OSError(errno.EAGAIN, "simulated contention")

            monkeypatch.setattr(fcntl, "flock", contend_posix)

        with pytest.raises(TimeoutError, match="after 2.000 seconds and 1 attempts"):
            with exclusive_file_lock(tmp_path / "deadline.lock", timeout_seconds=1.0, poll_interval_seconds=0.1):
                pass
        assert attempts == 1

    if os.name == "nt":
        import msvcrt

        with subtests.test("windows-crt-retries-past-10s-window"):
            win_clock = 0.0
            win_attempts = 0
            monkeypatch.setattr(atomic_io_module.time, "monotonic", lambda: win_clock)

            def advance(sec: float) -> None:
                nonlocal win_clock
                win_clock += sec

            def contend_window(_fd: int, mode: int, _len: int) -> None:
                nonlocal win_attempts
                if mode == msvcrt.LK_NBLCK:
                    win_attempts += 1
                    if win_clock <= 10.5:
                        raise OSError(errno.EACCES, "simulated contention")

            monkeypatch.setattr(atomic_io_module.time, "sleep", advance)
            monkeypatch.setattr(msvcrt, "locking", contend_window)
            with exclusive_file_lock(tmp_path / "win.lock", timeout_seconds=15.0, poll_interval_seconds=0.1):
                pass
            assert win_clock > 10.5 and win_attempts > 100

        with subtests.test("windows-unexpected-io-error-not-retried"):
            io_calls = 0

            def fail_lock(_fd: int, _mode: int, _len: int) -> None:
                nonlocal io_calls
                io_calls += 1
                raise OSError(errno.EIO, "simulated IO failure")

            monkeypatch.setattr(msvcrt, "locking", fail_lock)
            with pytest.raises(OSError, match="simulated IO failure"):
                with exclusive_file_lock(tmp_path / "eio.lock"):
                    pass
            assert io_calls == 1


def test_sha256_and_deferred_consts_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"abc")
    assert sha256_file(payload) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    for case_id, value, expected in (
        ("mixed-hex-digest", "0123456789abcdef" * 4, True),
        ("uppercase", "A" * 64, False),
        ("none", None, False),
    ):
        assert is_lowercase_sha256(value) is expected, case_id

    module = importlib.reload(consts_module)
    monkeypatch.delenv(module.CONFIG_LOCATION_ENV, raising=False)
    monkeypatch.setattr(module, "CONFIG_LOCATION", "/definitely/missing/path_config.json")
    module.__dict__["_CONFIG"] = None
    with pytest.raises(FileNotFoundError, match="path config"):
        _ = module.CONFIG["main_data_dir"]
