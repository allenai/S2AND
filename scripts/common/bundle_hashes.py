"""Fingerprint bundle contents and paths."""

from __future__ import annotations

import hashlib
from pathlib import Path


def hash_directory(path: Path) -> tuple[int, int, str]:
    """Return the total size, latest modification time, and directory content digest."""
    digest = hashlib.sha256()
    digest.update(b"s2and-directory-fingerprint-v1\0")
    total_size = 0
    max_mtime_ns = int(path.stat().st_mtime_ns)
    for child in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        rel_path = child.relative_to(path).as_posix()
        child_stat = child.stat()
        total_size += int(child_stat.st_size)
        max_mtime_ns = max(max_mtime_ns, int(child_stat.st_mtime_ns))
        rel_bytes = rel_path.encode("utf-8")
        digest.update(len(rel_bytes).to_bytes(8, "little", signed=False))
        digest.update(rel_bytes)
        digest.update(int(child_stat.st_size).to_bytes(8, "little", signed=False))
        with child.open("rb") as infile:
            for chunk in iter(lambda: infile.read(1024 * 1024), b""):
                digest.update(chunk)
    return total_size, max_mtime_ns, digest.hexdigest()
