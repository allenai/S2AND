"""Fingerprint bundle contents and paths."""

from __future__ import annotations

import hashlib
from pathlib import Path

# The shipped 1.5 reference is bound to the published inference bundle, including its linkage settings.
SHIPPED_MANIFEST_SHA256 = "be6d25f4d4a73c4e5c24ba9a6767619b89172cd81f1e3f58b8a83cc781bfdbb2"
# Historical 1.4 inference manifest, retained only for extracting the archived C control parameters.
V14_MANIFEST_SHA256 = "7b8fc77341a0061eac3b4b24805d55e84a47b1f47cb0e7bef0738bcc9461db2b"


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
