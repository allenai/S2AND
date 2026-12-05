"""Small boundary checks shared by the count producers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection
from pathlib import Path


def validate_input_file(path: Path, *, option: str) -> Path:
    """Resolve one required input file before announcing a run plan."""

    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{option} does not exist or is not a file: {resolved}")
    return resolved


def emit_jsonl(payload: object) -> None:
    """Write and flush one machine-readable progress record."""

    print(json.dumps(payload, sort_keys=True), flush=True)


def validate_output_container(output_dir: Path, *, publication_path: Path) -> Path:
    """Resolve an output container and require a fresh publication path."""

    resolved = output_dir.resolve()
    publication = publication_path.resolve()
    if resolved.exists() and not resolved.is_dir():
        raise NotADirectoryError(f"output path is not a directory: {resolved}")
    if publication.exists():
        raise FileExistsError(f"publication target already exists: {publication}")
    ancestor = resolved
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise NotADirectoryError(f"output parent is not a directory: {ancestor}")
    return resolved


def load_guardrails(path: Path | None, *, fields: Collection[str]) -> dict[str, int]:
    """Load one strict positive-integer guardrail object."""

    if path is None:
        raise ValueError("--guardrails-json is required")
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"guardrail file does not exist or is not a file: {resolved}")
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"guardrail file is invalid JSON: {resolved}") from error
    expected = set(fields)
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"guardrail fields must be exactly {sorted(expected)}")
    for field, item in value.items():
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ValueError(f"guardrail {field!r} must be a positive integer")
    return value


def normalizer_sha256() -> str:
    """Hash the name normalizer that this run actually loads.

    The rules live in the native extension, so the hash covers the loaded
    extension's source digest and its surname-variant table, plus every source
    file of the `s2and.text` package that forwards to it. Hashing checkout
    files would label an old binary with new rules. Any Rust edit changes the
    source digest, so a count run cannot resume across one.

    Returns:
        A hex SHA-256 over those parts, each length-prefixed.
    """
    import s2and.text as text_package
    from s2and.runtime import load_s2and_rust_extension

    build_info = load_s2and_rust_extension().get_build_info()
    root = Path(text_package.__file__).resolve().parent
    parts: list[bytes] = [
        str(build_info["source_digest"]).encode("utf-8"),
        str(build_info["surname_variants"]).encode("utf-8"),
    ]
    for path in sorted(root.rglob("*.py")):
        parts += [path.relative_to(root).as_posix().encode("utf-8"), path.read_bytes()]
    digest = hashlib.sha256()
    for part in parts:
        # Length prefixes keep part boundaries unambiguous.
        digest.update(len(part).to_bytes(8, "big") + part)
    return digest.hexdigest()
