"""Check each wheel and sdist for required data, license notices, and stray data files.

The install smokes prove that an archive imports and predicts. They cannot see what else an
archive carries. Maturin packs every unignored file under ``s2and/``, so every file under
``s2and/data/`` must be declared in ``pyproject.toml``. The production model ships separately,
so an archive must hold neither a model nor a default-model declaration.
"""

from __future__ import annotations

import argparse
import tarfile
import tomllib
import zipfile
from pathlib import Path

DATA_PREFIX = "s2and/data/"
REQUIRED_DATA_PATHS = frozenset(
    {
        "s2and/data/s2and_name_tuples_canonical.txt",
        "s2and/data/first_k_letter_counts_from_orcid.json",
        "s2and/data/first_k_letter_counts_from_orcid.manifest.json",
        "s2and/data/orcid_prefix_counts_v1_4/first_k_letter_counts_from_orcid.json",
        "s2and/data/orcid_prefix_counts_v1_4/first_k_letter_counts_from_orcid.manifest.json",
    }
)
DEFAULT_PRODUCTION_MODEL_PATH = "s2and/data/default_production_model.json"
LICENSE_PATHS = (
    "LICENSE",
    "LICENSE-DATA",
    "s2and_rust/THIRD_PARTY_NOTICES.md",
    "s2and_rust/vendor/cld2/LICENSE-APACHE.txt",
    "s2and_rust/vendor/cld2/UNLICENSE.txt",
)


def _archive_members(archive: Path) -> tuple[set[str], dict[str, bytes]]:
    """Return the packaged data paths and the license notice bytes, keyed by source-tree path."""
    data: set[str] = set()
    notices: dict[str, bytes] = {}
    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as wheel:
            for name in wheel.namelist():
                _, in_licenses, notice = name.partition(".dist-info/licenses/")
                if in_licenses:
                    notices[notice] = wheel.read(name)
                elif name.startswith(DATA_PREFIX) and not name.endswith("/"):
                    data.add(name)
    else:
        with tarfile.open(archive, "r:gz") as sdist:
            for member in sdist.getmembers():
                path = member.name.partition("/")[2]
                if path.startswith(DATA_PREFIX) and member.isfile():
                    data.add(path)
                elif path in LICENSE_PATHS and (source := sdist.extractfile(member)) is not None:
                    notices[path] = source.read()
    return data, notices


def verify_production_model_distributions(*, dist_dir: Path, source_root: Path) -> list[Path]:
    """Validate every wheel and source archive under ``dist_dir`` and return them."""
    archives = sorted([*dist_dir.glob("s2and-*.whl"), *dist_dir.glob("s2and-*.tar.gz")])
    if not archives:
        raise ValueError("expected at least one s2and distribution")
    config = tomllib.loads((source_root / "pyproject.toml").read_text(encoding="utf-8"))
    declared = {entry["path"] for entry in config["tool"]["maturin"]["include"]}
    for archive in archives:
        data, notices = _archive_members(archive)
        if missing := sorted(REQUIRED_DATA_PATHS - data):
            raise ValueError(f"{archive.name} is missing required data files: {missing}")
        models = sorted(
            path
            for path in data
            if path == DEFAULT_PRODUCTION_MODEL_PATH or path.startswith(f"{DATA_PREFIX}production_model_v")
        )
        if models:
            raise ValueError(f"{archive.name} contains forbidden production model paths: {models}")
        if undeclared := sorted(data - declared):
            raise ValueError(f"{archive.name} contains undeclared data files: {undeclared}")
        for path in LICENSE_PATHS:
            if notices.get(path) != (source_root / path).read_bytes():
                raise ValueError(f"{archive.name}: missing or changed license notice {path}")
    return archives


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"))
    parser.add_argument("--source-root", type=Path, default=Path("."))
    args = parser.parse_args()
    for archive in verify_production_model_distributions(dist_dir=args.dist_dir, source_root=args.source_root):
        print(f"Verified data files and license notices: {archive}")


if __name__ == "__main__":
    main()
