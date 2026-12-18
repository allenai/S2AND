"""Exercise native source freshness, the pytest gate, and uv cache invalidation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from functools import partial
from pathlib import Path
from types import ModuleType

import pytest

from tests import conftest
from tests.rust_build_freshness import (
    CLEAN_COMMAND,
    REBUILD_COMMAND,
    duplicate_package_metadata_message,
    rust_source_digest,
    stale_rust_extension_message,
)

pytestmark = pytest.mark.tooling

_TREE = {
    "Cargo.toml": b"[package]\n",
    "Cargo.lock": b"# lock\n",
    "build.rs": b"fn main() {}\n",
    "src/lib.rs": b"pub fn f() {}\n",
    "src/nested/mod.rs": b"pub fn g() {}\n",
    "vendor/cld2/Cargo.toml": b"[package]\n",
    "vendor/cld2/src/lib.rs": b"pub fn h() {}\n",
    "vendor/cld2-sys/Cargo.toml": b"[package]\n",
    "vendor/cld2-sys/build.rs": b"fn main() {}\n",
    "vendor/cld2-sys/src/lib.rs": b"pub fn ffi() {}\n",
    "vendor/cld2-sys/cld2/internal/detect.cc": b"int detect() { return 0; }\n",
}


def _write_tree(root: Path, files: dict[str, bytes]) -> Path:
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return root


def test_source_digest_is_deterministic_and_tracks_build_inputs(tmp_path: Path) -> None:
    forward = _write_tree(tmp_path / "forward", _TREE)
    reverse = _write_tree(tmp_path / "reverse", dict(reversed(list(_TREE.items()))))
    baseline = rust_source_digest(forward)
    assert baseline.startswith("v1:")
    assert rust_source_digest(reverse) == baseline

    _write_tree(reverse, {"target/generated.rs": b"pub fn ignored() {}\n"})
    assert rust_source_digest(reverse) == baseline

    source_file = forward / "src/lib.rs"
    stat = source_file.stat()
    source_file.write_bytes(b"pub fn f() { }\n")
    os.utime(source_file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert rust_source_digest(forward) != baseline

    (reverse / "Cargo.toml").write_bytes(b"[package]\nname = 'probe'\n")
    assert rust_source_digest(reverse) != baseline


def test_pytest_gate_rejects_stale_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    source = _write_tree(tmp_path / "s2and_rust", _TREE)
    digest = rust_source_digest(source)
    native = ModuleType("s2and._s2and_rust")
    native.__file__ = str(tmp_path / "_s2and_rust.pyd")
    monkeypatch.setattr(native, "get_build_info", lambda: {"source_digest": digest}, raising=False)
    monkeypatch.setitem(sys.modules, "s2and._s2and_rust", native)
    monkeypatch.setattr(conftest, "stale_rust_extension_message", partial(stale_rust_extension_message, source))
    conftest.pytest_sessionstart(request.session)

    (source / "src/lib.rs").write_bytes(b"pub fn changed() {}\n")
    with pytest.raises(pytest.exit.Exception, match="built from different sources") as caught:
        conftest.pytest_sessionstart(request.session)
    assert caught.value.returncode == pytest.ExitCode.USAGE_ERROR
    assert all(value in str(caught.value) for value in (native.__file__, REBUILD_COMMAND, CLEAN_COMMAND))


def test_pytest_gate_rejects_duplicate_package_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    installed, checkout = tmp_path / "site-packages", tmp_path / "checkout"
    _write_tree(installed, {"s2and-1.0.dist-info/METADATA": b"Metadata-Version: 2.1\nName: s2and\nVersion: 1.0\n"})
    _write_tree(checkout, {"s2and.egg-info/PKG-INFO": b"Metadata-Version: 2.1\nName: s2and\nVersion: 0.9\n"})
    monkeypatch.setattr(
        conftest,
        "duplicate_package_metadata_message",
        partial(duplicate_package_metadata_message, [str(installed), str(checkout)]),
    )

    with pytest.raises(pytest.exit.Exception, match="Found several s2and metadata copies") as caught:
        conftest.pytest_sessionstart(request.session)
    assert caught.value.returncode == pytest.ExitCode.USAGE_ERROR
    assert all(value in str(caught.value) for value in (f"1.0 in {installed}", f"0.9 in {checkout}", "s2and.egg-info"))


def test_uv_cache_keys_track_native_sources_and_notices(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is required to exercise local package cache invalidation")

    manifest = Path(__file__).resolve().parents[1] / "pyproject.toml"
    config = tomllib.loads(manifest.read_text(encoding="utf-8"))
    keys = config["tool"]["uv"]["cache-keys"]
    licenses = config["project"]["license-files"]
    assert set(licenses) <= {key["file"] for key in keys}

    package = tmp_path / "package"
    source = _write_tree(package / "s2and_rust", _TREE)
    cache_keys = ", ".join("{ file = " + json.dumps(key["file"]) + " }" for key in keys)
    _write_tree(
        package,
        {
            "pyproject.toml": (
                '[project]\nname = "s2and"\nversion = "0.0.0"\nrequires-python = ">=3.11"\n'
                '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
                f"[tool.uv]\ncache-keys = [{cache_keys}]\n"
            ).encode(),
            "backend.py": b"""\
from pathlib import Path
from zipfile import ZipFile

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    counter = Path(__file__).with_name('build_count.txt')
    with counter.open('a') as log:
        log.write('built\\n')
    name = 's2and-0.0.0-py3-none-any.whl'
    dist = 's2and-0.0.0.dist-info'
    with ZipFile(Path(wheel_directory) / name, 'w') as wheel:
        wheel.writestr(dist + '/METADATA', 'Metadata-Version: 2.1\\nName: s2and\\nVersion: 0.0.0\\n')
        wheel.writestr(dist + '/WHEEL', 'Wheel-Version: 1.0\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n')
        wheel.writestr(dist + '/RECORD', '')
    return name
""",
            **dict.fromkeys(licenses, b"Original notice\n"),
        },
    )

    project = _write_tree(
        tmp_path / "project",
        {
            "pyproject.toml": b'[project]\nname = "freshness-probe-host"\nversion = "0.0.0"\n'
            b'requires-python = ">=3.11"\ndependencies = ["s2and"]\n'
            b'[tool.uv.sources]\ns2and = { path = "../package" }\n',
        },
    )
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env["UV_PROJECT_ENVIRONMENT"] = str(project / ".venv")
    command = [uv, "--cache-dir", str(tmp_path / "cache"), "sync", "--python", sys.executable, "--offline"]

    def sync_build_count() -> int:
        result = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True, check=False, timeout=45)
        assert result.returncode == 0, result.stdout + result.stderr
        return len((package / "build_count.txt").read_text(encoding="utf-8").splitlines())

    assert sync_build_count() == 1
    _write_tree(source, {"target/generated.rs": b"pub fn ignored() {}\n"})
    assert sync_build_count() == 1
    (source / "src/nested/mod.rs").write_bytes(b"pub fn g() { /* changed */ }\n")
    assert sync_build_count() == 2
    (package / licenses[-1]).write_bytes(b"Updated notice\n")
    assert sync_build_count() == 3
