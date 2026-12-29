"""Smoke-test CI orchestration, generated files, and release archives."""

from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts.dev import run_ci_locally as run_ci
from scripts.dev import sync_feature_schema, sync_version
from scripts.release.verification.verify_production_model_distributions import (
    LICENSE_PATHS,
    verify_production_model_distributions,
)
from tests.shell_helpers import run_bash

pytestmark = pytest.mark.tooling

RELEASE_MEMBERS = {
    "s2and/data/s2and_name_tuples_canonical.txt": b"alice\talicia\n",
    "s2and/data/first_k_letter_counts_from_orcid.json": b"{}\n",
    "s2and/data/first_k_letter_counts_from_orcid.manifest.json": b"{}\n",
    "s2and/data/orcid_prefix_counts_v1_4/first_k_letter_counts_from_orcid.json": b'{"ale":{"alx":10}}\n',
    "s2and/data/orcid_prefix_counts_v1_4/first_k_letter_counts_from_orcid.manifest.json": b"{}\n",
    "s2and/arrow_schema_contract.json": b"{}\n",
}
ORCID_COUNTS = "first_k_letter_counts_from_orcid.json"
LICENSE_MEMBERS = {path: f"license text: {path}".encode() for path in LICENSE_PATHS}
PACKAGE_MEMBERS = {**RELEASE_MEMBERS, "s2and/__init__.py": b""}


def test_local_ci_lint_and_typecheck_and_test_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(run_ci, "run_uv", lambda args, *, env=None: calls.append(args))
    monkeypatch.setattr(run_ci, "ensure_rust_on_path", lambda: calls.append(["ensure-rust"]))
    monkeypatch.setattr(run_ci, "sync_deps", lambda *, lock_present: calls.append(["sync-deps", str(lock_present)]))
    monkeypatch.setattr(run_ci, "run_native_rust_checks", lambda: calls.append(["check-rust"]))
    monkeypatch.setattr(run_ci, "run_ty_checks", lambda: calls.append(["typecheck"]))

    run_ci.run_lint_job()
    ruff = run_ci.exact_dev_tool_requirement("ruff")
    assert sorted(calls) == sorted(
        [
            ["run", "--no-project", "python", "scripts/dev/sync_version.py", "--check"],
            ["run", "--no-project", "python", "scripts/dev/sync_feature_schema.py", "--check"],
            ["tool", "run", "--isolated", ruff, "check", "s2and", "scripts", "tests"],
            ["tool", "run", "--isolated", ruff, "format", "--check", "s2and", "scripts", "tests"],
        ]
    )

    calls.clear()
    run_ci.run_typecheck_and_test_job(lock_present=True, pytest_workers="0")
    smoke = ["run", "--no-sync", "python", "scripts/release/verification/smoke_installed_rust_api.py"]
    tests = ["run", "--no-sync", "pytest", "-ra", "tests/", "-n", "0", "--cov=s2and", "--cov-report=term-missing"]
    assert smoke in calls
    assert tests in calls
    assert ["ensure-rust"] in calls
    assert ["sync-deps", "True"] in calls
    assert ["check-rust"] in calls
    assert ["typecheck"] in calls


@pytest.mark.parametrize(
    ("staged", "check_status", "write_status", "sync_status", "expected_status"),
    [
        ("README.md", 1, 0, 0, 0),
        ("VERSION", 0, 0, 0, 0),
        ("VERSION", 1, 0, 0, 0),
        ("VERSION", 1, 9, 0, 9),
        ("VERSION", 1, 0, 8, 8),
    ],
    ids=["unrelated-change", "already-synchronized", "update-and-stage", "manifest-failure", "sync-failure"],
)
def test_version_hook_checks_before_sync(
    tmp_path: Path, staged: str, check_status: int, write_status: int, sync_status: int, expected_status: int
) -> None:
    """Only a successful update should trigger formatting and staging."""
    hook = (sync_version.ROOT / ".githooks" / "pre-commit").read_text(encoding="utf-8")
    commands = r"""
git() {
    case "$1" in
        rev-parse) pwd ;;
        diff) echo "$STAGED_FILES" ;;
        add) printf '%s\n' "${@:2}" > staged ;;
        *) return 97 ;;
    esac
}
uv() {
    echo "$*" >> calls
    case "$*" in
        'run --no-project python scripts/dev/sync_version.py --check') return "$CHECK_STATUS" ;;
        'run --no-project python scripts/dev/sync_version.py --print-targets')
            printf 'VERSION\r\nfolder with spaces/manifest.toml\r\nuv.lock\r\n' ;;
        'run --no-project python scripts/dev/sync_version.py') return "$WRITE_STATUS" ;;
        'sync --extra dev') return "$SYNC_STATUS" ;;
        'run --active --no-project ruff format scripts/dev/sync_version.py') return 0 ;;
        *) return 98 ;;
    esac
}
"""
    env = {
        "STAGED_FILES": staged,
        "CHECK_STATUS": str(check_status),
        "WRITE_STATUS": str(write_status),
        "SYNC_STATUS": str(sync_status),
    }
    result = run_bash(commands + hook, cwd=tmp_path, env=env)
    assert result.returncode == expected_status, result.stdout + result.stderr
    staged_files = tmp_path / "staged"
    calls = tmp_path / "calls"
    if staged != "VERSION":
        assert not calls.exists()
        assert not staged_files.exists()
        return

    script = "run --no-project python scripts/dev/sync_version.py"
    expected = [f"{script} --check"]
    if check_status:
        expected.extend([f"{script} --print-targets", script])
        if not write_status:
            expected.append("sync --extra dev")
    if check_status and not expected_status:
        expected.append("run --active --no-project ruff format scripts/dev/sync_version.py")
        assert staged_files.read_text().splitlines() == ["VERSION", "folder with spaces/manifest.toml", "uv.lock"]
    else:
        assert not staged_files.exists()
    assert calls.read_text().splitlines() == expected


def test_sync_version_rewrites_python_and_cargo(tmp_path: Path) -> None:
    (tmp_path / "s2and_rust").mkdir()
    (tmp_path / "VERSION").write_text("0.50.0b1\n", encoding="utf-8")
    versions = {
        "pyproject.toml": ("[project]", "s2and", "0.50.0b1"),
        "uv.lock": ("[[package]]", "s2and", "0.50.0b1"),
        "s2and_rust/Cargo.toml": ("[package]", "s2and_rust", "0.50.0-beta.1"),
        "s2and_rust/Cargo.lock": ("[[package]]", "s2and_rust", "0.50.0-beta.1"),
    }
    for file, (section, name, _) in versions.items():
        (tmp_path / file).write_text(f'{section}\nname = "{name}"\nversion = "0.49.0"\n', encoding="utf-8")

    version = sync_version.read_version(tmp_path)
    with pytest.raises(SystemExit, match="Version mismatch"):
        sync_version.verify_version(version, root=tmp_path)
    sync_version.sync_version(version, root=tmp_path)
    sync_version.verify_version(version, root=tmp_path)
    for file, (_, _, expected) in versions.items():
        assert f'version = "{expected}"' in (tmp_path / file).read_text(encoding="utf-8")


def test_feature_schema_is_synchronized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync_feature_schema.main(["--check"])
    generated = sync_feature_schema.RUST_PATH.read_bytes()
    schema = tmp_path / "feature_schema.rs"
    monkeypatch.setattr(sync_feature_schema, "RUST_PATH", schema)
    sync_feature_schema.main([])
    sync_feature_schema.main(["--check"])
    assert schema.read_bytes() == generated


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("complete", None),
        ("missing-license", "missing or changed license notice"),
        ("missing-asset", "missing required data files"),
        ("model", "forbidden production model paths"),
        ("undeclared", "undeclared data files"),
    ],
)
def test_distribution_data_and_licenses(tmp_path: Path, change: str, message: str | None) -> None:
    sdist_members = {**PACKAGE_MEMBERS, **LICENSE_MEMBERS}
    for name, content in sdist_members.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    declared = ", ".join("{ path = " + json.dumps(path) + " }" for path in sorted(RELEASE_MEMBERS))
    (tmp_path / "pyproject.toml").write_text(f"[tool.maturin]\ninclude = [{declared}]\n", encoding="utf-8")

    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    wheel_path = dist_dir / "s2and-0.0.0-cp311-cp311-win_amd64.whl"
    with zipfile.ZipFile(wheel_path, "w") as wheel:
        for path, content in PACKAGE_MEMBERS.items():
            if not (change == "missing-asset" and path.endswith("orcid_prefix_counts_v1_4/" + ORCID_COUNTS)):
                wheel.writestr(path, content)
        if change == "model":
            wheel.writestr("s2and/data/production_model_v1.5/manifest.json", b"{}")
        if change == "undeclared":
            wheel.writestr("s2and/data/private_labels.json", b"{}")
        wheel.writestr("s2and/_s2and_rust.cp311-win_amd64.pyd", b"native")
        wheel.writestr("s2and-0.0.0.dist-info/METADATA", b"Name: s2and\n")
        for path, content in LICENSE_MEMBERS.items():
            if not (change == "missing-license" and path == LICENSE_PATHS[0]):
                wheel.writestr(f"s2and-0.0.0.dist-info/licenses/{path}", content)

    sdist_path = dist_dir / "s2and-0.0.0.tar.gz"
    with tarfile.open(sdist_path, "w:gz") as sdist:
        for path, content in sdist_members.items():
            member = tarfile.TarInfo(f"s2and-0.0.0/{path}")
            member.size = len(content)
            sdist.addfile(member, io.BytesIO(content))

    if message is None:
        assert verify_production_model_distributions(dist_dir=dist_dir, source_root=tmp_path) == [
            wheel_path,
            sdist_path,
        ]
    else:
        with pytest.raises(ValueError, match=message):
            verify_production_model_distributions(dist_dir=dist_dir, source_root=tmp_path)
