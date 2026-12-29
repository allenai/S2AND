"""Exercise real command ownership and durable bounded-run records."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock, patch

import psutil
import pytest

pytestmark = pytest.mark.tooling

RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "dev" / "run_bounded.py"
CHILD_PYTHON = getattr(sys, "_base_executable", sys.executable)


def arguments(output: Path, code: str, *, seconds: float | None = 20) -> list[str]:
    """Keep each test command within an explicit small resource bound."""
    return [
        "--output-dir",
        str(output),
        *(["--no-deadline"] if seconds is None else ["--max-seconds", str(seconds)]),
        "--max-rss-gib",
        "1",
        "--",
        CHILD_PYTHON,
        "-c",
        code,
    ]


def read_marker(path: Path, process: subprocess.Popen[str], timeout: float = 30) -> str:
    """Wait for an atomic publication to become readable, including on Windows."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return path.read_text(encoding="utf-8")
        except (FileNotFoundError, PermissionError) as error:
            if process.poll() is not None:
                stdout, stderr = process.communicate()
                pytest.fail(f"The supervisor exited before reading {path}: {process.returncode}\n{stdout}\n{stderr}")
            if time.monotonic() >= deadline:
                pytest.fail(f"Could not read {path}: {error}")
            time.sleep(0.015)


def test_read_marker_waits_for_readable_file() -> None:
    process = Mock(spec=subprocess.Popen)
    process.poll.return_value = None
    with patch.object(Path, "read_text", side_effect=[FileNotFoundError(), PermissionError(), "[1, 2]"]):
        assert read_marker(Path("family.json"), process) == "[1, 2]"


def test_read_marker_bounds_permission_failures() -> None:
    process = Mock(spec=subprocess.Popen)
    process.poll.return_value = None
    with patch.object(Path, "read_text", side_effect=PermissionError("locked")):
        with pytest.raises(pytest.fail.Exception, match="family.json.*locked"):
            read_marker(Path("family.json"), process, timeout=0)


def start(args: list[str], cwd: Path) -> subprocess.Popen[str]:
    """Use real processes without a shell or a dependency setup step."""
    return subprocess.Popen(
        [sys.executable, str(RUNNER), *args],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


def finish(process: subprocess.Popen[str]) -> tuple[str, str]:
    """Bound the test supervisor lifetime."""
    try:
        return process.communicate(timeout=45)
    except subprocess.TimeoutExpired:
        for child in psutil.Process(process.pid).children(recursive=True)[::-1]:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        process.kill()
        process.communicate(timeout=5)
        raise


def test_complete_lifecycle_records_thread_budget_and_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLARS_MAX_THREADS", "7")
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "7")
    output = tmp_path / "complete"
    # The command stays alive until the supervisor records its first memory sample.
    code = (
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "events, deadline = Path('complete/events.jsonl'), time.monotonic() + 20\n"
        "while time.monotonic() < deadline and not (events.exists() and 'progress' in events.read_text()):\n"
        "    time.sleep(0.02)\n"
        "Path('made.txt').write_text('ok')\n"
        "Path('env.json').write_text(json.dumps({k: os.environ.get(k) for k in "
        "['OMP_NUM_THREADS','RAYON_NUM_THREADS','POLARS_MAX_THREADS','LOKY_MAX_CPU_COUNT',"
        "'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']}))\n"
        "print('out'); print('err', file=sys.stderr)"
    )
    args = [
        "--threads",
        "1",
        "--min-free-gib",
        "0.001",
        "--expected-output",
        "made.txt",
        "--expected-output",
        "env.json",
        *arguments(output, code, seconds=None),
    ]
    process = start(args, tmp_path)
    finish(process)
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    initial = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert process.returncode == 0
    assert result["status"] == "complete"
    assert result["command_exit_code"] == 0
    assert result["max_seconds"] is None and initial["max_seconds"] is None
    assert initial["command_pid"] == result["command_pid"] and initial["status"] == "running"
    assert result["max_rss_bytes"] == 1024**3
    assert result["rss_samples"] > 0
    assert result["cleanup"]["active_processes_after"] == 0
    assert result["expected_outputs"][0]["size_bytes"] == 2
    assert (tmp_path / "made.txt").read_text(encoding="utf-8") == "ok"
    assert (output / "stdout.log").read_text().strip() == "out"
    assert (output / "stderr.log").read_text().strip() == "err"
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "start" and events[-1]["status"] == "complete"
    observed = json.loads((tmp_path / "env.json").read_text(encoding="utf-8"))
    for primary in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "POLARS_MAX_THREADS", "LOKY_MAX_CPU_COUNT"):
        assert observed[primary] == "1"
    for secondary in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert observed[secondary] == "1"
    assert result["thread_budget"]["allocated_threads"] == 1
    assert result["cpu_capacity"]["logical_cpus"] >= 1
    assert result["disk_free_bytes_at_start"] > 0
    assert "git_head" in result


def test_deadline_kills_command(tmp_path: Path) -> None:
    output = tmp_path / "deadline"
    process = start(arguments(output, "import time; time.sleep(60)", seconds=0.25), tmp_path)
    finish(process)

    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert process.returncode == 1
    assert result["status"] == "deadline"
    assert result["max_seconds"] == 0.25
    assert result["command_exit_code"] is not None
    assert result["cleanup"]["forced"]
    assert result["cleanup"]["active_processes_after"] == 0
    assert not psutil.pid_exists(result["command_pid"])


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object family containment")
def test_windows_job_kills_descendants_when_supervisor_dies(tmp_path: Path) -> None:
    output, marker = tmp_path / "hard_death", tmp_path / "family.json"
    grandchild = (
        "import json, os, sys, time; from pathlib import Path; "
        f"Path({str(marker.with_suffix('.tmp'))!r}).write_text("
        "json.dumps([int(sys.argv[1]), os.getpid()])); "
        f"Path({str(marker.with_suffix('.tmp'))!r}).rename({str(marker)!r}); "
        "time.sleep(60)"
    )
    child = (
        "import os, subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {grandchild!r}, str(os.getpid())]); "
        "time.sleep(60)"
    )
    process = start(arguments(output, child), tmp_path)
    family: list[psutil.Process] = []
    try:
        family = [psutil.Process(pid) for pid in json.loads(read_marker(marker, process))]
        initial = json.loads(read_marker(output / "run.json", process))
        assert initial["containment"] == "windows_kill_on_close_job"
        assert initial["command_pid"] == family[0].pid

        # Kill the supervisor itself, since the virtualenv Python launcher can have a separate PID.
        psutil.Process(initial["supervisor_pid"]).kill()
        finish(process)
        _, alive = psutil.wait_procs(family, timeout=5)
        assert not alive, f"Owned family remains alive: {[member.pid for member in alive]}"
        assert not (output / "result.json").exists()
    finally:
        if process.poll() is None:
            finish(process)
        for member in family:
            try:
                member.kill()
            except psutil.NoSuchProcess:
                pass
