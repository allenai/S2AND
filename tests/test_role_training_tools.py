from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

# These publish datasets, which needs the release email key.
pytestmark = pytest.mark.tooling


def test_linker_task_tables_run_as_a_script_outside_the_checkout(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/linker/build_linker_task_tables.py"
    # Bypass the editable install's .pth so the script must add the checkout.
    command = [sys.executable, "-S", str(script), "--help"]
    env = os.environ | {"PYTHONPATH": sysconfig.get_path("purelib")}
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "--block-inputs" in result.stdout
