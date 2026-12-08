from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from s2and.arrow_inputs import ArrowDataset
from scripts.intake.assign_block_roles import BlockSpec, assign_block_roles
from tests.test_build_linker_task_tables import _ORCIDS, _OUTSIDE_HOME, _block_inputs

# These publish datasets, which needs the release email key.
pytestmark = pytest.mark.tooling


def test_role_reference_masks_orcids_outside_the_home_role(tmp_path: Path) -> None:
    from scripts.common.block_roles import load_block_roles
    from scripts.eps import orcid_b3

    block = "a ross"
    spec = _block_inputs(tmp_path / "block", block, _ORCIDS[0])
    roles_path = tmp_path / "roles.json"
    result = assign_block_roles(
        [
            BlockSpec(block, 32, frozenset({_ORCIDS[0], _OUTSIDE_HOME})),
            BlockSpec("sealed", 2, frozenset({_OUTSIDE_HOME})),
        ],
        {"eps_cal": 1, "final_test": 1},
        pinned_roles={block: "eps_cal", "sealed": "final_test"},
    )
    roles_path.write_text(json.dumps(result), encoding="utf-8")
    with ArrowDataset.open(spec["arrow_dir"]) as arrow:
        reference = orcid_b3.read_reference(
            arrow, block, block_roles=load_block_roles(roles_path), require_repeated=False
        )
    assert reference.stats["excluded_non_home_role_records"] == 2
    assert len(reference.with_singletons) == 5


def test_linker_task_tables_run_as_a_script_outside_the_checkout(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/linker/build_linker_task_tables.py"
    # Bypass the editable install's .pth so the script must add the checkout.
    command = [sys.executable, "-S", str(script), "--help"]
    env = os.environ | {"PYTHONPATH": sysconfig.get_path("purelib")}
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "--block-inputs" in result.stdout
