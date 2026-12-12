"""Exercise the stage-zero command paths on five production-shaped blocks."""

from __future__ import annotations

import json
import os
import tarfile
from datetime import datetime
from pathlib import Path
from types import ModuleType

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.arrow_tables import write_cluster_seeds_arrow, write_name_counts_index
from s2and.incremental_linking.feature_block import write_arrow_ipc_table
from s2and.production_model import load_production_model
from scripts.common.block_roles import ROLE_SHA256_FIELD, load_block_roles
from scripts.common.identity_ledger import IdentityLedger, ledger_for_roles, load_identity_evidence
from scripts.common.linker_seeds import members_by_component
from scripts.eps import apply_reviewed_eps, sweep_eps_on_linking_gold
from scripts.intake import (
    assign_block_roles,
    build_freeze_input,
    build_identity_evidence,
    requests_to_datasets,
)
from scripts.linker import build_linker_inputs, build_linker_task_tables
from scripts.linker.train_linker_and_finalize import _validate_frozen_task_bindings
from tests.helpers import request_bundle
from tests.test_giant_eps_release import _complete_model
from tests.test_identity_ledger import DEPOSITED, GOLD, HOLDOUT

# These publish datasets, which needs the release email key.
pytestmark = pytest.mark.tooling


def _run(module: ModuleType, *args: str | Path) -> None:
    assert module.main(list(map(str, args))) in (0, None)


def _build_freeze_input(evidence: Path, gold_blocks: Path, output: Path) -> None:
    origins = output.with_suffix(".origins.csv")
    origins.write_text("surname,broad\n", encoding="utf-8")
    _run(
        build_freeze_input,
        "--identity-evidence",
        evidence,
        "--gold-blocks",
        gold_blocks,
        "--surname-origin-csv",
        origins,
        "--output",
        output,
    )


def _json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _parquet(path: Path, **columns: list) -> Path:
    pq.write_table(pa.table(columns), path)
    return path


@pytest.fixture
def gate_packet_inputs(tmp_path: Path) -> tuple[str, IdentityLedger, Path]:
    block = "g schneider"
    papers = [(str(i), {25: HOLDOUT, 32: GOLD}.get(i)) for i in (11, 13, 14, 21, 22, 23, 24, 25, 31, 32)]
    bundle = request_bundle(tmp_path / "raw", block, papers)
    raw = bundle.parent / "g_schneider"
    with pa.ipc.open_file(raw / "papers.arrow") as reader:
        table = reader.read_all()
    table = table.set_column(
        table.schema.get_field_index("title"), "title", pa.array([f"Study {pid}" for pid, _ in papers])
    )
    table = table.set_column(
        table.schema.get_field_index("venue"), "venue", pa.array([f"Venue {pid}" for pid, _ in papers])
    ).append_column("year", pa.array([2000 + int(pid) for pid, _ in papers]))
    write_arrow_ipc_table(table, raw / "papers.arrow")
    with pa.ipc.open_file(raw / "paper_authors.arrow") as reader:
        authors = reader.read_all()
    authors = authors.set_column(
        authors.schema.get_field_index("author_name"),
        "author_name",
        pa.array([f"G Schneider {pid}" for pid, _ in papers]),
    )
    write_arrow_ipc_table(authors, raw / "paper_authors.arrow")
    with tarfile.open(bundle, "w:gz") as archive:
        for path in raw.glob("*.arrow"):
            archive.add(path, arcname=path.name)
    fit = "a lovelace"
    fit_bundle = request_bundle(tmp_path / "raw", fit, [("1", None), ("2", None), ("3", None)])
    index, _ = write_name_counts_index(tmp_path, ({}, {}, {}, {}))
    snapshot = tmp_path / "snapshot"
    allowed = _json(tmp_path / "allowed.json", [paper for paper, _ in papers] + ["1", "2", "3"])
    _run(
        requests_to_datasets,
        bundle,
        fit_bundle,
        "--output-root",
        snapshot,
        "--name-counts-index",
        Path(index),
        "--allowed-papers",
        allowed,
        "--abstract-allowed-papers",
        allowed,
    )
    gold = _parquet(
        tmp_path / "gold.parquet",
        cluster_block_key=[block] * 4 + [fit] * 3,
        corpus_paper_id=[11, 13, 14, 31, 1, 2, 3],
        position=[0] * 7,
        orcid=[HOLDOUT, GOLD, HOLDOUT, HOLDOUT, "0000-0001-5000-0007", DEPOSITED, "0000-0001-5000-0007"],
        split=["development"] * 7,
        scored=[True] * 7,
    )
    evidence = tmp_path / "evidence" / "manifest.json"
    _run(build_identity_evidence, "--snapshot", snapshot, "--gold-parquet", gold, "--output-dir", evidence.parent)
    gold_blocks = _parquet(tmp_path / "gold-blocks.parquet", cluster_block_key=[block, fit], split=["development"] * 2)
    blocks = tmp_path / "blocks.parquet"
    _build_freeze_input(evidence, gold_blocks, blocks)
    freeze = tmp_path / "freeze"
    _run(
        assign_block_roles,
        "--identity-evidence",
        evidence,
        "--blocks",
        blocks,
        "--output-dir",
        freeze,
        "--targets-json",
        _json(tmp_path / "targets.json", {"gate_thresh": 1, "fit_pool": 1}),
        "--extra-pins-json",
        _json(tmp_path / "pins.json", {block: "gate_thresh", fit: "fit_pool"}),
    )
    roles = load_block_roles(freeze / "assignments.json")
    ledger = ledger_for_roles(evidence, roles)
    assert ledger is not None
    seeds = _parquet(
        tmp_path / "seeds.parquet",
        signature_id=["21-0", "22-0", "23-0", "24-0", "25-0", "11-0", "31-0", "32-0"],
        component_key=["other"] * 6 + ["mixed"] * 2,
    )
    arrow_dir = snapshot / "datasets" / "g_schneider"
    with ArrowDataset.open(arrow_dir) as arrow:
        spec = {
            "arrow_dir": str(arrow_dir),
            "arrow_generation_id": arrow.generation_id,
            "seeds": str(seeds),
            "seeds_sha256": sha256_file(seeds),
        }
    task = _json(
        tmp_path / "tasks.json",
        {
            "tables": {"gate_thresh": {"blocks": {block: spec}}},
            ROLE_SHA256_FIELD: roles.sha256,
        },
    )
    return block, ledger, task


def test_stage_zero_commands_use_one_ledger_and_production_requests(
    tmp_path: Path,
) -> None:
    eps_orcid = "0000-0001-5000-0007"
    other_orcid = "0000-0002-9079-593X"
    gate_a = "0000-0002-1825-0855"
    gate_b = "0000-0003-0011-7637"
    unscored = "0000-0002-5719-1149"
    excluded = "0000-0002-1825-0097"
    paper_ids = {
        "a lovelace": [(str(i), {101: DEPOSITED, 102: DEPOSITED, 108: excluded}.get(i)) for i in range(101, 109)],
        "b ross": [(str(i), None) for i in range(201, 206)],
        "d hopper": [("301", None)],
        "e turing": [("401", None)],
        "g schneider": [(str(i), {501: gate_a, 502: GOLD, 503: excluded}.get(i)) for i in range(500, 533)],
    }
    gold_rows = [
        ("a lovelace", 101, GOLD, "development", True),
        ("a lovelace", 103, GOLD, "development", True),
        ("a lovelace", 104, unscored, "development", False),
        ("a lovelace", 106, unscored, "development", True),
        ("a lovelace", 107, unscored, "development", True),
        ("b ross", 201, eps_orcid, "development", True),
        ("b ross", 202, eps_orcid, "development", True),
        ("b ross", 203, eps_orcid, "development", False),
        ("d hopper", 301, GOLD, "holdout", True),
        ("e turing", 401, other_orcid, "holdout", True),
        ("g schneider", 500, gate_a, "development", True),
        ("g schneider", 501, gate_b, "development", True),
        ("g schneider", 532, gate_a, "development", True),
        ("f aba", 601, "0000-0002-7589-9587", "development", False),
        ("z last", 701, other_orcid, "holdout", False),
    ]
    labels = _parquet(
        tmp_path / "gold.parquet",
        cluster_block_key=[row[0] for row in gold_rows],
        corpus_paper_id=[row[1] for row in gold_rows],
        orcid=[row[2] for row in gold_rows],
        split=[row[3] for row in gold_rows],
        scored=[row[4] for row in gold_rows],
        position=[0] * len(gold_rows),
    )
    source_blocks = _parquet(
        tmp_path / "gold-blocks.parquet",
        cluster_block_key=[*paper_ids, "f aba", "z last"],
        split=["development", "development", "holdout", "holdout", "development", "development", "holdout"],
    )
    exports = {
        block: request_bundle(
            tmp_path / "full",
            block,
            ids,
            first_names={"102": "Ada", "104": "Abigail"} if block == "a lovelace" else None,
        )
        for block, ids in paper_ids.items()
    }
    index_text, _ = write_name_counts_index(tmp_path, ({}, {}, {}, {}))
    index = Path(index_text)
    model = _complete_model(tmp_path, name_counts_index_root=index)
    permissions = _json(tmp_path / "allowed.json", [paper for ids in paper_ids.values() for paper, _ in ids])
    abstract_permissions = _json(tmp_path / "abstracts.json", [])
    reviewed = _json(tmp_path / "errors.json", {"a lovelace": ["105-0"]})
    snapshot = tmp_path / "snapshot"
    targets = _json(tmp_path / "targets.json", {"fit_pool": 1, "eps_cal": 1, "final_test": 2})
    pins = _json(
        tmp_path / "pins.json",
        {"a lovelace": "fit_pool", "b ross": "eps_cal", "d hopper": "final_test", "e turing": "final_test"},
    )
    gate = "g schneider"
    raw_gate = exports[gate].parent / "g_schneider"
    inc = tmp_path / "incremental"
    inc.mkdir()
    inc_export = inc / exports[gate].name
    seed_path = inc / "cluster_seeds.arrow"
    write_cluster_seeds_arrow(
        seed_path, {f"{i}-0": "mixed" if i < 502 else f"seed-{i}" for i in (501, 500, *range(502, 533))}
    )
    with tarfile.open(inc_export, "w:gz") as archive:
        archive.add(raw_gate / "signatures.arrow", arcname="signatures.arrow")
        archive.add(seed_path, arcname=seed_path.name)
    arrivals = _parquet(
        tmp_path / "arrivals.parquet",
        cluster_block_key=[gate] * 4,
        corpus_paper_id=[529, 530, 531, 532],
        position=[0] * 4,
        inserted=[datetime(2026, 10, 19), None, datetime(2026, 11, 20), datetime(2026, 11, 22)],
        updated=[datetime(2026, 11, 23)] * 4,
        clusterer=["AltAdIncremental"] * 3 + ["AltAdFullBlock"],
    )

    def intake_and_freeze(
        name: str, selected: list[Path], role_pins: Path, prior: Path | None = None
    ) -> tuple[Path, Path]:
        _run(
            requests_to_datasets,
            *selected,
            "--output-root",
            snapshot,
            "--name-counts-index",
            index,
            "--allowed-papers",
            permissions,
            "--abstract-allowed-papers",
            abstract_permissions,
        )
        evidence_dir = tmp_path / "evidence"
        _run(
            build_identity_evidence,
            "--snapshot",
            snapshot,
            "--gold-parquet",
            labels,
            "--output-dir",
            evidence_dir,
            "--reviewed-errors-json",
            reviewed,
            *(["--append"] if prior else []),
        )
        evidence = evidence_dir / "manifest.json"
        blocks = tmp_path / f"{name}-blocks.parquet"
        _build_freeze_input(evidence, source_blocks, blocks)
        output = tmp_path / name
        prior_args = ["--pinned-roles-json", prior] if prior else []
        _run(
            assign_block_roles,
            "--blocks",
            blocks,
            "--identity-evidence",
            evidence,
            "--targets-json",
            targets,
            "--output-dir",
            output,
            "--extra-pins-json",
            role_pins,
            *prior_args,
        )
        return evidence, output / "assignments.json"

    _, prior = intake_and_freeze("first", [exports[block] for block in exports if block != gate], pins)
    gate_pin = _json(tmp_path / "gate-pin.json", {gate: "gate_thresh"})
    evidence, role_path = intake_and_freeze(
        "next", [inc_export.parent.parent / "full" / inc_export.name], gate_pin, prior
    )
    old_roles, roles = load_block_roles(prior), load_block_roles(role_path)
    assert roles.block_to_role == {**old_roles.block_to_role, gate: "gate_thresh"}
    fresh_dir = tmp_path / "fresh"
    with pytest.raises(ValueError, match="requires the master assignment"):
        _run(
            assign_block_roles,
            "--fresh",
            "--blocks",
            tmp_path / "next-blocks.parquet",
            "--identity-evidence",
            evidence,
            "--output-dir",
            fresh_dir,
        )
    _run(
        assign_block_roles,
        "--fresh",
        "--blocks",
        tmp_path / "next-blocks.parquet",
        "--identity-evidence",
        evidence,
        "--output-dir",
        fresh_dir,
        "--pinned-roles-json",
        role_path,
    )
    assert (fresh_dir / "assignments.json").read_bytes() == role_path.read_bytes()
    # Owner decision 2026-11-25: a formatting-only rewrite keeps the assignment's identity.
    reformatted = tmp_path / "reformatted.json"
    reformatted.write_text(json.dumps(json.loads(role_path.read_text("utf-8")), indent=4) + "\n\n", encoding="utf-8")
    assert ledger_for_roles(evidence, load_block_roles(reformatted)) is not None
    altered = tmp_path / "altered.json"
    payload = json.loads(role_path.read_text("utf-8"))
    payload["seed"] = payload.get("seed", 0) + 1
    altered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="recorded master block role assignment"):
        ledger_for_roles(evidence, load_block_roles(altered))
    binding = ["--identity-evidence", evidence, "--block-role-assignments", role_path]
    ledger = ledger_for_roles(evidence, roles)
    assert ledger is not None
    assert ledger.for_block(gate).component_label(["500-0", "501-0"]) is None
    assert not ledger.for_block("d hopper").scored()

    inputs = tmp_path / "linker-inputs"
    _run(
        build_linker_inputs,
        *binding,
        "--incremental-requests",
        inc_export,
        "--output-dir",
        inputs,
        "--model-path",
        model.parent / "pairwise",
        "--batching-threshold",
        "2",
        "--arrivals",
        arrivals,
        "--since",
        "2026-10-20",
        "--requests-per-block",
        "2",
        "--queries-per-block",
        "300",
    )
    built = json.loads((inputs / "inputs.json").read_text())
    fit_inputs = built["a lovelace"]
    fit_assignments = {
        row["signature_id"]: row["component_key"] for row in pq.read_table(inputs / fit_inputs["seeds"]).to_pylist()
    }
    fit_queries = set(json.loads((inputs / fit_inputs["queries"]).read_text(encoding="utf-8")))
    assert fit_queries == {"106-0"}
    assert fit_assignments.keys() == {"102-0", "104-0", "107-0"}
    assert json.loads((inputs / built[gate]["queries"]).read_text()) == ["532-0", "531-0"]
    seed_map = build_linker_task_tables.read_seed_components(inputs / built[gate]["seeds"])
    assert members_by_component(seed_map)["mixed"] == ("501-0", "500-0")
    assert seed_map.keys().isdisjoint({"531-0", "532-0"})
    tasks = tmp_path / "tasks"
    _run(
        build_linker_task_tables,
        *binding,
        "--block-inputs",
        inputs / "inputs.json",
        "--output-dir",
        tasks,
    )
    rows = pq.read_table(tasks / "gate_thresh.parquet").to_pylist()
    assert len(rows) == 50
    assert {row["query_signature_id"] for row in rows} == {"531-0", "532-0"}
    assert all(
        row["label"] is None and not row["candidate_gold_scored"] and not row["query_gold_scored"] for row in rows
    )
    assert any(row["candidate_component_key"] == "mixed" for row in rows)
    assert not ledger.for_block(gate).eligibility("501-0").fit_ok
    vetoed_components = {"seed-502", "seed-503"}
    gate_table = pq.read_table(tasks / "gate_thresh.parquet").to_pandas()
    task_manifest = json.loads((tasks / build_linker_task_tables.TASK_MANIFEST).read_text())
    assert set(task_manifest["tables"]) == {"fit_pool", "gate_thresh"}
    _validate_frozen_task_bindings(task_manifest, roles)
    vetoed = gate_table.loc[gate_table["candidate_component_key"].isin(vetoed_components)]
    assert set(vetoed["candidate_component_key"]) == vetoed_components
    assert gate_table["candidate_has_vetoed_identity"].equals(
        gate_table["candidate_component_key"].isin(vetoed_components)
    )
    # Both requested queries reach the frozen table, and both candidates that mix gold identities stay marked.
    gate_counts = task_manifest["tables"]["gate_thresh"]["blocks"][gate]["counts"]
    assert gate_counts["requested_queries"] == 2
    assert int(gate_table["candidate_gold_mixed"].sum()) == gate_counts["mixed_candidate_rows"] == 2

    eps_root = tmp_path / "eps"
    eps_output = eps_root / "b_ross"
    _run(
        sweep_eps_on_linking_gold,
        *binding,
        "--dataset",
        "b_ross",
        "--arrow-root",
        snapshot,
        "--model-path",
        model,
        "--output-dir",
        eps_output,
        "--batching-threshold",
        "3",
        "--n-jobs",
        "1",
        "--route",
        "production",
        "--compute-missing-dists",
        "--allow-full-run",
        "--eps-values",
        "0.38",
    )
    assert set(pq.read_table(eps_output / "orcid_reference.parquet")["signature_id"].to_pylist()) == {"201-0", "202-0"}
    reviewed_model = tmp_path / "reviewed-model"
    _run(apply_reviewed_eps, "--source-model", model, "--output-model", reviewed_model, "--eps", "0.38")
    assert load_production_model(reviewed_model).cluster_model.eps == 0.38

    old_evidence = load_identity_evidence(evidence)
    filenames = [
        *(evidence.parent / entry["path"] for entry in old_evidence.blocks.values()),
        tasks / "gate_thresh.parquet",
    ]
    old_files = {path: sha256_file(path) for path in filenames}
    added = [
        request_bundle(tmp_path / "full", "f aba", [("601", None)]),
        request_bundle(tmp_path / "full", "z last", [("701", None)]),
    ]
    extended = _json(tmp_path / "extended.json", [*json.loads(permissions.read_text()), "601", "701"])
    _run(
        requests_to_datasets,
        *added,
        "--output-root",
        snapshot,
        "--name-counts-index",
        index,
        "--allowed-papers",
        extended,
        "--abstract-allowed-papers",
        abstract_permissions,
    )
    _run(
        build_identity_evidence,
        "--snapshot",
        snapshot,
        "--gold-parquet",
        labels,
        "--output-dir",
        evidence.parent,
        "--append",
    )
    appended = load_identity_evidence(evidence)
    assert set(appended.blocks) - old_evidence.blocks.keys() == {"f aba", "z last"}
    assert all(appended.blocks[block] == entry for block, entry in old_evidence.blocks.items())
    readded_blocks = tmp_path / "appended-blocks.parquet"
    _build_freeze_input(evidence, source_blocks, readded_blocks)
    common = ["--blocks", readded_blocks, "--identity-evidence", evidence, "--targets-json", targets]
    with pytest.raises(ValueError, match="prior.*--fresh"):
        _run(assign_block_roles, *common, "--output-dir", tmp_path / "unbound-freeze")
    _run(assign_block_roles, *common, "--pinned-roles-json", role_path, "--output-dir", tmp_path / "appended-freeze")
    appended_path = tmp_path / "appended-freeze" / "assignments.json"
    newer_roles = load_block_roles(appended_path)
    assert newer_roles.block_to_role == roles.block_to_role
    assert {path: sha256_file(path) for path in filenames} == old_files
    with pytest.raises(ValueError, match="master block role assignment"):
        _validate_frozen_task_bindings(task_manifest, newer_roles)
    raised_targets = _json(
        tmp_path / "raised-targets.json",
        {"fit_pool": 2, "eps_cal": 1, "final_test": 3},
    )
    new_pins = _json(tmp_path / "new-pins.json", {"z last": "final_test"})
    raised = appended_path.parent
    released_csv = tmp_path / "released-assignments.csv"
    os.link(raised / "assignments.csv", released_csv)
    released_digest = sha256_file(released_csv)
    _run(
        assign_block_roles,
        "--blocks",
        readded_blocks,
        "--identity-evidence",
        evidence,
        "--targets-json",
        raised_targets,
        "--pinned-roles-json",
        appended_path,
        "--extra-pins-json",
        new_pins,
        "--overwrite",
        "--output-dir",
        raised,
    )
    assert sha256_file(released_csv) == released_digest
    assert load_block_roles(raised / "assignments.json").block_to_role == {
        **roles.block_to_role,
        "f aba": "fit_pool",
        "z last": "final_test",
    }
    assert load_block_roles(raised / "assignments.json").pairwise_validation_blocks == {"f aba"}
    with pytest.raises(ValueError, match="prior.*--fresh"):
        _run(assign_block_roles, *common, "--output-dir", tmp_path / "missing-prior-freeze")
