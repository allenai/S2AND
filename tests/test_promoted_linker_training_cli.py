"""Exercise the frozen linker training command against published Minimal tasks."""

from __future__ import annotations

import json
import shutil
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from s2and._sha256 import sha256_file
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.incremental_linking.features import promoted_linker_feature_columns
from s2and.incremental_linking_training.ranker import canonical_linker_params_digest
from s2and.production_bundle import finalize_production_bundle
from s2and.production_bundle_contract import COMPLETE_MANIFEST_FILES
from s2and.production_model import load_production_model, pairwise_bundle_binding
from s2and.production_training_contract import load_packaged_artifact_authority
from scripts.common.arrow_roots import relative_artifact_path
from scripts.common.stage0_invariants import fit_pool_task_content_digest
from scripts.eps.apply_reviewed_eps import apply_reviewed_eps
from scripts.linker import build_linker_inputs, train_linker_and_finalize
from scripts.linker.build_linker_task_tables import build_linker_task_tables
from tests.promoted_linking_helpers import write_synthetic_pairwise_bundle
from tests.stage0_world import build_stage0_world
from tests.test_production_model import _write_synthetic_linker

pytestmark = pytest.mark.tooling


def test_complete_bundle_refit_binds_minimal_tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = build_stage0_world(tmp_path)
    authority = load_packaged_artifact_authority(name_counts_index_root=world.name_counts)
    pairwise = tmp_path / "pairwise"
    write_synthetic_pairwise_bundle(pairwise, artifact_hashes=authority.hashes, release_version="9.9")
    source = tmp_path / "production_model_v9.9"
    incumbent = tmp_path / "incumbent"
    incumbent_target = _write_synthetic_linker(pairwise, incumbent)
    finalize_production_bundle(
        pairwise_bundle_dir=pairwise,
        output_bundle_dir=source,
        incremental_linker_artifact_dir=incumbent,
        target_json=incumbent_target,
        expected_artifact_hashes=authority.hashes,
    )

    def singleton_seeds(blocks, *_args, **_kwargs):
        return {sid: [sid] for signatures in blocks.values() for sid in signatures}, None

    monkeypatch.setattr(
        build_linker_inputs, "load_clusterer", lambda *_a, **_kw: SimpleNamespace(predict_from_arrow=singleton_seeds)
    )
    inputs = tmp_path / "inputs"
    private = tmp_path / "private-tasks"
    build_linker_inputs.build_linker_inputs(world.ledger, world.inputs.keys(), inputs, pairwise, queries_per_block=1)
    tasks = build_linker_task_tables(
        world.roles_path,
        inputs / "inputs.json",
        private,
        blocks=list(world.inputs),
        holdout_fraction=1,
        identity_evidence=world.evidence_path,
    )
    content_digest = fit_pool_task_content_digest(tasks, manifest_dir=private)
    public = tmp_path / "minimal" / "tasks"
    seeds_dir = public / "seeds"
    seeds_dir.mkdir(parents=True)
    fit_pool = tasks["tables"]["fit_pool"]
    shutil.copyfile(private / fit_pool["path"], public / fit_pool["path"])
    for block, spec in fit_pool["blocks"].items():
        seed_path = seeds_dir / f"{block.replace(' ', '_')}.parquet"
        shutil.copyfile(private / spec["seeds"], seed_path)
        spec["seeds"] = seed_path.relative_to(public).as_posix()
        spec["arrow_dir"] = relative_artifact_path(private / spec["arrow_dir"], public)
    del tasks["block_role_assignments_sha256"]
    manifest_path = public / "manifest.json"
    manifest_path.write_text(json.dumps(tasks), encoding="utf-8")
    roles_path = public / "assignments.json"
    roles_path.write_text(
        json.dumps(
            {
                "format_version": 3,
                "roles": {"fit_pool": sorted(world.inputs)},
                "block_to_role": dict.fromkeys(world.inputs, "fit_pool"),
                "pairwise_validation_blocks": sorted(world.roles.pairwise_validation_blocks),
                "verification": {"cross_role_orcid_overlap": 0},
            }
        ),
        encoding="utf-8",
    )

    features = promoted_linker_feature_columns()
    target = {"feature_count": len(features), "features": features, "params": {"n_estimators": 2}, "metrics": {}}
    target_path = tmp_path / "target.json"
    target_path.write_text(json.dumps(target), encoding="utf-8")
    output = tmp_path / "refit"
    args = train_linker_and_finalize.build_parser().parse_args(
        [
            f"--linker-task-manifest={manifest_path}",
            f"--block-role-assignments={roles_path}",
            f"--target-json={target_path}",
            f"--pairwise-model-path={source}",
            f"--name-counts-index-root={world.name_counts}",
            f"--output-dir={output}",
            "--gate-cutoffs",
            "0.63",
            "0.81",
            "--n-jobs=1",
        ]
    )
    with pytest.raises(SystemExit, match="outside --pairwise-model-path"):
        train_linker_and_finalize.run(Namespace(**(vars(args) | {"output_dir": source / "refit"})))

    for field, invalid, message in (
        ("pairwise_bundle_binding_digest", "0" * 64, "matching pairwise_bundle_binding_digest"),
        ("name_counts_index_sha256", "0" * 64, "name-counts index does not match"),
        ("feature_contract_version", 0, "require feature_contract_version"),
        (
            "use_default_constraints_as_supervision",
            not tasks["use_default_constraints_as_supervision"],
            "different use_default_constraints_as_supervision",
        ),
    ):
        manifest_path.write_text(json.dumps(tasks | {field: invalid}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            train_linker_and_finalize.run(args)
        assert not output.exists()

    removed = fit_pool["blocks"].pop("b crane")
    manifest_path.write_text(json.dumps(tasks), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected all fit_pool blocks"):
        train_linker_and_finalize.run(args)
    assert not output.exists()
    fit_pool["blocks"]["b crane"] = removed
    manifest_path.write_text(json.dumps(tasks), encoding="utf-8")
    seed_path = next(seeds_dir.iterdir())
    seed_bytes = seed_path.read_bytes()
    seed_path.write_bytes(b"Changed")
    with pytest.raises(ValueError, match="Frozen linker seed assignments changed"):
        train_linker_and_finalize.run(args)
    assert not output.exists()
    seed_path.write_bytes(seed_bytes)

    report = train_linker_and_finalize.run(args)
    assert json.loads((output / "linker_training_report.json").read_bytes()) == report
    model = Path(report["complete_model_path"])
    assert model == output / source.name
    source_binding = pairwise_bundle_binding(source)
    booster = COMPLETE_MANIFEST_FILES["incremental_linker_booster"]
    metadata = json.loads((model / COMPLETE_MANIFEST_FILES["incremental_linker_metadata"]).read_bytes())
    assert report["training_summary"]["ranker_refit"]
    assert metadata["fit_pool_task_content_sha256"] == content_digest
    assert metadata["target_spec_digest"] == canonical_json_digest(target)
    assert sha256_file(model / booster) != sha256_file(source / booster)
    assert report["use_default_constraints_as_supervision"] is tasks["use_default_constraints_as_supervision"]
    assert pairwise_bundle_binding(model) == source_binding
    reloaded = load_production_model(model, expected_artifact_hashes=authority.hashes)
    assert reloaded.incremental_linker_artifact is not None
    gate = reloaded.incremental_linker_artifact.gate_model
    np.testing.assert_array_equal(gate.predict_link(np.array([[0.7, 0], [0.7, 1]])), [True, False])

    # The source has another target and gate, so these cutoffs stay provisional until reviewed.
    marker = train_linker_and_finalize.PROVISIONAL_CUTOFFS_MARKER
    assert json.loads((model / marker).read_bytes()) == {"provisional_cutoffs": True}
    stamped = tmp_path / "stamped" / source.name
    eps = json.loads((model / "clusterer.json").read_bytes())["cluster_model"]["eps"]
    apply_reviewed_eps(model, stamped, eps, gate_cutoffs=(0.63, 0.81))
    assert not (stamped / marker).exists()
    # A public refit of the reviewed bundle with its own target and cutoffs needs no new review.
    public_args = Namespace(**(vars(args) | {"pairwise_model_path": stamped, "output_dir": tmp_path / "public"}))
    public_refit = train_linker_and_finalize.run(public_args)
    assert not (Path(public_refit["complete_model_path"]) / marker).exists()
    other_cutoffs = Namespace(**(vars(public_args) | {"gate_cutoffs": [0.64, 0.81], "output_dir": tmp_path / "other"}))
    assert (Path(train_linker_and_finalize.run(other_cutoffs)["complete_model_path"]) / marker).exists()

    # A tuned target binds its recipe to fit-pool content, so a byte-level manifest rewrite still matches.
    params_digest = canonical_linker_params_digest(
        target["params"],
        features=features,
        pairwise_bundle_binding_digest=canonical_json_digest(source_binding),
        fit_pool_task_content_sha256=content_digest,
    )
    candidate = target | {
        "status": "candidate",
        "variant": "tuned_linker_search_1",
        "tuning_metadata": {"params_digest": params_digest, "primary_seed": 13},
    }
    manifest_path.write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    candidate_path = tmp_path / "candidate_target.json"
    candidate_args = Namespace(**(vars(args) | {"target_json": candidate_path, "output_dir": tmp_path / "tuned"}))
    stale = candidate | {"tuning_metadata": {"params_digest": "0" * 64, "primary_seed": 13}}
    candidate_path.write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(ValueError, match=r"tuning_metadata\.params_digest"):
        train_linker_and_finalize.run(candidate_args)
    assert not (tmp_path / "tuned").exists()
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    tuned = train_linker_and_finalize.run(candidate_args)
    assert (Path(tuned["complete_model_path"]) / marker).exists()
