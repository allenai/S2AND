"""Exercise the 1.5 release from private inputs through a relocated public refit."""

from __future__ import annotations

import csv
import json
import pickle
import shutil
import tarfile
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from threadpoolctl import threadpool_limits

from s2and.arrow_tables import write_cluster_seeds_arrow, write_name_counts_index
from s2and.incremental_linking.features import promoted_linker_feature_columns
from s2and.production_model import load_production_model
from s2and.production_training_contract import load_model_plan
from scripts.common.plan_datasets import development_split_members, load_development_dataset, open_plan_arrow
from scripts.common.release_root_checks import validate_release_root
from scripts.eps import apply_reviewed_eps
from scripts.intake import assign_block_roles, build_freeze_input, build_identity_evidence, requests_to_datasets
from scripts.intake import gate_prepared_benchmarks as benchmark_gate
from scripts.linker import build_linker_inputs, build_linker_task_tables, train_linker_and_finalize
from scripts.pairwise import prepare_pairwise_inputs, release_pairwise, train_pairwise
from scripts.release import write_release_bundles
from tests.helpers import request_bundle, tiny_name_counts_tuple
from tests.pairwise_release_helpers import convert_release_arrow, write_pairwise_dataset

PROVISIONAL_MARKER = "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json"
pytestmark = pytest.mark.tooling

FIT_BLOCKS = {"a ross", "b crane"}
GATE_BLOCK = "c lane"
GATE_DATASET = "c_lane"
MODEL_NAME = "production_model_v1.5"
FOLD_ROLES = ("train", "validation", "unused_internal_test")
PAIR_FIELDS = ("signature_id_1", "signature_id_2", "label")


def _run(module: ModuleType, *args: str | Path) -> None:
    assert module.main(list(map(str, args))) in (0, None)


def _write(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _augmentation(prepared: Path, populations: dict, source: dict[str, Path]) -> None:
    """Stage fixed pairs with one first-name omission and unchanged paper vectors."""
    signatures, papers = _read(source["signatures"]), _read(source["papers"])
    with source["specter_embeddings"].open("rb") as stream:
        vectors = pickle.load(stream)
    augmented = prepared / "augmented"
    augmented.mkdir()
    derived_signatures, derived_papers, derived_vectors = {}, {}, {}
    for split, role in (("train", "train"), ("val", "validation"), ("test", "external_test")):
        ids = next(ids for ids in populations[role].values() if len(ids) == 4)
        derived_ids = []
        for sid in ids:
            signature = signatures[sid]
            paper_id = signature["paper_id"]
            derived_id = f"qian___{sid}"
            derived_paper = f"{derived_id}___{paper_id}"
            derived_ids.append(derived_id)
            author = dict(signature["author_info"])
            if split == "train" and sid == ids[0]:
                author["first"] = author["first"][0]
            derived_signatures[derived_id] = {
                **signature,
                "signature_id": derived_id,
                "paper_id": derived_paper,
                "author_info": author,
            }
            derived_papers[derived_paper] = {**papers[paper_id], "paper_id": derived_paper}
            derived_vectors[derived_paper] = vectors[paper_id]
        left, same, different, _ = derived_ids
        pairs = [(left, same, 1), (left, different, 0)]
        with (augmented / f"{split}_pairs.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(PAIR_FIELDS)
            writer.writerows(pairs)
        if split == "test":
            _write(augmented / "test_pairs.json", [dict(zip(PAIR_FIELDS, pair, strict=True)) for pair in pairs])
    _write(augmented / "augmented_signatures.json", derived_signatures)
    _write(augmented / "augmented_papers.json", derived_papers)
    with (augmented / "augmented_specter2.pkl").open("wb") as stream:
        pickle.dump(derived_vectors, stream, protocol=4)


def _prepare_benchmarks(work: Path, inputs: Path, request_papers: list[str]) -> tuple[tuple[dict, ...], str]:
    source = write_pairwise_dataset(inputs / "source")
    signatures, clusters = _read(source["signatures"]), _read(source["clusters"])
    _write(source["clusters"].with_name("restored_unknown_signature_ids_20261009.json"), [])
    train, _, _ = prepare_pairwise_inputs.dataset_for_split(
        "qian", signatures, clusters, seed=1111, n_jobs=1
    ).split_cluster_signatures()
    reserved = next(iter(train.values()))[-1]
    exclusions = _write(
        inputs / "exclusions.json", {"qian": {"reserved_query_paper_ids": [signatures[reserved]["paper_id"]]}}
    )
    prepared = inputs / "prepared"
    _run(
        prepare_pairwise_inputs,
        "benchmarks",
        "--source-root",
        inputs / "source",
        "--fixed-pair-root",
        inputs / "source",
        "--output",
        prepared,
        "--datasets",
        "qian",
        "--model-exclusions",
        exclusions,
        "--evaluation-pairs",
        "6",
    )
    populations = _read(prepared / "populations/identities/qian.json")
    assert _read(prepared / "excluded/qian.json") == [reserved]
    dropped = next(block for block, ids in populations["train"].items() if len(ids) == 4)
    remaining = set(_read(source["papers"])) - {signatures[sid]["paper_id"] for sid in populations["train"][dropped]}
    # Use another training block for the augmented pairs so the gate retains them.
    expected = tuple(
        {block: ids for block, ids in populations[role].items() if block != dropped} for role in FOLD_ROLES
    )
    _augmentation(prepared, {**populations, "train": expected[0]}, source)
    allowed = _write(inputs / "allowed.json", sorted(remaining | set(request_papers)))
    abstracts = _write(inputs / "abstracts.json", [])
    _run(
        benchmark_gate,
        "--prepared-root",
        prepared,
        "--output-root",
        work,
        "--allowed-papers",
        allowed,
        "--abstract-allowed-papers",
        abstracts,
    )
    assert tuple(_read(work / "populations/identities/qian.json")[role] for role in FOLD_ROLES) == expected
    index, _ = write_name_counts_index(work, tiny_name_counts_tuple())
    convert_release_arrow(work / "benchmark_source", "qian", work / "benchmarks", Path(index), redact_emails=True)
    convert_release_arrow(work, "augmented", work / "pairwise", Path(index), redact_emails=True)
    _run(prepare_pairwise_inputs, "plan", "--work-root", work, "--release-version", "1.5", "--eps-grid", "0.2", "0.4")
    return expected, reserved


def _prepare_requests(work: Path, source: Path, papers: dict[str, list[int]]) -> tuple[Path, Path]:
    linker = work / "linker"
    archives = []
    labels = []
    for block, ids in papers.items():
        first_names = {str(paper): ("Alex" if offset < 4 else "Avery") for offset, paper in enumerate(ids)}
        archives.append(
            request_bundle(source / "full", block, [(str(paper), None) for paper in ids], first_names=first_names)
        )
        for offset, paper in enumerate(ids):
            # Keep the gate identities disjoint from the two fitting blocks.
            orcids = (
                ("0000-0002-9079-593X", "0000-0001-5000-0007")
                if block == GATE_BLOCK
                else ("0000-0002-1694-233X", "0000-0001-5109-3700")
            )
            labels.append(
                {
                    "cluster_block_key": block,
                    "corpus_paper_id": paper,
                    "position": 0,
                    "orcid": orcids[offset // 4],
                    "split": "development",
                    "scored": True,
                }
            )
    gold = source / "gold.parquet"
    pq.write_table(pa.Table.from_pylist(labels), gold)
    gold_blocks = source / "gold-blocks.parquet"
    pq.write_table(pa.table({"cluster_block_key": list(papers), "split": ["development"] * len(papers)}), gold_blocks)
    origins = source / "origins.csv"
    origins.write_text("surname,broad\n", encoding="utf-8")
    snapshot, evidence, freeze = linker / "requests", linker / "evidence", linker / "freeze"
    _run(
        requests_to_datasets,
        *archives,
        "--output-root",
        snapshot,
        "--name-counts-index",
        work / "name_counts_index",
        "--allowed-papers",
        source / "allowed.json",
        "--abstract-allowed-papers",
        source / "abstracts.json",
    )
    _run(build_identity_evidence, "--snapshot", snapshot, "--gold-parquet", gold, "--output-dir", evidence)
    blocks = source / "blocks.parquet"
    _run(
        build_freeze_input,
        "--identity-evidence",
        evidence / "manifest.json",
        "--gold-blocks",
        gold_blocks,
        "--surname-origin-csv",
        origins,
        "--output",
        blocks,
    )
    pins = {**dict.fromkeys(FIT_BLOCKS, "fit_pool"), GATE_BLOCK: "gate_thresh"}
    _run(
        assign_block_roles,
        "--identity-evidence",
        evidence / "manifest.json",
        "--blocks",
        blocks,
        "--targets-json",
        _write(source / "targets.json", {"fit_pool": 2, "gate_thresh": 1}),
        "--extra-pins-json",
        _write(source / "pins.json", pins),
        "--output-dir",
        freeze,
    )
    roles = _read(freeze / "assignments.json")
    assert roles["block_to_role"] == pins
    assert roles["block_orcids"] and roles["gate_block_orcids"]

    seed_path = source / "cluster_seeds.arrow"
    seed_papers = papers[GATE_BLOCK][:-1]
    write_cluster_seeds_arrow(
        seed_path, {f"{paper}-0": f"seed-{offset // 4}" for offset, paper in enumerate(seed_papers)}
    )
    incremental = source / "incremental" / f"{GATE_DATASET}.arrow.tar.gz"
    incremental.parent.mkdir()
    with tarfile.open(incremental, "w:gz") as archive:
        archive.add(source / "full" / GATE_DATASET / "signatures.arrow", arcname="signatures.arrow")
        archive.add(seed_path, arcname=seed_path.name)
    arrivals = source / "arrivals.parquet"
    pq.write_table(
        pa.table(
            {
                "cluster_block_key": [GATE_BLOCK],
                "corpus_paper_id": [papers[GATE_BLOCK][-1]],
                "position": [0],
                "inserted": [datetime(2026, 11, 20)],
                "updated": [datetime(2026, 11, 20)],
                "clusterer": ["AltAdIncremental"],
            }
        ),
        arrivals,
    )
    return incremental, arrivals


def _fit_linker(
    root: Path, manifest: Path, roles: Path, target: Path, model: Path, output: Path, cutoffs: tuple[str, str]
) -> dict:
    _run(
        train_linker_and_finalize,
        "--linker-task-manifest",
        manifest,
        "--block-role-assignments",
        roles,
        "--target-json",
        target,
        "--pairwise-model-path",
        model,
        "--name-counts-index-root",
        root / "name_counts_index",
        "--output-dir",
        output,
        "--gate-cutoffs",
        *cutoffs,
        "--n-jobs",
        "1",
    )
    return _read(output / "linker_training_report.json")


def _fit_pool(manifest: Path) -> tuple[pa.Table, dict[str, pa.Table]]:
    pool = _read(manifest)["tables"]["fit_pool"]
    return pq.read_table(manifest.parent / pool["path"]), {
        block: pq.read_table(manifest.parent / spec["seeds"]) for block, spec in pool["blocks"].items()
    }


def _predictions(model: Path, values: np.ndarray, initial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    artifact = load_production_model(model, n_jobs=1).incremental_linker_artifact
    assert artifact is not None
    probabilities = artifact.predict_probabilities(values, num_threads=1)
    return probabilities, artifact.gate_model.predict_link(np.column_stack((probabilities, initial)))


def test_refit_from_relocated_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    private = tmp_path / "private"
    work = private / "work"
    inputs = private / "inputs"
    stage2 = private / "train"
    stage2.mkdir(parents=True)
    papers = {"a ross": list(range(100, 108)), "b crane": list(range(200, 208)), GATE_BLOCK: list(range(300, 308))}
    with threadpool_limits(limits=1):
        expected_folds, reserved = _prepare_benchmarks(work, inputs, [str(p) for ids in papers.values() for p in ids])
    incremental, arrivals = _prepare_requests(work, inputs, papers)
    plan = work / "pairwise/model_plan.json"
    counts = work / "name_counts_index"
    matrix = stage2 / "matrix"
    matrix.mkdir()
    pending = stage2 / "pending-pairwise"
    pairwise = stage2 / MODEL_NAME
    parameters = {"n_estimators": 12, "min_child_samples": 1, "num_leaves": 4, "verbosity": -1}
    fixed = _write(stage2 / "fixed.json", dict.fromkeys(("main", "nameless"), parameters))
    _run(
        train_pairwise,
        "--model-plan",
        plan,
        "--name-counts-index-root",
        counts,
        "--matrix-work-dir",
        matrix,
        "--fixed-parameters",
        fixed,
        "--train-pairs-size",
        "24",
        "--validation-pairs-size",
        "6",
        "--output-dir",
        pending,
        "--n-jobs",
        "1",
        "--run-full",
    )
    _run(
        release_pairwise,
        "calibrate-eps",
        "--source-bundle",
        pending,
        "--model-plan",
        plan,
        "--output-bundle",
        pairwise,
        "--output-report",
        stage2 / "benchmark-eps.json",
        "--name-counts-index-root",
        counts,
        "--pin-eps",
        "0.38",
        "--pin-close-pair",
        "8",
        "0.05",
    )
    evidence = work / "linker/evidence/manifest.json"
    roles = work / "linker/freeze/assignments.json"
    linker_inputs, linker_tasks = stage2 / "linker-inputs", stage2 / "linker-tasks"
    _run(
        build_linker_inputs,
        "--identity-evidence",
        evidence,
        "--block-role-assignments",
        roles,
        "--model-path",
        pairwise,
        "--output-dir",
        linker_inputs,
        "--incremental-requests",
        incremental,
        "--arrivals",
        arrivals,
        "--since",
        "2026-11-19",
        "--requests-per-block",
        "1",
        "--queries-per-block",
        "2",
    )
    _run(
        build_linker_task_tables,
        "--identity-evidence",
        evidence,
        "--block-role-assignments",
        roles,
        "--block-inputs",
        linker_inputs / "inputs.json",
        "--output-dir",
        linker_tasks,
    )
    private_manifest = linker_tasks / "linker_tasks.json"
    private_gate = _read(private_manifest)["tables"]["gate_thresh"]
    assert set(private_gate["blocks"]) == {GATE_BLOCK}
    assert pq.read_table(linker_tasks / private_gate["path"]).num_rows > 0
    assert pq.read_table(linker_tasks / private_gate["blocks"][GATE_BLOCK]["seeds"]).num_rows == 7
    original_rows, original_seeds = _fit_pool(private_manifest)
    assert set(original_seeds) == FIT_BLOCKS

    features = promoted_linker_feature_columns()
    target = _write(
        stage2 / "target.json",
        {
            "feature_count": len(features),
            "features": features,
            "params": {"n_estimators": 8, "min_child_samples": 1},
            "metrics": {},
        },
    )
    materialized: list[pd.DataFrame] = []
    real_fit = train_linker_and_finalize.fit_linker

    def capture_fit(spec, *, fit_pool_rows, **kwargs):
        materialized.append(fit_pool_rows.copy())
        return real_fit(spec, fit_pool_rows=fit_pool_rows, **kwargs)

    monkeypatch.setattr(train_linker_and_finalize, "fit_linker", capture_fit)
    original = _fit_linker(work, private_manifest, roles, target, pairwise, stage2 / "fit", ("0.5", "0.5"))
    # A fresh fit is provisional until its cutoffs are reviewed.
    assert (Path(original["complete_model_path"]) / PROVISIONAL_MARKER).exists()
    reviewed = stage2 / "reviewed" / MODEL_NAME
    cutoffs = ("0.15", "0.85")
    _run(
        apply_reviewed_eps,
        "--source-model",
        Path(original["complete_model_path"]),
        "--output-model",
        reviewed,
        "--eps",
        "0.33",
        "--gate-cutoffs",
        *cutoffs,
    )
    values = np.ascontiguousarray(materialized[0][list(features)], dtype=np.float32)
    # Exercise both cutoff modes on every frozen row, including any mode absent from the tiny sample.
    initial = np.repeat([False, True], len(values))
    original_predictions = _predictions(reviewed, np.tile(values, (2, 1)), initial)

    bundles = tmp_path / "bundles"
    _run(
        write_release_bundles,
        "--data-root",
        work,
        "--output-root",
        bundles,
        "--model",
        reviewed,
        "--linker-tasks",
        private_manifest,
        "--block-role-assignments",
        roles,
    )
    relocated = tmp_path / "downloaded"
    shutil.copytree(bundles / "inference", relocated)
    shutil.copytree(bundles / "dataset", relocated, dirs_exist_ok=True)
    shutil.rmtree(private)
    assert not private.exists()

    assert validate_release_root(relocated)["dataset_manifest_count"] == 1
    dataset_entries = {
        part for path in (bundles / "dataset").rglob("*") for part in path.relative_to(bundles / "dataset").parts
    }
    assert not dataset_entries & {
        GATE_DATASET,
        f"{GATE_DATASET}.parquet",
        "gate_thresh.parquet",
        "evidence",
        "mining-inputs",
        "mined",
        "pairwise-model",
        MODEL_NAME,
    }
    public_roles, public_manifest = (
        relocated / "linker/freeze/assignments.json",
        relocated / "linker/tasks/manifest.json",
    )
    projected = _read(public_roles)
    assert projected["block_to_role"] == dict.fromkeys(FIT_BLOCKS, "fit_pool")
    assert set(projected["roles"]) == {"fit_pool"}
    assert not {"block_orcids", "gate_block_orcids"} & projected.keys()
    assert set(_read(public_manifest)["tables"]) == {"fit_pool"}
    assert {path.stem for path in (public_manifest.parent / "seeds").iterdir()} == {
        block.replace(" ", "_") for block in FIT_BLOCKS
    }
    released_rows, released_seeds = _fit_pool(public_manifest)
    assert original_rows.equals(released_rows)
    assert released_seeds.keys() == original_seeds.keys()
    for block in released_seeds:
        assert original_seeds[block].equals(released_seeds[block])

    public_plan = relocated / "pairwise/model_plan.json"
    datasets = load_model_plan(public_plan).datasets
    assert set(datasets) == {"qian", "augmented"}
    benchmark = datasets["qian"]
    assert _read(benchmark.files["excluded_signatures"]) == [reserved]
    with open_plan_arrow(benchmark) as arrow, threadpool_limits(limits=1):
        development = load_development_dataset(
            "qian",
            benchmark,
            arrow,
            name_tuples=frozenset(),
            random_seed=42,
            n_jobs=1,
            train_pairs_size=6,
            val_pairs_size=6,
        )
        folds = development.split_cluster_signatures()
        assert reserved not in development.signatures
    assert tuple(list(fold.items()) for fold in folds) == tuple(list(fold.items()) for fold in expected_folds)
    assert development_split_members("qian", benchmark, random_seed=42) == tuple(
        {sid for ids in fold.values() for sid in ids} for fold in expected_folds[:2]
    )

    model = relocated / MODEL_NAME
    assert _read(model / "clusterer.json")["cluster_model"]["eps"] == 0.33
    gate = _read(model / "incremental_linker/metadata.json")["gate_config"]["training_summary"]
    published_cutoffs = (str(gate["t_full"]), str(gate["t_init"]))
    assert published_cutoffs == cutoffs
    refit = _fit_linker(
        relocated,
        public_manifest,
        public_roles,
        model / "reproducibility/incremental_linker_training_target.json",
        model,
        tmp_path / "refit",
        published_cutoffs,
    )
    # The public refit reuses the reviewed target and cutoffs, so it needs no new review.
    assert not (Path(refit["complete_model_path"]) / PROVISIONAL_MARKER).exists()
    assert len(materialized) == 2
    pd.testing.assert_frame_equal(
        materialized[0].drop(columns=list(features)), materialized[1].drop(columns=list(features))
    )
    refit_values = np.ascontiguousarray(materialized[1][list(features)], dtype=np.float32)
    missing = np.isnan(values)
    assert missing.any() and not missing.all()
    np.testing.assert_array_equal(missing, np.isnan(refit_values))
    np.testing.assert_array_equal(values[~missing], refit_values[~missing])
    summary = original["training_summary"]
    assert 0 < summary["positive_rows"] < summary["rows"]
    for field in ("rows", "positive_rows"):
        assert refit["training_summary"][field] == summary[field]
    for candidate in (model, Path(refit["complete_model_path"])):
        probabilities, decisions = _predictions(candidate, np.tile(refit_values, (2, 1)), initial)
        np.testing.assert_array_equal(probabilities, original_predictions[0])
        np.testing.assert_array_equal(decisions, original_predictions[1])

    report = tmp_path / "heldout.json"
    _run(
        release_pairwise,
        "evaluate-heldout",
        "--model-plan",
        public_plan,
        "--model",
        model,
        "--name-counts-index-root",
        relocated / "name_counts_index",
        "--output-report",
        report,
    )
    heldout = _read(report)
    assert heldout["clusterer_config"]["eps"] == 0.33
    assert heldout["pairwise"]["datasets"].keys() == datasets.keys()
    assert heldout["cluster"]["datasets"]["qian"]["inference_signatures"] == 4
