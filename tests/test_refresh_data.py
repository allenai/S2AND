"""Exercise local and S3 private refreshes, evidence eligibility, and public input gates."""

from __future__ import annotations

import io
import json
import pickle
import shutil
import tarfile
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from s2and._sha256 import sha256_file
from s2and.arrow_tables import write_cluster_seeds_arrow, write_name_counts_index
from scripts.common.arrow_roots import read_json_object
from scripts.common.block_roles import load_block_roles
from scripts.common.email_redaction import scan_tree_for_plaintext_emails
from scripts.common.identity_ledger import load_identity_ledger
from scripts.intake import prepare_release_export, refresh_data
from scripts.intake._release_cases import _eligible_cases
from scripts.intake._release_export import ARRIVALS, BUNDLES, PERMISSIONS, RECEIPT, Export, Source, checked_permissions
from scripts.intake._release_intake import check_permissions, pin_conflicts
from scripts.pairwise.prepare_pairwise_inputs import prepare_benchmark
from scripts.release.write_release_bundles import write_release_bundles
from tests.helpers import request_bundle, tiny_name_counts_tuple
from tests.pairwise_release_helpers import write_pairwise_dataset
from tests.test_identity_ledger import DEPOSITED, GOLD
from tests.test_v15_relocated_refit import _augmentation

pytestmark = pytest.mark.tooling
DAY = "2026-12-13"


def _write(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _receipt(folder: Path) -> Export:
    receipt = {
        "snapshot": DAY,
        "production_model": "1.4",
        "complete": True,
        "since": "2026-11-01T00:00:00+00:00",
        "until": "2026-12-13T00:00:00+00:00",
        "files": {k: v for k, v in refresh_data.inventory(folder).items() if k != RECEIPT},
    }
    _write(folder / RECEIPT, receipt)
    return Export(folder.name, receipt)


def _permissions(folder: Path, ids: list[int], *, deny: int = 14) -> None:
    path = folder / PERMISSIONS
    path.parent.mkdir(exist_ok=True)
    pq.write_table(
        pa.table({"corpus_id": ids, "in_s2ag": [n != deny for n in ids], "abstract_shareable": [n == 11 for n in ids]}),
        path,
    )
    _write(
        path.parent / "athena.json",
        {
            "scope": "release",
            "export_snapshot": DAY,
            "s2ag_snapshot": DAY,
            "query_execution_id": "fixture",
            "sha256": sha256_file(path),
            "checked": len(ids),
            "papers_table": f"prod-{DAY}-papers",
            "abstracts_table": f"prod-{DAY}-abstracts",
        },
    )


def _benchmark(root: Path, labels: Path) -> list[int]:
    source = write_pairwise_dataset(labels / "benchmarks")
    # The standard fixture uses paper-N-M keys. Give these actual corpus-shaped paper IDs.
    papers = read_json_object(source["papers"])
    renames = {k: str(i) for i, k in enumerate(papers, 100)}
    _write(source["papers"], {renames[k]: {**p, "paper_id": renames[k]} for k, p in papers.items()})
    signatures = read_json_object(source["signatures"])
    for record in signatures.values():
        record["paper_id"] = renames[record["paper_id"]]
    _write(source["signatures"], signatures)
    with source["specter_embeddings"].open("rb") as stream:
        vectors = pickle.load(stream)
    with source["specter_embeddings"].open("wb") as stream:
        pickle.dump({renames[k]: v for k, v in vectors.items()}, stream)
    _write(source["clusters"].with_name("restored_unknown_signature_ids_20261009.json"), [])
    prepared = root / "prepared"
    prepare_benchmark(
        "qian",
        source_root=labels / "benchmarks",
        fixed_pair_root=labels / "benchmarks",
        output_root=prepared,
        evaluation_pairs=6,
    )
    shutil.copytree(prepared / "populations/identities", labels / "folds")
    _augmentation(prepared, read_json_object(labels / "folds/qian.json"), source)
    shutil.copytree(prepared / "augmented", labels / "augmentation")
    return list(map(int, renames.values()))


def _requests(folder: Path, blocks: dict[str, list[int]]) -> None:
    arrivals = []
    inc = folder / BUNDLES / "incr"
    inc.mkdir(exist_ok=True, parents=True)
    for block, ids in blocks.items():
        bundle = request_bundle(folder / BUNDLES / "full", block, [(str(i), None) for i in ids])
        raw = bundle.parent / block.replace(" ", "_")
        seeds = raw / "cluster_seeds.arrow"
        write_cluster_seeds_arrow(seeds, {f"{n}-0": "seed" for n in ids})
        with tarfile.open(inc / bundle.name, "w:gz") as archive:
            for f in [raw / "signatures.arrow", seeds]:
                archive.add(f, arcname=f.name)
        shutil.rmtree(raw)
        for i, n in enumerate(ids):
            arrivals.append(
                {
                    "cluster_block_key": block,
                    "corpus_paper_id": n,
                    "position": 0,
                    "inserted": datetime(2026, 12 if i == 0 else 9, 3),
                    "updated": datetime(2026, 12, 5),
                    "clusterer": "1.4",
                }
            )
    pq.write_table(pa.Table.from_pylist(arrivals), folder / ARRIVALS)


def _home(tmp: Path) -> tuple[Path, Path]:
    root = tmp / "home"
    folder = tmp / "exports" / f"export_{DAY}"
    policy = root / "policy"
    blocks = {"a ross": [11, 12, 13, 14], "b crane": [21, 22, 23], "c lane": [31, 32, 33]}
    _write(
        policy / "intake.json",
        {
            "source": str(folder.parent),
            "not_before": DAY,
            "minimum_s2ag_snapshot": DAY,
            "production_model": "1.4",
            "release": "1.5",
        },
    )
    _write(
        policy / "history.json",
        {"sources": {"past": {"blocks": ["z example"], "orcids": [GOLD]}}, "promotion_blocks": []},
    )
    _write(policy / "pins.json", {"a ross": "fit_pool", "b crane": "dev_test"})
    _write(policy / "targets.json", {"fit_pool": 1, "dev_test": 1})
    _write(policy / "giant-caps.json", {})
    _write(
        policy / "reviewed.json",
        [
            {
                "author_block": "a ross",
                "author_first": "A",
                "author_last": "Ross",
                "paper_id": "13",
                "author_position": 1,
                "signature_id": "old",
            }
        ],
    )
    (policy / "surname_origin.csv").write_text("surname,broad,fine\nross,other,\n", encoding="utf-8")
    labels = root / "labels"
    gold = labels / "gold_orcid/v2"
    gold.mkdir(parents=True)
    pq.write_table(pa.table({"cluster_block_key": list(blocks), "split": ["development"] * 3}), gold / "blocks.parquet")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "cluster_block_key": b,
                    "corpus_paper_id": i,
                    "position": 0,
                    "orcid": GOLD if b == "a ross" else DEPOSITED,
                    "scored": True,
                    "split": "development",
                }
                for b, ids in blocks.items()
                for i in ids
            ]
        ),
        gold / "labels.parquet",
    )
    judgments = labels / "judgments"
    _write(judgments / "source-signatures.json", {})
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"corpus_paper_id": n, "position": 0, "anchor_status": "anchored", "first": "B", "last": "Crane"}
                for n in (21, 22)
            ]
        ),
        judgments / "november-anchors.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "block": "b crane",
                    "source": "november",
                    "reference": "sample1",
                    "kind": "direct",
                    "ids": ["21-0", "22-0"],
                    "shown_count": 0,
                    "target": [],
                    "answer": "same",
                    "study": "sample1",
                }
            ]
        ),
        judgments / "cases.parquet",
    )
    papers = _benchmark(tmp, labels)
    _requests(folder, dict(list(blocks.items())[:2]))
    write_name_counts_index(folder, tiny_name_counts_tuple())
    _permissions(folder, [*papers, *sum(blocks.values(), [])])
    _receipt(folder)
    first = root / "snapshots/rehearsal"
    _write(first / "private/coverage.json", {"diagnostic": True})
    refresh_data.activate(
        root,
        first,
        {
            "use": "rehearsal",
            "labels": refresh_data.inventory(labels),
            "files": refresh_data.inventory(first),
            "summary": {},
        },
    )
    return root, folder


def test_complete_refresh_uses_one_gate_and_keeps_prior_on_failure(tmp_path: Path) -> None:
    root, folder = _home(tmp_path)
    source = Source(str(folder.parent))
    pointer = root / "current.json"
    original = pointer.read_bytes()
    corrupt = folder / ARRIVALS
    saved = corrupt.read_bytes()
    corrupt.write_bytes(b"broken transfer")
    with pytest.raises(ValueError):
        refresh_data.refresh(root, source)
    assert pointer.read_bytes() == original
    corrupt.write_bytes(saved)
    refresh_data.refresh(root, source)
    generation, _ = refresh_data.current(root, verify=True)
    assert refresh_data.refresh(root, source)["unchanged"]
    work = generation / "work"
    ledger = load_identity_ledger(
        work / "linker/evidence/manifest.json", load_block_roles(work / "linker/freeze/assignments.json")
    )
    assert set(ledger.for_block("a ross").rows) == {"11-0", "12-0", "13-0"}
    assert not ledger.for_block("a ross").eligibility("13-0").fit_ok
    links = pq.read_table(generation / "private/case-links.parquet")
    assert len(links) == 1 and "answer" not in links.column_names
    assert (work / "pairwise/model_plan.json").is_file()
    # The private collection root has a writer lock. Scan the actual Arrow projections.
    for path in [work / "benchmarks/qian", work / "pairwise/augmented", work / "linker/requests/datasets"]:
        assert not scan_tree_for_plaintext_emails(path, strict=True)
    # The data writer opens and verifies the merged projection and runs a strict email scan.
    bundles = tmp_path / "local-projection"
    write_release_bundles(work, bundles)
    assert (bundles / "dataset/benchmarks/qian/manifest.json").is_file()
    private = {"inputs", "policy", "labels", "private", "linker", "evidence", "audit", "request_source.json"}
    assert not any(path.name in private for path in bundles.rglob("*"))
    assert len(list((generation / "private/dev_test/incr").glob("*.tar.gz"))) == 1
    # Two contrary direct answers disappear together. A partially reattached group cannot become a pair.
    direct = {
        "source": "november",
        "kind": "direct",
        "ids": ["21-0", "22-0"],
        "target": [],
        "shown_count": 0,
        "reference": "x",
        "answer": "same",
    }
    group = {**direct, "kind": "group", "ids": ["21-0", "22-0", "23-0"], "target": ["22-0", "23-0"], "shown_count": 2}
    exclusions: Counter[str] = Counter()
    kept = _eligible_cases(
        [direct, {**direct, "ids": list(reversed(direct["ids"])), "answer": "different"}, group],
        ledger.for_block("b crane"),
        {"november": {"21-0": ("exact", "21-0"), "22-0": ("exact", "22-0")}},
        exclusions,
    )
    assert not kept and exclusions == {"unattached": 1, "conflict": 2}
    # Reusing the same input snapshot with another permission receipt must fail the packaging gate.
    path = work / "pairwise/permissions.json"
    _write(path, {"permission_sha256": {"s2ag": "1" * 64, "abstracts": "2" * 64}})
    with pytest.raises(ValueError):
        check_permissions(work)


def test_same_export_extension_preserves_prior_roles_and_validates_arrivals(tmp_path: Path) -> None:
    root, folder = _home(tmp_path)
    source = Source(str(folder.parent))
    refresh_data.refresh(root, source)
    previous, before = refresh_data.current(root)
    next_folder = folder.with_name(folder.name + "_2")
    shutil.copytree(folder, next_folder)
    # Extra blocks are supplied as a complete superset of the prior inventory.
    _requests(tmp_path / "extra", {"c lane": [31, 32, 33]})
    for mode in ("full", "incr"):
        shutil.copyfile(
            tmp_path / "extra" / BUNDLES / mode / "c_lane.arrow.tar.gz",
            next_folder / BUNDLES / mode / "c_lane.arrow.tar.gz",
        )
    _write(root / "policy/targets.json", {"fit_pool": 1, "dev_test": 2})
    _receipt(next_folder)
    with pytest.raises(ValueError):
        refresh_data.refresh(root, source)
    assert refresh_data.current(root, verify=True) == (previous, before)
    pq.write_table(
        pa.concat_tables([pq.read_table(folder / ARRIVALS), pq.read_table(tmp_path / "extra" / ARRIVALS)]),
        next_folder / ARRIVALS,
    )
    _receipt(next_folder)
    refresh_data.refresh(root, source)
    new, _ = refresh_data.current(root, verify=True)
    roles = load_block_roles(new / "work/linker/freeze/assignments.json")
    assert roles.block_to_role == {"a ross": "fit_pool", "b crane": "dev_test", "c lane": "dev_test"}
    assert refresh_data.inventory(previous) == before["files"]


def test_anchor_panels_and_shared_identities_stay_out_of_fit_and_tuning(tmp_path: Path) -> None:
    root, folder = _home(tmp_path)
    policy = root / "policy"
    # Only the reviewed-out mention in the calibration block links it to the
    # arriving fit suggestion. It is exposure evidence, never a training label.
    _requests(folder, {"a ross": [11, 12, 13, 14], "b crane": [21, 22, 23], "c lane": [31, 32, 33]})
    _receipt(folder)
    labels = root / "labels/gold_orcid/v2/labels.parquet"
    gold = pq.read_table(labels).to_pylist()
    for row in gold:
        if row["cluster_block_key"] == "c lane" or row["corpus_paper_id"] == 13:
            row["orcid"] = "0000-0003-3808-2083"
    pq.write_table(pa.Table.from_pylist(gold), labels)
    _write(policy / "pins.json", {"b crane": "dev_test"})
    _write(policy / "leakage-pool.json", {"development_fit_pins": ["c lane"]})
    _write(policy / "targets.json", {"fit_pool": 1, "eps_cal": 1, "dev_test": 1})
    history = {
        "sources": {
            "anchor_v1_cal_select": {"blocks": ["A_ROSS"], "orcids": []},
            "anchor_v1_dev_eval": {"blocks": ["b crane"], "orcids": []},
        },
        "promotion_blocks": [],
    }
    _write(policy / "history.json", history)
    source = Source(str(folder.parent))
    refresh_data.refresh(root, source, accept_label_update=True)
    generation, _ = refresh_data.current(root, verify=True)
    roles = read_json_object(generation / "work/linker/freeze/assignments.json")
    assert roles["block_to_role"] == {"b crane": "dev_test"}
    assert {"a ross", "c lane"} <= set(roles["excluded_blocks"])


def test_more_blocks_can_expand_the_same_permission_cohort_without_changing_old_roles(tmp_path: Path) -> None:
    root, folder = _home(tmp_path)
    policy = root / "policy"
    _write(policy / "pins.json", {"a ross": "fit_pool"})
    _write(policy / "targets.json", {"fit_pool": 2})
    _write(policy / "leakage-pool.json", {"development_fit_pins": ["c lane"]})
    ids = pq.read_table(folder / PERMISSIONS)["corpus_id"].to_pylist()
    _permissions(folder, [i for i in ids if i not in (31, 32, 33)])
    _receipt(folder)
    source = Source(str(folder.parent))
    refresh_data.refresh(root, source)
    old, before = refresh_data.current(root)
    old_roles = load_block_roles(old / "work/linker/freeze/assignments.json")
    assert len(old_roles.pairwise_validation_blocks) == 1
    next_folder = folder.with_name(folder.name + "_1")
    shutil.copytree(folder, next_folder)
    _requests(next_folder, {"c lane": [31, 32, 33]})
    # This is a fitting block. Incremental bundles are only needed for replay roles.
    (next_folder / BUNDLES / "incr/c_lane.arrow.tar.gz").unlink()
    pq.write_table(
        pa.concat_tables([pq.read_table(folder / ARRIVALS), pq.read_table(next_folder / ARRIVALS)]),
        next_folder / ARRIVALS,
    )
    _permissions(next_folder, ids, deny=99)
    _receipt(next_folder)
    with pytest.raises(ValueError):
        refresh_data.refresh(root, source, data_only=True)
    assert refresh_data.current(root)[0] == old
    _permissions(next_folder, ids)
    _receipt(next_folder)
    refresh_data.refresh(root, source, data_only=True)
    refresh_data.refresh(root, source)
    new, after = refresh_data.current(root, verify=True)
    roles = load_block_roles(new / "work/linker/freeze/assignments.json")
    assert roles.block_to_role == {**old_roles.block_to_role, "c lane": "fit_pool"}
    assert roles.pairwise_validation_blocks == old_roles.pairwise_validation_blocks
    assert after["summary"]["permission_sha256"] != before["summary"]["permission_sha256"]
    assert refresh_data.inventory(old) == before["files"]


def test_no_holdout_reclassification_or_unchecked_paper(tmp_path: Path) -> None:
    root, folder = _home(tmp_path)
    assert pin_conflicts(root / "labels", {"a ross": "final_test"}) == ["a ross"]
    with pytest.raises(ValueError):
        checked_permissions(_receipt(folder), folder, root / "labels", minimum_snapshot=date(2026, 12, 14))
    later = {**_receipt(folder).receipt, "until": "2026-12-13T23:30:00-02:00"}
    with pytest.raises(ValueError):
        Export(folder.name, later).validate()
    _permissions(folder, [11, 12, 13, 14, 21, 22, 23])
    with pytest.raises(ValueError):
        checked_permissions(_receipt(folder), folder, root / "labels", minimum_snapshot=date.fromisoformat(DAY))
    receipt = folder / "permissions/athena.json"
    _write(receipt, {**read_json_object(receipt), "scope": "local"})
    with pytest.raises(ValueError):
        checked_permissions(_receipt(folder), folder, root / "labels", minimum_snapshot=date.fromisoformat(DAY))


def test_data_only_bootstrap_preserves_the_source_split_without_gold_outcomes(tmp_path: Path) -> None:
    root, folder = _home(tmp_path)
    # An uninitialized home with metadata only. One required development sentinel belongs to holdout.
    (root / "current.json").unlink()
    gold = root / "labels/gold_orcid/v2"
    (gold / "labels.parquet").unlink()
    pq.write_table(
        pa.table({"cluster_block_key": ["a ross", "B_Crane"], "split": ["development", "holdout"]}),
        gold / "blocks.parquet",
    )
    source = Source(str(folder.parent))
    assert refresh_data.refresh(root, source, inspect=True)["pin_conflicts"] == ["b crane"]
    assert not (root / "staging").exists()
    assert refresh_data.main(["--root", str(root), "--data-only"]) == 0
    generation, catalog = refresh_data.current(root, verify=True)
    assert catalog["use"] == "data_only" and not catalog["roles_frozen"] and not catalog["public_ready"]
    assert catalog["pin_conflicts"] == ["b crane"]
    assert not (generation / "work/linker/freeze").exists()
    assert not (generation / "work/linker/evidence").exists()
    assert not (generation / "work/pairwise/model_plan.json").exists()
    with pytest.raises((FileNotFoundError, ValueError)):
        write_release_bundles(generation / "work", tmp_path / "no-public-inputs")
    assert not (generation / "private/case-links.parquet").exists()
    links = pq.read_table(generation / "private/gathering/case-links.parquet")
    assert not len(links) and "answer" not in links.column_names
    assert "b crane" not in read_json_object(generation / "private/gathering/coverage.json")["blocks"]
    assert not list((root / "staging").iterdir())
    assert refresh_data.refresh(root, source, data_only=True)["unchanged"]
    with pytest.raises(ValueError):
        refresh_data.refresh(root, source)
    assert refresh_data.current(root, verify=True) == (generation, catalog)


def test_gathering_keeps_unassigned_cases_with_source_specific_author_slots(tmp_path: Path) -> None:
    root, folder = _home(tmp_path)
    source = Source(str(folder.parent))
    policy = root / "policy"
    _write(policy / "pins.json", {"a ross": "fit_pool"})
    _write(policy / "targets.json", {"fit_pool": 1})
    _write(
        policy / "history.json", {"sources": {"prior": {"blocks": ["b crane"], "orcids": []}}, "promotion_blocks": []}
    )
    judgments = root / "labels/judgments"
    # The same two historical IDs refer to different pairs in the two studies.
    index = {}
    cases = []
    example = pq.read_table(judgments / "cases.parquet").to_pylist()[0]
    for study, papers in (("first", ["21", "22"]), ("later", ["21", "23"])):
        slots = pa.table(
            {
                "signature_id": ["x", "y"],
                "paper_id": papers,
                "author_position": [0, 0],
                "author_first": ["B", "B"],
                "author_last": ["Crane", "Crane"],
                "author_block": ["b crane"] * 2,
            }
        )
        index[study] = f"{study}.arrow"
        with pa.ipc.new_file(judgments / index[study], slots.schema) as writer:
            writer.write_table(slots)
        cases.append({**example, "source": study, "ids": ["x", "y"]})
    _write(judgments / "source-signatures.json", {"b crane": index})
    pq.write_table(pa.Table.from_pylist(cases), judgments / "cases.parquet")
    refresh_data.refresh(root, source, accept_label_update=True)
    generation, _ = refresh_data.current(root, verify=True)
    assert "b crane" not in load_block_roles(generation / "work/linker/freeze/assignments.json").block_to_role
    assert not len(pq.read_table(generation / "private/case-links.parquet"))
    links = pq.read_table(generation / "private/gathering/case-links.parquet")
    assert "answer" not in links.column_names
    assert {r["source"]: r["ids"] for r in links.to_pylist()} == {"first": ["21-0", "22-0"], "later": ["21-0", "23-0"]}
    # Missing Gold metadata permits historical matching only for known, unprotected names.
    pq.write_table(
        pa.table({"cluster_block_key": ["a ross"], "split": ["development"]}),
        root / "labels/gold_orcid/v2/blocks.parquet",
    )
    refresh_data.refresh(root, source, accept_label_update=True, data_only=True)
    new, _ = refresh_data.current(root, verify=True)
    assert pq.read_table(new / "private/gathering/case-links.parquet").equals(links)
    _write(
        policy / "history.json",
        {"sources": {"prior": {"blocks": ["b crane"], "orcids": []}}, "promotion_blocks": ["b crane"]},
    )
    refresh_data.refresh(root, source, data_only=True)
    protected, _ = refresh_data.current(root, verify=True)
    assert not len(pq.read_table(protected / "private/gathering/case-links.parquet"))


def test_prepare_export_includes_denials_and_all_benchmark_origins(tmp_path: Path) -> None:
    root, folder = _home(tmp_path)
    owner = read_json_object(folder / RECEIPT)
    (folder / RECEIPT).unlink()
    ids = tmp_path / "paper-ids.txt"
    args = ["--root", str(root), str(folder)]
    (root / "policy/recheck-paper-ids.txt").write_text("31\n34\n", encoding="ascii")
    with pytest.raises(ValueError):
        prepare_release_export.write_receipt(
            root, folder, production_model="1.4", since=owner["since"], until=owner["until"]
        )
    assert not (folder / RECEIPT).exists()
    (root / "policy/recheck-paper-ids.txt").write_text("31\n", encoding="ascii")
    prepare_release_export.main([*args, "paper-ids", "--output", str(ids)])
    expected = set(map(str, pq.read_table(folder / PERMISSIONS)["corpus_id"].to_pylist())) - {"32", "33"}
    assert ids.read_text().splitlines() == sorted(expected)
    assert "14" in expected
    prepare_release_export.main(
        [*args, "receipt", "--production-model", "1.4", "--since", owner["since"], "--until", owner["until"]]
    )
    assert Source(str(folder.parent)).latest(date.fromisoformat(DAY), production_model="1.4").receipt == owner
    refresh_data.refresh(root, Source(str(folder.parent)), data_only=True)
    generation, _ = refresh_data.current(root, verify=True)
    assert read_json_object(generation / "private/benchmark-recheck.json")["now_in_s2ag"] == ["31"]


def test_quota_policy_or_label_change_cannot_move_a_previous_block(tmp_path: Path) -> None:
    root, folder = _home(tmp_path)
    source = Source(str(folder.parent))
    # Pins may use either key convention, as in pin_conflicts.
    _write(root / "policy/pins.json", {"A_Ross": "fit_pool"})
    refresh_data.refresh(root, source)
    expected = {"a ross": "fit_pool", "b crane": "dev_test"}
    _write(root / "policy/targets.json", {"fit_pool": 2, "dev_test": 0})
    refresh_data.refresh(root, source)
    updated, _ = refresh_data.current(root, verify=True)
    assert load_block_roles(updated / "work/linker/freeze/assignments.json").block_to_role == expected
    # A fresh draw at these quotas would move the development block into training.
    _write(root / "policy/reviewed.json", [])
    refresh_data.refresh(root, source)
    reviewed, _ = refresh_data.current(root, verify=True)
    assert load_block_roles(reviewed / "work/linker/freeze/assignments.json").block_to_role == expected
    cases = root / "labels/judgments/cases.parquet"
    pq.write_table(pa.Table.from_pylist([{**pq.read_table(cases).to_pylist()[0], "reference": "corrected"}]), cases)
    refresh_data.refresh(root, source, accept_label_update=True)
    relabeled, _ = refresh_data.current(root, verify=True)
    assert load_block_roles(relabeled / "work/linker/freeze/assignments.json").block_to_role == expected


def test_reviewed_policy_or_label_update_rebuilds_the_same_export(tmp_path: Path) -> None:
    root, folder = _home(tmp_path)
    source = Source(str(folder.parent))
    refresh_data.refresh(root, source)
    old, _ = refresh_data.current(root)
    _write(root / "policy/reviewed.json", [])
    refresh_data.refresh(root, source)
    rebuilt, _ = refresh_data.current(root, verify=True)
    assert old != rebuilt
    linker = rebuilt / "work/linker"
    ledger = load_identity_ledger(
        linker / "evidence/manifest.json", load_block_roles(linker / "freeze/assignments.json")
    )
    assert ledger.for_block("a ross").eligibility("13-0").fit_ok
    cases = root / "labels/judgments/cases.parquet"
    original = pq.read_table(cases).to_pylist()
    pq.write_table(pa.Table.from_pylist([{**original[0], "reference": "corrected"}]), cases)
    with pytest.raises(ValueError):
        refresh_data.current(root, verify=True)
    with pytest.raises(ValueError):
        refresh_data.refresh(root, source)
    assert refresh_data.current(root)[0] == rebuilt
    refresh_data.refresh(root, source, accept_label_update=True)
    latest, _ = refresh_data.current(root, verify=True)
    assert pq.read_table(latest / "private/case-links.parquet")["reference"].to_pylist() == ["corrected"]
    assert refresh_data.refresh(root, source)["unchanged"]


def test_s3_discovers_complete_exports_and_downloads_only_declared_inputs(tmp_path: Path) -> None:
    from botocore.response import StreamingBody

    class S3:
        def get_paginator(self, name: str) -> S3:
            return self

        def paginate(self, **kwargs: Any) -> list[dict]:
            return [{"CommonPrefixes": [{"Prefix": f"requests/{d.name}/"} for d in tmp_path.iterdir() if d.is_dir()]}]

        def get_object(self, *, Bucket: str, Key: str) -> dict:
            data = (tmp_path / Key.removeprefix("requests/")).read_bytes()
            return {"Body": StreamingBody(io.BytesIO(data), len(data))}

    folder = tmp_path / f"export_{DAY}"
    for k in [
        ARRIVALS,
        PERMISSIONS,
        "permissions/athena.json",
        "name_counts_index/manifest.json",
        *(f"{BUNDLES}/{mode}/key.arrow.tar.gz" for mode in ("full", "incr")),
    ]:
        _write(folder / k, {})
    chosen = _receipt(folder)
    _write(tmp_path / f"export_{DAY}_2" / RECEIPT, {"complete": False})
    _write(tmp_path / f"export_{DAY}_02" / RECEIPT, {"complete": True, "production_model": "1.3"})
    source = Source("s3://fixture/requests/", client=S3())
    export = source.latest(date.fromisoformat(DAY), production_model="1.4")
    assert export.digest == chosen.digest
    source.fetch(export, tmp_path / "copy")
    assert refresh_data.inventory(tmp_path / "copy") == chosen.files
    poisoned = {**chosen.receipt, "files": {**chosen.files, "name_counts_index/..\\bad.bin": "0" * 64}}
    with pytest.raises(ValueError):
        source.fetch(Export(folder.name, poisoned), tmp_path / "other")
    _write(tmp_path / f"export_{DAY}_3" / RECEIPT, {**chosen.receipt, "production_model": "1.5"})
    with pytest.raises(ValueError):
        source.latest(date.fromisoformat(DAY), production_model="1.4")
    assert source.latest(date.fromisoformat(DAY), production_model="1.5").directory.endswith("_3")
