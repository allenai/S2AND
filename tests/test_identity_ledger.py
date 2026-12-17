import json
import os
import tarfile
import threading
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from s2and.arrow_tables import write_name_counts_index
from scripts.common.arrow_roots import fit_work_path
from tests.fixture_templates import copy_template
from tests.helpers import request_bundle

# These publish datasets, which needs the release email key.
pytestmark = pytest.mark.tooling
GOLD = "0000-0002-1694-233X"
DEPOSITED = "0000-0001-5109-3700"
HOLDOUT = "0000-0003-3808-2083"
# The synthetic block has one mismatched name among three gold rows.
FIXTURE_UNMATCHED_LIMIT = 1 / 3


def _build_evidence_inputs(tmp_path: Path) -> tuple[Path, Path]:
    from scripts.intake.requests_to_datasets import convert_requests

    first = request_bundle(
        tmp_path, "a lovelace", [("1", DEPOSITED), ("2", DEPOSITED), ("3", None), ("4", None), ("998", None)]
    )
    second = request_bundle(tmp_path, "g hopper", [("5", None)])
    index, _ = write_name_counts_index(tmp_path, ({}, {}, {}, {}))
    snapshot = tmp_path / "snapshot"
    convert_requests(
        [first, second],
        snapshot,
        Path(index),
        allowed_papers=frozenset({*"12345", "999"}),
        abstract_allowed_papers=frozenset(),
    )
    gold = tmp_path / "gold.parquet"
    pq.write_table(
        pa.table(
            {
                "cluster_block_key": ["A_Lovelace", "a lovelace", "g hopper", "a lovelace"],
                "corpus_paper_id": [1, 3, 5, 4],
                "position": [0, 0, 0, 0],
                "orcid": [GOLD, GOLD, GOLD, DEPOSITED],
                "split": ["development", "development", "holdout", "development"],
                "scored": [True, False, True, True],
                "author_last": ["Lovelace", "Lovelace", "Hopper", "Wrong"],
            }
        ),
        gold,
    )
    return snapshot, gold


@pytest.fixture(scope="module")
def _evidence_inputs_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("evidence_inputs")
    _build_evidence_inputs(root)
    return root


@pytest.fixture
def evidence_inputs(_evidence_inputs_template: Path, tmp_path: Path) -> tuple[Path, Path]:
    snapshot = tmp_path / "snapshot"
    copy_template(_evidence_inputs_template, tmp_path)
    # The intake keeps its permission records outside the published snapshot.
    copy_template(fit_work_path(_evidence_inputs_template / "snapshot"), fit_work_path(snapshot))
    return snapshot, tmp_path / "gold.parquet"


def test_evidence_keeps_all_verified_sources_and_flags(evidence_inputs: tuple[Path, Path], tmp_path: Path) -> None:
    from scripts.common.identity_ledger import load_identity_evidence
    from scripts.intake.build_identity_evidence import build_identity_evidence

    snapshot, gold = evidence_inputs
    output = tmp_path / "evidence"
    result = build_identity_evidence(
        snapshot, gold, output, {"g hopper": ["5-0"]}, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT
    )
    ledger = load_identity_evidence(output / "manifest.json")
    rows = ledger.read_block("a_lovelace")
    assert rows["1-0"]["gold"] == [{"orcid": GOLD, "scored": True, "split": "development"}]
    assert rows["1-0"]["evidence_state"] == "conflict"
    assert rows["2-0"]["deposited_orcid"] == DEPOSITED
    assert rows["2-0"]["gold"] == []
    assert rows["3-0"]["gold"] == [{"orcid": GOLD, "scored": False, "split": "development"}]
    assert rows["4-0"]["rejected_gold"][0]["orcid"] == DEPOSITED
    assert rows["4-0"]["gold"] == []
    assert result["audit"]["a lovelace"]["dropped_name_mismatch"] == 1
    assert ledger.read_block("g hopper")["5-0"]["reviewed_error"]
    partition = output / json.loads((output / "manifest.json").read_text())["blocks"]["a lovelace"]["path"]
    partition.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        ledger.read_block("a lovelace")


@pytest.mark.parametrize("role", ["fit_pool", "gate_thresh"])
def test_rejected_gold_vetoes_a_foreign_role(evidence_inputs: tuple[Path, Path], tmp_path: Path, role: str) -> None:
    from scripts.common.block_roles import load_block_roles
    from scripts.common.identity_ledger import load_identity_ledger
    from scripts.intake.assign_block_roles import freeze_identity_roles
    from scripts.intake.build_freeze_input import build_freeze_input
    from scripts.intake.build_identity_evidence import build_identity_evidence

    snapshot, gold = evidence_inputs
    labels = pq.read_table(gold)
    labels = labels.set_column(3, "orcid", pa.array([GOLD, GOLD, HOLDOUT, DEPOSITED]))
    foreign = dict(labels.to_pylist()[2], cluster_block_key="l a", corpus_paper_id=4, author_last="Lovelace")
    pq.write_table(pa.concat_tables([labels, pa.Table.from_pylist([foreign], schema=labels.schema)]), gold)
    evidence = tmp_path / "evidence"
    audit = build_identity_evidence(
        snapshot, gold, evidence, {"a lovelace": ["1-0", "2-0"]}, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT
    )["audit"]["a lovelace"]
    source = tmp_path / "gold-blocks.parquet"
    pq.write_table(
        pa.table({"cluster_block_key": ["a lovelace", "g hopper"], "split": ["development", "holdout"]}), source
    )
    blocks = tmp_path / "blocks.parquet"
    build_freeze_input(evidence / "manifest.json", source, blocks)
    frozen = tmp_path / "roles.json"
    roles = freeze_identity_roles(blocks, evidence / "manifest.json", {role: 1, "final_test": 1})
    frozen.write_text(json.dumps(roles), encoding="utf-8")
    ledger = load_identity_ledger(evidence / "manifest.json", load_block_roles(frozen))
    assert ledger is not None
    rejected = ledger.for_block("a lovelace").eligibility("4-0")
    assert not rejected.fit_ok
    assert rejected.score_orcid is None
    assert not rejected.identities
    assert ledger.for_block("g hopper").scored() == {"5-0": HOLDOUT}
    assert audit["dropped_name_order_rotation"] == 1
    assert rejected.identity_veto == (role == "gate_thresh")
    if role == "gate_thresh":
        assert DEPOSITED not in ledger.roles.identity_roles
        refrozen = replace(
            ledger.roles, identity_roles={**ledger.roles.identity_roles, DEPOSITED: frozenset({"final_test"})}
        )
        assert ledger.roles.bindings_for({"a lovelace"}) != refrozen.bindings_for({"a lovelace"})


def test_ambiguous_gold_position_is_never_a_mining_endpoint() -> None:
    import pandas as pd

    from scripts.common.block_roles import BlockRoles
    from scripts.common.identity_ledger import BlockEligibility
    from scripts.intake.build_identity_evidence import _block_rows
    from scripts.intake.prepare_identity_labels import SignatureJoin

    block, role, paper = "c klein", "fit_pool", "173993366"
    rows = [
        {
            "signature_id": f"{paper}-{pos}",
            "paper_id": paper,
            "author_position": pos,
            "author_block": block,
            "author_first": first,
            "author_last": "Klein",
        }
        for pos, first in ((1, "Carol"), (2, "Charles"))
    ]
    label = {
        "cluster_block_key": block,
        "corpus_paper_id": int(paper),
        "position": 2,
        "orcid": GOLD,
        "scored": True,
        "split": "development",
    }
    evidence, audit = _block_rows(SignatureJoin(pd.DataFrame(rows)), block, [label], (), ())
    roles = BlockRoles({block: role}, "", {block: frozenset({GOLD})}, {GOLD: frozenset({role})})
    view = BlockEligibility(block, role, "development", {row["signature_id"]: row for row in evidence}, roles)
    decision = view.eligibility(f"{paper}-2")
    assert not decision.identities
    assert decision.score_orcid is None
    assert not decision.fit_ok
    other = view.eligibility(f"{paper}-1")
    assert not other.fit_ok
    assert other.score_orcid is None
    assert not other.identities
    assert audit["dropped_ambiguous_paper_block"] == 1


def test_freeze_distinguishes_slavic_from_other_eastern_european_surnames(tmp_path: Path) -> None:
    from scripts.eps.clustering_metrics import scope_blocks
    from scripts.intake.build_freeze_input import _read_origins

    origins = tmp_path / "origins.csv"
    origins.write_text(
        "surname,broad,fine\nKruk,eastern_european,Slavic\nNagy,eastern_european,hungarian\nLee,east_asian,korean\n",
        encoding="utf-8",
    )
    strata = {f"a {name}": f"1001-15000|{group}" for name, group in _read_origins(origins).items()}
    scopes = scope_blocks({block: {"signatures": 7000} for block in strata}, strata)
    assert scopes["6001-15000/Slavic"] == ["a kruk"]
    assert scopes["6001-15000/East Asian"] == ["a lee"]
    with origins.open("a", encoding="utf-8") as stream:
        stream.write("Kruk,east_asian,Slavic\n")
    with pytest.raises(ValueError):
        _read_origins(origins)
    origins.write_text("surname,broad\nKruk,eastern_european\n", encoding="utf-8")
    with pytest.raises(ValueError):
        _read_origins(origins)


def test_freeze_input_counts_both_sources_once(
    evidence_inputs: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.intake.build_freeze_input import main
    from scripts.intake.build_identity_evidence import build_identity_evidence

    snapshot, gold = evidence_inputs
    evidence = tmp_path / "freeze-evidence"
    build_identity_evidence(snapshot, gold, evidence, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT)
    source = tmp_path / "blocks.parquet"
    pq.write_table(
        pa.table({"cluster_block_key": ["g hopper", "a lovelace"], "split": ["holdout", "development"]}), source
    )
    output = tmp_path / "freeze-input.parquet"
    origins = tmp_path / "origins.csv"
    origins.write_text("surname,broad\nLovelace,northern_european\n", encoding="utf-8")
    args = [
        "--identity-evidence",
        str(evidence / "manifest.json"),
        "--gold-blocks",
        str(source),
        "--output",
        str(output),
    ]
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert "--surname-origin-csv" in capsys.readouterr().err
    assert not output.exists()
    assert main([*args, "--surname-origin-csv", str(origins)]) == 0
    coverage = json.loads(capsys.readouterr().out)["surname_origin_coverage"]
    assert coverage == {"matched_blocks": 1, "matched_surnames": 1, "missing_blocks": 1, "missing_surnames": 1}
    first, second = pq.read_table(output).to_pylist()
    assert first["signature_count"] == 4
    assert first["stratum"] == "<=1000|northern_european"
    assert dict(first["orcid_mention_counts"]) == {DEPOSITED: 2, GOLD: 2}
    assert second["source_split"] == "holdout"
    assert second["stratum"] == "<=1000|other"


@pytest.mark.parametrize(
    ("gold_block", "gold_position", "reason"),
    [
        ("a lovelace", 1, "dropped_position_shift"),
        ("g hopper", 0, "dropped_block_key_mismatch"),
        ("l ada", 0, "dropped_name_order_rotation"),
    ],
)
def test_rejected_gold_never_supplies_an_identity_or_label(gold_block: str, gold_position: int, reason: str) -> None:
    import pandas as pd

    from scripts.common.block_roles import BlockRoles
    from scripts.common.identity_ledger import BlockEligibility
    from scripts.intake.build_freeze_input import mention_counts
    from scripts.intake.build_identity_evidence import _block_rows
    from scripts.intake.prepare_identity_labels import SignatureJoin

    block, role = "a lovelace", "fit_pool"
    signatures = pd.DataFrame(
        {
            "signature_id": ["1-0", "2-0"],
            "paper_id": ["1", "2"],
            "author_position": [0, 0],
            "author_block": [block, block],
            "author_first": ["Ada", "Ada"],
            "author_last": ["Lovelace", "Lovelace"],
        }
    )
    gold = {"cluster_block_key": block, "position": 0, "orcid": GOLD, "scored": True, "split": "development"}
    rows, audit = _block_rows(
        SignatureJoin(signatures),
        block,
        [
            dict(gold, corpus_paper_id=1),
            dict(gold, corpus_paper_id=1, cluster_block_key=gold_block, position=gold_position),
            dict(gold, corpus_paper_id=2),
            dict(gold, corpus_paper_id=1, cluster_block_key=gold_block, position=gold_position, orcid=DEPOSITED),
        ],
        (),
        (),
    )
    assert audit[reason] == 2
    roles = BlockRoles({block: role}, "", {block: frozenset({GOLD})}, {GOLD: frozenset({role})})
    view = BlockEligibility(block, role, "development", {row["signature_id"]: row for row in rows}, roles)
    assert mention_counts(view.rows) == {GOLD: 2}
    rejected = view.eligibility("1-0")
    assert not rejected.fit_ok
    assert rejected.score_orcid is None
    assert rejected.identities == {GOLD}
    fitting_seeds = [sid for sid in view.rows if view.eligibility(sid).fit_ok]
    assert fitting_seeds == ["2-0"]
    assert view.component_label(fitting_seeds) == GOLD


def test_unknown_identity_cannot_supply_a_fitting_label() -> None:
    from scripts.common.block_roles import BlockRoles
    from scripts.common.identity_ledger import BlockEligibility, MentionEvidence

    block, role = "a lovelace", "fit_pool"
    row = MentionEvidence(
        block_key=block,
        signature_id="2-0",
        corpus_paper_id="2",
        position=0,
        gold=[{"orcid": GOLD, "scored": True, "split": "development"}],
        deposited_orcid=None,
        excluded=False,
        reviewed_error=False,
        evidence_state="single",
    )
    roles = BlockRoles({block: role}, "", {block: frozenset()}, {GOLD: frozenset({role})})
    view = BlockEligibility(block, role, "development", {"2-0": row}, roles)
    with pytest.raises(ValueError):
        view.scored()


def test_freeze_checks_unlabeled_paper_positions_across_blocks(tmp_path: Path) -> None:
    from scripts.intake.assign_block_roles import freeze_identity_roles
    from scripts.intake.build_freeze_input import build_freeze_input
    from scripts.intake.build_identity_evidence import build_identity_evidence
    from scripts.intake.requests_to_datasets import convert_requests

    first = request_bundle(tmp_path, "a lovelace", [("1", None), ("2", None)])
    second = request_bundle(tmp_path, "g hopper", [("1", None), ("3", None)])
    index, _ = write_name_counts_index(tmp_path, ({}, {}, {}, {}))
    snapshot = tmp_path / "snapshot"
    convert_requests(
        [first, second], snapshot, Path(index), allowed_papers=frozenset("123"), abstract_allowed_papers=frozenset()
    )
    source = tmp_path / "blocks.parquet"
    blocks = ["a lovelace", "g hopper"]
    splits = ["development", "holdout"]
    pq.write_table(pa.table({"cluster_block_key": blocks, "split": splits}), source)
    gold = tmp_path / "gold.parquet"
    pq.write_table(
        pa.table(
            {
                "cluster_block_key": blocks,
                "corpus_paper_id": [2, 3],
                "position": [0, 0],
                "orcid": [GOLD, HOLDOUT],
                "split": splits,
                "scored": [True, True],
            }
        ),
        gold,
    )

    def freeze(root: Path, reviewed: dict[str, list[str]]) -> None:
        build_identity_evidence(snapshot, gold, root, reviewed)
        evidence = root / "manifest.json"
        path = root / "freeze-input.parquet"
        build_freeze_input(evidence, source, path)
        freeze_identity_roles(path, evidence, {"fit_pool": 1, "final_test": 1})

    with pytest.raises(ValueError, match="Paper position"):
        freeze(tmp_path / "initial", {})
    freeze(tmp_path / "reviewed", {block: ["1-0"] for block in blocks})


def test_freeze_masks_shared_identities_and_reserves_sealed_strata(
    evidence_inputs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.common.block_roles import load_block_roles
    from scripts.common.identity_ledger import load_identity_ledger
    from scripts.intake.assign_block_roles import BlockSpec, assign_block_roles, freeze_identity_roles
    from scripts.intake.build_freeze_input import build_freeze_input
    from scripts.intake.build_identity_evidence import build_identity_evidence

    snapshot, gold = evidence_inputs
    evidence = tmp_path / "evidence"
    build_identity_evidence(snapshot, gold, evidence, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT)
    source = tmp_path / "blocks.parquet"
    pq.write_table(
        pa.table({"cluster_block_key": ["g hopper", "a lovelace"], "split": ["holdout", "development"]}), source
    )
    blocks = tmp_path / "freeze-input.parquet"
    build_freeze_input(evidence / "manifest.json", source, blocks)
    targets = {"fit_pool": 1, "final_test": 1}
    frozen = freeze_identity_roles(blocks, evidence / "manifest.json", targets)
    manifest = tmp_path / "assignments.json"
    manifest.write_text(json.dumps(frozen))
    roles = load_block_roles(manifest)
    ledger = load_identity_ledger(evidence / "manifest.json", roles)
    assert not ledger.for_block("a lovelace").scored()
    assert not ledger.for_block("g hopper").scored()
    # A private deposit can be eligible context without being a scored Gold label.
    deposit = ledger.for_block("a lovelace").eligibility("2-0")
    assert deposit.fit_ok and deposit.identities == {DEPOSITED} and deposit.score_orcid is None
    assert "orcid_home_role" not in frozen
    assert frozen["verification"]["cross_role_mentions_by_role"]["fit_pool"] == 2
    # A master's fit block has since become a development sentinel.
    with monkeypatch.context() as patch:
        patch.setattr("scripts.common.block_roles.LEGACY_DEV_TEST_BLOCKS", frozenset({"a lovelace"}))
        with pytest.raises(ValueError):
            load_block_roles(manifest)
    origins = tmp_path / "origins.csv"
    origins.write_text("surname,broad,fine\nLovelace,eastern_european,slavic\n", encoding="utf-8")
    updated = tmp_path / "updated-input.parquet"
    build_freeze_input(evidence / "manifest.json", source, updated, surname_origin_csv=origins)
    with pytest.raises(ValueError):
        freeze_identity_roles(updated, evidence / "manifest.json", {}, prior_path=manifest, fresh=True)
    with pytest.raises(ValueError, match="new or previously unassigned exported blocks"):
        freeze_identity_roles(
            blocks,
            evidence / "manifest.json",
            targets,
            prior_path=manifest,
            extra_pins={"a lovelace": "fit_pool"},
        )
    allocation = assign_block_roles(
        [
            BlockSpec("a block", 1, stratum="singleton"),
            BlockSpec("b block", 1, stratum="paired"),
            BlockSpec("c block", 1, stratum="paired"),
        ],
        {"final_test": 2},
    )
    assert "a block" in allocation["roles"]["final_test"]
    assert not allocation["stratum_shortfalls"]


def test_freeze_excludes_eps_block_without_repeated_scored_orcid(
    evidence_inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    from scripts.intake.assign_block_roles import freeze_identity_roles
    from scripts.intake.build_freeze_input import build_freeze_input
    from scripts.intake.build_identity_evidence import build_identity_evidence

    snapshot, gold = evidence_inputs
    evidence = tmp_path / "evidence" / "manifest.json"
    build_identity_evidence(snapshot, gold, evidence.parent, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT)
    source = tmp_path / "source.parquet"
    pq.write_table(
        pa.table({"cluster_block_key": ["a lovelace", "g hopper"], "split": ["development", "holdout"]}), source
    )
    blocks = tmp_path / "freeze.parquet"
    build_freeze_input(evidence, source, blocks)
    frozen = freeze_identity_roles(
        blocks, evidence, {"eps_cal": 1, "final_test": 1}, extra_pins={"a lovelace": "eps_cal"}
    )
    assert frozen["roles"]["eps_cal"] == []
    assert frozen["roles"]["final_test"] == ["g hopper"]
    assert frozen["shortfalls"] == {"eps_cal": 1}
    assert frozen["excluded_block_reasons"] == {"a lovelace": "no_repeated_scored_orcid"}


def test_eligibility_blocks_conflicting_and_cross_role_mentions(
    evidence_inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    from scripts.common.block_roles import load_block_roles
    from scripts.common.identity_ledger import load_identity_ledger
    from scripts.intake.assign_block_roles import freeze_identity_roles
    from scripts.intake.build_freeze_input import build_freeze_input
    from scripts.intake.build_identity_evidence import build_identity_evidence

    snapshot, gold = evidence_inputs
    output = tmp_path / "evidence"
    build_identity_evidence(snapshot, gold, output, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT)
    evidence = output / "manifest.json"
    source = tmp_path / "blocks.parquet"
    pq.write_table(
        pa.table({"cluster_block_key": ["a lovelace", "g hopper"], "split": ["development", "holdout"]}), source
    )
    blocks = tmp_path / "freeze.parquet"
    build_freeze_input(evidence, source, blocks)
    frozen = tmp_path / "roles.json"
    frozen.write_text(json.dumps(freeze_identity_roles(blocks, evidence, {"fit_pool": 1, "final_test": 1})))
    ledger = load_identity_ledger(evidence, load_block_roles(frozen))
    assert ledger is not None
    block = ledger.for_block("a lovelace")
    assert not block.eligibility("1-0").fit_ok
    assert not block.eligibility("3-0").fit_ok
    assert block.eligibility("2-0").fit_ok
    assert not block.eligibility("4-0").fit_ok
    assert block.eligibility("4-0").score_orcid is None
    assert block.component_label(["1-0", "2-0"]) is None
    assert not ledger.for_block("g hopper").scored()
    with pytest.raises(ValueError, match="No identity evidence"):
        block.eligibility("missing")


@pytest.mark.skipif(os.name != "nt", reason="Windows denies a directory rename while a member is open")
def test_evidence_publish_waits_for_a_brief_windows_reader(tmp_path: Path) -> None:
    from scripts.intake.build_identity_evidence import _publish_evidence_directory

    staging, output = tmp_path / "staged", tmp_path / "complete"
    staging.mkdir()
    member = staging / "block.parquet"
    member.write_bytes(b"original")
    with member.open("rb") as reader:
        release = threading.Timer(0.1, reader.close)
        release.start()
        try:
            _publish_evidence_directory(staging, output)
        finally:
            release.join()
    assert (output / member.name).read_bytes() == b"original"


def test_evidence_excludes_over_limit_blocks_and_rejects_stale_exclusions(
    evidence_inputs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.common import identity_ledger, orcid_references
    from scripts.intake.build_identity_evidence import build_identity_evidence

    snapshot, gold = evidence_inputs
    original = pq.read_table(gold)
    output = tmp_path / "identity"
    missing = original.slice(0, 1).set_column(1, "corpus_paper_id", pa.array([999]))
    pq.write_table(pa.concat_tables([original, missing]), gold)
    excluded = build_identity_evidence(snapshot, gold, output)
    assert excluded["excluded_blocks"] == {"a lovelace": ["unmatched_gold", "absent_from_export"]}
    assert excluded["exclusions_by_reason"] == {"unmatched_gold": 1, "absent_from_export": 1}
    assert set(excluded["blocks"]) == {"g hopper"}
    assert identity_ledger.load_identity_evidence(output / "manifest.json").read_block("g hopper").keys() == {"5-0"}
    resumed = build_identity_evidence(
        snapshot, gold, output, max_unmatched_gold=0.25, max_absent_from_export=0.25, append=True
    )
    assert not resumed["excluded_blocks"]
    assert set(resumed["blocks"]) == {"a lovelace", "g hopper"}
    assert resumed["blocks"]["g hopper"] == excluded["blocks"]["g hopper"]
    pq.write_table(missing, gold)
    with pytest.raises(ValueError, match="No gold rows matched"):
        build_identity_evidence(snapshot, gold, tmp_path / "no-match", max_absent_from_export=1)
    pq.write_table(original, gold)
    output = tmp_path / "within-limit"
    build_identity_evidence(snapshot, gold, output, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT)
    monkeypatch.setattr(orcid_references, "EXCLUDED_ORCID_GROUPS", frozenset({GOLD}))
    with pytest.raises(ValueError, match="excluded ORCID groups"):
        identity_ledger.load_identity_evidence(output / "manifest.json")


def test_unmatched_gold_limit_ignores_vetoed_same_paper_rows() -> None:
    from scripts.intake.build_identity_evidence import _join_error_count

    # A Vietnamese block with many same-surname coauthors must not fail on its vetoed rows alone.
    assert _join_error_count({"ambiguous_paper_block": 50, "absent_from_export": 2, "position_shift": 3}) == 3


def test_unmatched_gold_limit_excludes_permission_filtered_rows_per_block(
    evidence_inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    from scripts.intake.build_identity_evidence import build_identity_evidence
    from scripts.intake.requests_to_datasets import convert_requests

    snapshot, gold = evidence_inputs
    # Expand permissions on a later intake without changing what the first block retained.
    bundle = request_bundle(tmp_path / "later", "t pham", [("6", None)])
    convert_requests(
        [bundle],
        snapshot,
        tmp_path / "name_counts_index",
        allowed_papers=frozenset({*"123456", "998", "999"}),
        abstract_allowed_papers=frozenset(),
    )
    original = pq.read_table(gold)
    template = original.slice(0, 1)
    denied = template.set_column(1, "corpus_paper_id", pa.array([998]))
    missing = template.set_column(1, "corpus_paper_id", pa.array([997]))
    pq.write_table(pa.concat_tables([original, denied]), gold)
    output = tmp_path / "evidence"
    audit = build_identity_evidence(snapshot, gold, output, max_unmatched_gold=0.34)["audit"]["a lovelace"]
    assert audit["permission_filtered_gold_rows"] == 1
    assert not audit.get("dropped_unmatched_paper_position")
    pq.write_table(pa.concat_tables([original, denied, missing]), gold)
    result = build_identity_evidence(snapshot, gold, tmp_path / "over-limit", max_unmatched_gold=0.34)
    assert result["excluded_blocks"] == {"a lovelace": ["absent_from_export"]}
    audit = result["audit"]["a lovelace"]
    assert audit["absent_from_export_rows"] == audit["join_error_rows"] == 1
    assert audit["gold_rows_for_block"] - audit["permission_filtered_gold_rows"] == 4
    allowed = build_identity_evidence(
        snapshot, gold, tmp_path / "allow-absence", max_unmatched_gold=0.34, max_absent_from_export=0.25
    )
    assert "a lovelace" in allowed["blocks"]
    assert not allowed["excluded_blocks"]


def test_evidence_append_refuses_a_new_block_without_a_gold_match(
    evidence_inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    from scripts.intake.build_identity_evidence import build_identity_evidence
    from scripts.intake.requests_to_datasets import convert_requests

    snapshot, gold = evidence_inputs
    evidence = tmp_path / "evidence"
    build_identity_evidence(snapshot, gold, evidence, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT)
    bundle = request_bundle(tmp_path / "append", "t pham", [("6", None)])
    convert_requests(
        [bundle],
        snapshot,
        tmp_path / "name_counts_index",
        allowed_papers=frozenset({*"123456", "999"}),
        abstract_allowed_papers=frozenset(),
    )
    before = (evidence / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="No gold rows matched.*'t pham'"):
        build_identity_evidence(snapshot, gold, evidence, append=True, max_unmatched_gold=1)
    assert (evidence / "manifest.json").read_bytes() == before


@pytest.mark.parametrize("check", ["load", "train", "subset"])
def test_frozen_trainer_requires_current_exclusions_and_complete_roles(
    check: str, evidence_inputs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.common import orcid_references
    from scripts.common.block_roles import load_block_roles
    from scripts.common.stage0_invariants import fit_pool_table
    from scripts.intake.assign_block_roles import freeze_identity_roles
    from scripts.intake.build_freeze_input import build_freeze_input
    from scripts.intake.build_identity_evidence import build_identity_evidence

    snapshot, gold = evidence_inputs
    evidence = tmp_path / "evidence" / "manifest.json"
    build_identity_evidence(snapshot, gold, evidence.parent, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT)
    source = tmp_path / "gold-blocks.parquet"
    pq.write_table(pa.table({"cluster_block_key": ["a lovelace", "g hopper"], "split": ["development"] * 2}), source)
    blocks = tmp_path / "blocks.parquet"
    build_freeze_input(evidence, source, blocks)
    path = tmp_path / "assignments.json"
    path.write_text(json.dumps(freeze_identity_roles(blocks, evidence, {"fit_pool": 2})), encoding="utf-8")
    roles = load_block_roles(path)
    manifest = {
        "tables": {"fit_pool": {"blocks": dict.fromkeys(roles.block_to_role, {})}},
        "block_role_assignments_sha256": roles.sha256,
    }
    fit_pool_table(manifest, roles)
    if check in {"load", "train"}:
        exclusions = orcid_references.EXCLUDED_ORCID_GROUPS | {HOLDOUT}
        monkeypatch.setattr(orcid_references, "EXCLUDED_ORCID_GROUPS", exclusions)
        with pytest.raises(ValueError, match="excluded ORCID groups"):
            if check == "load":
                load_block_roles(path)
            else:
                fit_pool_table(manifest, roles)
    else:
        subset = {"a lovelace": {}}
        with pytest.raises(ValueError, match="g hopper"):
            fit_pool_table(
                {**manifest, "tables": {"fit_pool": {"blocks": subset}}},
                roles,
            )


def test_gate_arrival_order_uses_inserted_and_production_components(
    evidence_inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    from datetime import UTC, datetime

    from scripts.common.identity_ledger import load_identity_evidence
    from scripts.intake.build_identity_evidence import build_identity_evidence
    from scripts.linker.replay import _arrival_requests, _production_seeds

    snapshot, gold = evidence_inputs
    output = tmp_path / "identity"
    build_identity_evidence(snapshot, gold, output, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT)
    mentions = load_identity_evidence(output / "manifest.json").read_block("a lovelace")
    arrivals = tmp_path / "arrivals.parquet"
    pq.write_table(
        pa.table(
            {
                "cluster_block_key": ["a lovelace"] * 5,
                "corpus_paper_id": [1, 2, 3, 4, 10],
                "position": [0] * 5,
                "inserted": [
                    datetime(2026, 10, 19),
                    datetime(2026, 11, 21),
                    datetime(2026, 11, 20),
                    None,
                    datetime(2026, 11, 22),
                ],
                "updated": [datetime(2026, 11, 23)] * 5,
                "clusterer": ["AltAdIncremental", "AltAdFullBlock", "AltAdIncremental", "AltAdIncremental", None],
            }
        ),
        arrivals,
    )
    queries, counts = _arrival_requests(
        arrivals, "a lovelace", mentions, mentions.keys() - {"1-0"}, datetime(2026, 10, 20, tzinfo=UTC), 1
    )
    assert queries == ["2-0"]
    assert counts["missing_inserted"] == counts["inserted_before_since"] == 1
    assert counts["clusterer_counts"] == {"AltAdFullBlock": 1}

    with pytest.raises(ValueError, match="No.*requests.*a lovelace"):
        _arrival_requests(arrivals, "a lovelace", mentions, {"1-0"}, datetime(2026, 10, 20, tzinfo=UTC), 1)
    floats = pq.read_table(arrivals)
    index = floats.schema.get_field_index("corpus_paper_id")
    pq.write_table(floats.set_column(index, "corpus_paper_id", floats.column(index).cast(pa.float64())), arrivals)
    with pytest.raises(ValueError, match="arrival.*key"):
        _arrival_requests(arrivals, "a lovelace", mentions, mentions.keys(), datetime(2026, 10, 20, tzinfo=UTC), 1)
    for invalid in ("502.0", "00503"):
        pq.write_table(floats.set_column(index, "corpus_paper_id", pa.array(["1", "2", "3", "4", invalid])), arrivals)
        with pytest.raises(ValueError, match="arrival.*key"):
            _arrival_requests(arrivals, "a lovelace", mentions, mentions.keys(), datetime(2026, 10, 20, tzinfo=UTC), 1)

    raw = tmp_path / "a_lovelace"
    seeds = raw / "cluster_seeds.arrow"
    table = pa.table(
        {
            "signature_id": ["1-0", "2-0", "3-0", "4-0"],
            "cluster_id": ["production a", "production a", "production b", "production a"],
        }
    )
    with pa.ipc.new_file(str(seeds), table.schema) as writer:
        writer.write_table(table)
    bundle = tmp_path / "incremental" / "a_lovelace.arrow.tar.gz"
    bundle.parent.mkdir()
    with tarfile.open(bundle, "w:gz") as archive:
        for member in (raw / "signatures.arrow", seeds):
            archive.add(member, arcname=member.name)
    assert _production_seeds(bundle, "a lovelace", mentions, queries) == {
        "1-0": "production a",
        "3-0": "production b",
        "4-0": "production a",
    }


def test_v14_inventory_includes_null_orcid_candidate_members(tmp_path: Path) -> None:
    from scripts.intake.build_v14_training_inventory import build_training_inventory
    from scripts.intake.requests_to_datasets import convert_requests

    export = request_bundle(
        tmp_path / "raw",
        "h wang",
        [("10", GOLD), ("20", None), ("30", None), ("40", None), ("50", None), ("193154881", None)],
    )
    index, _ = write_name_counts_index(tmp_path, ({}, {}, {}, {}))
    root = tmp_path / "linker"
    convert_requests(
        [export],
        root,
        Path(index),
        allowed_papers=frozenset({"10", "20", "30", "40", "50", "193154881"}),
        abstract_allowed_papers=frozenset(),
    )
    train = root / "train.parquet"
    pq.write_table(
        pa.table({"dataset": ["h_wang"], "query_signature_id": ["10-0"], "candidate_component_key": ["used"]}), train
    )
    members = root / "members.parquet"
    pq.write_table(
        pa.table(
            {
                "candidate_component_key": ["used", "used", "unused", "cal", "classic"],
                "signature_id": ["20-0", "30-0", "40-0", "193154881-0", "50-0"],
            }
        ),
        members,
    )
    tables = {"train_path": train.name}
    for key, components, groups in (
        ("classic_gate_source_path", ["classic"], ["classic-query"]),
        ("hwang_eval_path", ["cal", "unused"], ["cal-query", "test-query"]),
        ("s2and_eval_path", ["unused"], ["bench-query"]),
    ):
        tables[key] = f"{key}.parquet"
        pq.write_table(
            pa.table(
                {
                    "dataset": ["h_wang"] * len(components),
                    "query_signature_id": ["10-0"] * len(components),
                    "query_group_id": groups,
                    "candidate_component_key": components,
                }
            ),
            root / tables[key],
        )
    (root / "splits.csv").write_text(
        "query_group_id,base_group_id,source_key,split\n"
        "cal-query,cal,hwang_eval,calibration_check\n"
        "test-query,test,hwang_eval,test\n",
        encoding="utf-8",
    )
    (root / "bundle.json").write_text(
        json.dumps(
            {
                "bundle_name": "fixture",
                "expected_metrics": {},
                "models": {
                    "classic": {
                        **tables,
                        "stratified_eval_test_split": {"assignments_path": "splits.csv"},
                        "promoted_stratified_gate": {"calibration_splits": ["calibration_fit", "calibration_check"]},
                    }
                },
                "assets": {
                    "featureless_rows": {"files": tables},
                    "candidate_members": {"datasets": {"h_wang": members.name}},
                },
            }
        )
    )
    gold = tmp_path / "gold.parquet"
    pq.write_table(
        pa.table({"cluster_block_key": [" A_KHAN "], "corpus_paper_id": [99], "position": [0], "orcid": [DEPOSITED]}),
        gold,
    )
    output = tmp_path / "inventory.parquet"
    build_training_inventory(gold, [], output, linker_sources=[root])
    observed = {row["signature_id"]: row["orcid"] for row in pq.read_table(output).to_pylist()}
    assert observed == {"10-0": GOLD, "20-0": None, "30-0": None, "50-0": None, "193154881-0": None, "99-0": DEPOSITED}


def test_first_intake_failure_allows_a_narrower_retry(tmp_path: Path) -> None:
    from scripts.intake.requests_to_datasets import SNAPSHOT_BINDING, convert_requests

    bundle = request_bundle(tmp_path / "bundles", "a lovelace", [("1", None)])
    broken = request_bundle(tmp_path / "bundles", "g hopper", [("3", None)])
    index, _ = write_name_counts_index(tmp_path, ({}, {}, {}, {}))
    snapshot = tmp_path / "snapshot"
    with pytest.raises(ValueError, match="No signatures remain"):
        convert_requests(
            [bundle, broken],
            snapshot,
            Path(index),
            allowed_papers=frozenset({"1", "2"}),
            abstract_allowed_papers=frozenset(),
        )
    assert not (snapshot / SNAPSHOT_BINDING).exists()
    result = convert_requests(
        [bundle], snapshot, Path(index), allowed_papers=frozenset({"1"}), abstract_allowed_papers=frozenset()
    )
    assert set(result) == {"a_lovelace"}


def test_refreeze_can_declare_a_previously_unassigned_dev_test_block(
    evidence_inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    from scripts.intake.assign_block_roles import freeze_identity_roles
    from scripts.intake.build_freeze_input import build_freeze_input
    from scripts.intake.build_identity_evidence import build_identity_evidence

    snapshot, gold = evidence_inputs
    evidence = tmp_path / "evidence" / "manifest.json"
    build_identity_evidence(snapshot, gold, evidence.parent, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT)
    source = tmp_path / "gold-blocks.parquet"
    pq.write_table(
        pa.table({"cluster_block_key": ["a lovelace", "g hopper"], "split": ["development", "holdout"]}), source
    )
    blocks = tmp_path / "blocks.parquet"
    build_freeze_input(evidence, source, blocks)
    targets = {"final_test": 1}
    prior = freeze_identity_roles(blocks, evidence, targets)
    assert "a lovelace" in prior["unassigned"]
    path = tmp_path / "prior.json"
    path.write_text(json.dumps(prior), encoding="utf-8")
    refrozen = freeze_identity_roles(blocks, evidence, targets, prior_path=path, extra_pins={"a_lovelace": "dev_test"})
    assert refrozen["block_to_role"]["a lovelace"] == "dev_test"


def test_replace_freeze_binding_allocates_anew_only_for_the_bound_unsealed_freeze(
    evidence_inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    from scripts.common.block_roles import assignment_digest
    from scripts.common.identity_ledger import FREEZE_SHA256_FIELD, SNAPSHOT_BINDING, load_identity_evidence
    from scripts.intake.assign_block_roles import freeze_identity_roles
    from scripts.intake.assign_block_roles import main as assign_main
    from scripts.intake.build_freeze_input import build_freeze_input
    from scripts.intake.build_identity_evidence import build_identity_evidence

    snapshot, gold = evidence_inputs
    evidence = tmp_path / "evidence" / "manifest.json"
    build_identity_evidence(snapshot, gold, evidence.parent, max_unmatched_gold=FIXTURE_UNMATCHED_LIMIT)
    source = tmp_path / "gold-blocks.parquet"
    pq.write_table(
        pa.table({"cluster_block_key": ["a lovelace", "g hopper"], "split": ["development", "holdout"]}), source
    )
    blocks = tmp_path / "blocks.parquet"
    build_freeze_input(evidence, source, blocks)
    intake = load_identity_evidence(evidence).snapshot_root / SNAPSHOT_BINDING

    def freeze(name: str, role: str, *extra: str) -> Path:
        (tmp_path / f"{name}.json").write_text(json.dumps({role: 1}), encoding="utf-8")
        out = tmp_path / name
        assign_main(
            [
                "--blocks",
                str(blocks),
                "--identity-evidence",
                str(evidence),
                "--targets-json",
                str(tmp_path / f"{name}.json"),
            ]
            + ["--output-dir", str(out), *extra]
        )
        return out / "assignments.json"

    first = freeze("first", "fit_pool")
    with pytest.raises(ValueError, match="already has a freeze binding"):
        freeze("plain", "dev_test")
    unbound = tmp_path / "unbound.json"
    unbound.write_text(json.dumps({**json.loads(first.read_text(encoding="utf-8")), "seed": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="bound to this intake"):
        freeze("wrong", "dev_test", "--replace-freeze-binding", str(unbound))
    with pytest.raises(FileExistsError, match="new directory"):
        freeze("first", "dev_test", "--replace-freeze-binding", str(first))

    second = freeze("second", "dev_test", "--replace-freeze-binding", str(first))
    replaced = json.loads(second.read_text(encoding="utf-8"))
    assert replaced["roles"]["dev_test"] == ["a lovelace"]
    assert replaced["replaces_assignments_sha256"] == assignment_digest(first)
    assert json.loads(intake.read_text(encoding="utf-8"))[FREEZE_SHA256_FIELD] == assignment_digest(second)

    # Replacing a freeze that recorded a holdout exposure inventory requires the same inventory.
    exclusions = tmp_path / "exclusions.json"
    exclusions.write_text(
        json.dumps(
            {"sources": {"anchor_v1_dev_eval": {"blocks": ["a lovelace"], "orcids": []}}, "promotion_blocks": []}
        ),
        encoding="utf-8",
    )
    with_exclusions = freeze(
        "with_exclusions",
        "fit_pool",
        "--replace-freeze-binding",
        str(second),
        "--holdout-exclusions",
        str(exclusions),
    )
    assert "a lovelace" in json.loads(with_exclusions.read_text(encoding="utf-8"))["excluded_blocks"]
    with pytest.raises(ValueError, match="original holdout exposure inventory"):
        freeze("dropped_exclusions", "fit_pool", "--replace-freeze-binding", str(with_exclusions))
    kept_exclusions = freeze(
        "kept_exclusions",
        "fit_pool",
        "--replace-freeze-binding",
        str(with_exclusions),
        "--holdout-exclusions",
        str(exclusions),
    )
    assert "a lovelace" in json.loads(kept_exclusions.read_text(encoding="utf-8"))["excluded_blocks"]

    # A freeze that has sealed final_test blocks stays bound; only a re-ingest replaces it.
    intake.write_text(
        json.dumps({**json.loads(intake.read_text(encoding="utf-8")), FREEZE_SHA256_FIELD: assignment_digest(second)})
    )
    sealed = tmp_path / "sealed.json"
    sealed.write_text(json.dumps(freeze_identity_roles(blocks, evidence, {"final_test": 1}, prior_path=second)))
    intake.write_text(
        json.dumps({**json.loads(intake.read_text(encoding="utf-8")), FREEZE_SHA256_FIELD: assignment_digest(sealed)})
    )
    with pytest.raises(ValueError, match="sealed final_test"):
        freeze("third", "dev_test", "--replace-freeze-binding", str(sealed))
