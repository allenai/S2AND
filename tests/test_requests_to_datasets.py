import tarfile
from pathlib import Path

import pyarrow as pa
import pytest

from s2and._sha256 import sha256_file
from s2and.arrow_inputs import RAW_PLANNER_ARROW_MAX_RECORD_BATCH_ROWS, ArrowDataset, read_arrow_collection_root
from s2and.arrow_tables import write_name_counts_index
from s2and.incremental_linking.feature_block import write_arrow_ipc_table
from scripts.common.email_redaction import hash_feature_email
from tests.helpers import write_minimal_arrow_prediction_bundle

pytestmark = pytest.mark.tooling


def test_intake_publishes_and_resumes_snapshot(tmp_path: Path) -> None:
    from scripts.intake.requests_to_datasets import convert_requests

    source = tmp_path / "source"
    write_minimal_arrow_prediction_bundle(source, include_specter=True)
    signature_path = source / "signatures.arrow"
    table = pa.ipc.open_file(str(signature_path)).read_all()
    table = table.append_column("author_email", pa.array(["ada@example.org"] * table.num_rows))
    table = table.set_column(
        table.schema.get_field_index("author_affiliations"),
        "author_affiliations",
        pa.array([["Write to ada@example.org or review@डाक.भारत"]] * table.num_rows),
    )
    write_arrow_ipc_table(table, signature_path)
    paper_path = source / "papers.arrow"
    papers = pa.ipc.open_file(str(paper_path)).read_all().append_column("abstract", pa.array(["Private text"]))
    papers = pa.concat_tables(
        [
            papers,
            pa.table(
                {
                    "paper_id": ["p1"],
                    "title": ["Restricted"],
                    "venue": [""],
                    "journal_name": [""],
                    "abstract": ["Hidden"],
                }
            ),
        ]
    )
    write_arrow_ipc_table(papers, paper_path)
    bundle = tmp_path / "a_lovelace.arrow.tar.gz"
    with tarfile.open(bundle, "w:gz") as archive:
        for path in source.glob("*.arrow"):
            archive.add(path, arcname=path.name)
        archive.add(source / "manifest.json", arcname="../unrelated")
    index, _ = write_name_counts_index(tmp_path, ({}, {}, {}, {}))
    root = tmp_path / "snapshot"
    permissions = {"allowed_papers": frozenset({"p0"}), "abstract_allowed_papers": frozenset()}
    with pytest.raises(ValueError, match="No signatures.*a_lovelace"):
        convert_requests([bundle], tmp_path / "empty", Path(index), **{**permissions, "allowed_papers": frozenset()})
    result = convert_requests([bundle], root, Path(index), **permissions)
    assert result["a_lovelace"]["source_bundle_sha256"] == sha256_file(bundle)
    datasets, _, _ = read_arrow_collection_root(root / "manifest.json")
    dataset = datasets["a_lovelace"].parent
    assert dataset == root / "datasets" / "a_lovelace"
    with ArrowDataset.open(dataset, require_specter=True, require_name_counts_index=True):
        pass
    assert not any(root.rglob("unrelated"))
    signatures = pa.ipc.open_file(str(dataset / "signatures.arrow")).read_all()
    assert signatures["author_email"][0].as_py() == hash_feature_email("ada@example.org")
    assert signatures["author_affiliations"][0].as_py() == ["Write to [***] or [***]"]
    papers = pa.ipc.open_file(str(dataset / "papers.arrow")).read_all()
    assert papers["paper_id"].to_pylist() == ["p0"]
    assert papers["abstract"].to_pylist() == ["Has Abstract"]
    from s2and.text import detect_language

    title = papers["title"][0].as_py()
    assert papers["predicted_language"][0].as_py() == detect_language(title).predicted_language
    assert convert_requests([bundle], root, Path(index), **permissions)["a_lovelace"]["reused"]
    with pytest.raises(ValueError, match="superset"):
        convert_requests([bundle], root, Path(index), **{**permissions, "allowed_papers": frozenset()})
    (dataset / "papers.arrow").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="papers"):
        convert_requests([bundle], root, Path(index), **permissions)


def test_intake_rebatches_large_request_before_building_lookup_indexes(tmp_path: Path) -> None:
    from scripts.intake.requests_to_datasets import convert_requests
    from tests.helpers import request_bundle

    limit = RAW_PLANNER_ARROW_MAX_RECORD_BATCH_ROWS["specter"]
    papers = [str(i) for i in range(limit + 1)]
    bundle = request_bundle(tmp_path / "exports", "a ross", [(p, None) for p in papers])
    index, _ = write_name_counts_index(tmp_path, ({}, {}, {}, {}))
    root = tmp_path / "snapshot"
    convert_requests([bundle], root, Path(index), allowed_papers=frozenset(papers), abstract_allowed_papers=frozenset())
    with pa.ipc.open_file(root / "datasets" / "a_ross" / "specter.arrow") as reader:
        assert reader.read_all()["paper_id"].to_pylist() == papers
        assert all(reader.get_batch(i).num_rows <= limit for i in range(reader.num_record_batches))


def test_failed_intake_append_preserves_prior_permissions(tmp_path: Path) -> None:
    from scripts.intake.requests_to_datasets import SNAPSHOT_BINDING, convert_requests
    from tests.helpers import request_bundle

    exports = tmp_path / "exports"
    prior = request_bundle(exports, "a lovelace", [("1", None)])
    valid = request_bundle(exports, "b ross", [("2", None)])
    wrong = request_bundle(exports, "g hopper", [("3", None)])
    invalid = wrong.with_name("z_turing.arrow.tar.gz")
    wrong.rename(invalid)
    index, _ = write_name_counts_index(tmp_path, ({}, {}, {}, {}))
    root = tmp_path / "snapshot"
    permissions = {"allowed_papers": frozenset({"1"}), "abstract_allowed_papers": frozenset()}
    convert_requests([prior], root, Path(index), **permissions)
    before = (root / SNAPSHOT_BINDING).read_bytes()
    expanded = {**permissions, "allowed_papers": frozenset({"1", "2", "3"})}
    with pytest.raises(ValueError, match="author_block"):
        convert_requests([valid, invalid], root, Path(index), **expanded)
    assert (root / SNAPSHOT_BINDING).read_bytes() == before
    assert not (root / "datasets" / "b_ross").exists()
    assert convert_requests([prior], root, Path(index), **permissions)["a_lovelace"]["reused"]


def test_request_intake_fills_only_missing_languages() -> None:
    from s2and.text import detect_language
    from scripts.common.arrow_conversion_helpers import fill_missing_paper_languages

    title = "A study of protein folding in yeast cells"
    bare = pa.RecordBatch.from_pydict({"paper_id": ["p0"], "title": [title]})
    filled = fill_missing_paper_languages(bare).to_pylist()[0]
    detected = detect_language(title)
    assert (filled["predicted_language"], filled["is_reliable"], filled["language_reliability"]) == (
        detected.predicted_language,
        detected.is_reliable,
        detected.language_reliability,
    )
    supplied = pa.RecordBatch.from_pydict(
        {
            "paper_id": ["p0"],
            "title": [title],
            "predicted_language": ["de"],
            "is_reliable": [True],
            "language_reliability": [0.5],
        }
    )
    assert fill_missing_paper_languages(supplied).to_pylist() == supplied.to_pylist()
