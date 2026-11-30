from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

import scripts.intake.convert_to_arrow as convert_module
from s2and.arrow_inputs import ARROW_COLLECTION_KIND, ARROW_DATASET_KIND, ArrowDataset
from s2and.consts import PUBLIC_DATA_FORMAT_VERSION
from scripts.intake.convert_to_arrow import convert_service_json_to_arrow

pytestmark = pytest.mark.tooling


def test_source_json_replacement_uses_lf(tmp_path: Path) -> None:
    path = tmp_path / "source.json"
    path.write_bytes(b"old\r\n")
    convert_module._write_json(path, {"z": 0, "a": "é"})
    actual = path.read_bytes()
    assert b"\r" not in actual
    assert actual == b'{\n  "a": "\\u00e9",\n  "z": 0\n}\n'


def _read_table(path: str) -> pa.Table:
    with pa.memory_map(path, "r") as source:
        return pa.ipc.open_file(source).read_all()


def _manifest_path(manifest: Mapping[str, Any], dataset_dir: Path, key: str) -> Path:
    path = Path(str(manifest["paths"][key]))
    if path.is_absolute():
        return path
    return dataset_dir / path


def _minimal_service_payload(signature_id: str = "s1", paper_id: int = 1) -> dict[str, Any]:
    return {
        "signatures": [
            {
                "signature_id": signature_id,
                "paper_id": paper_id,
                "author_info": {
                    "position": 0,
                    "block": "a smith",
                    "first": "Alice",
                    "middle": None,
                    "last": "Smith",
                    "suffix": None,
                    "email": None,
                    "affiliations": [],
                    "source_ids": [],
                },
            }
        ],
        "papers": [
            {
                "paper_id": paper_id,
                "title": "One",
                "abstract": "",
                "journal_name": "",
                "venue": "",
                "year": 2020,
                "authors": [{"position": 0, "author_name": "Alice Smith"}],
            }
        ],
        "cluster_seeds": {},
        "altered_cluster_signatures": [],
    }


def _convert_service_payload(
    tmp_path: Path,
    payload: dict[str, Any],
    *,
    dataset_name: str = "service_payload",
    overwrite: bool = True,
    copy_source_json: bool = False,
) -> tuple[dict[str, Any], Path]:
    input_json = tmp_path / "service_payload.json"
    input_json.write_text(json.dumps(payload), encoding="utf-8")
    manifest = convert_service_json_to_arrow(
        input_json=input_json,
        output_root=tmp_path / "arrow",
        dataset_name=dataset_name,
        name_counts_index_root=tmp_path,
        n_jobs=1,
        overwrite=overwrite,
        skip_name_counts_index=True,
        copy_source_json=copy_source_json,
    )
    return manifest, tmp_path / "arrow" / dataset_name


def test_convert_service_json_to_arrow_rejects_altered_without_seed(tmp_path: Path) -> None:
    payload = _minimal_service_payload()
    payload["altered_cluster_signatures"] = ["s1"]

    with pytest.raises(ValueError, match="Altered cluster signature s1 not in cluster_seeds_require"):
        _convert_service_payload(tmp_path, payload)


@pytest.mark.parametrize(
    ("cluster_seeds", "profile_exclusions"),
    [
        ({"s1": {"s2": "require", "q": "disallow"}}, [["s1", "q"]]),
        ({"require": {"c0": ["s1", "s2"]}, "disallow": [["q", "s1"]]}, {"s1": ["q"]}),
    ],
    ids=["pairwise-seeds", "service-seeds"],
)
def test_convert_service_json_to_arrow_preserves_seed_and_altered_tables(
    tmp_path: Path, cluster_seeds: dict[str, Any], profile_exclusions: Any
) -> None:
    payload = _minimal_service_payload()
    first_signature = payload["signatures"][0]
    first_paper = payload["papers"][0]
    first_paper["abstract"] = "Has Abstract"
    first_paper["authors"] = [{"position": 0, "author_name": "24"}]
    payload["signatures"] = [
        first_signature,
        {**first_signature, "signature_id": "s2", "paper_id": 2},
        {
            **first_signature,
            "signature_id": "q",
            "paper_id": 3,
            "author_info": {**first_signature["author_info"], "first": "Alex"},
        },
    ]
    payload["papers"] = [
        first_paper,
        {**first_paper, "paper_id": 2, "title": "Two", "year": 2021},
        {
            **first_paper,
            "paper_id": 3,
            "title": "Three",
            "abstract": "",
            "year": 2022,
            "authors": [{"position": 0, "author_name": "Alex Smith"}],
        },
    ]
    payload["paper_embeddings"] = None
    payload["specter_embeddings"] = {"1": [0.1, 0.2], "2": [0.2, 0.3]}
    payload["cluster_seeds"] = cluster_seeds
    payload["profile_exclusions"] = profile_exclusions
    payload["altered_cluster_signatures"] = ["s1"]

    manifest, dataset_dir = _convert_service_payload(tmp_path, payload)

    assert manifest["signature_count"] == 3
    assert manifest["paper_count"] == 3

    persisted_manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    assert persisted_manifest["kind"] == ARROW_DATASET_KIND
    assert persisted_manifest["format_version"] == PUBLIC_DATA_FORMAT_VERSION
    cluster_seed_rows = _read_table(str(_manifest_path(manifest, dataset_dir, "cluster_seeds"))).to_pydict()
    assert cluster_seed_rows == {"signature_id": ["s1", "s2"], "cluster_id": ["0", "0"]}
    cluster_seed_disallow_rows = _read_table(
        str(_manifest_path(manifest, dataset_dir, "cluster_seed_disallows"))
    ).to_pydict()
    assert cluster_seed_disallow_rows == {"signature_id_1": ["q"], "signature_id_2": ["s1"]}
    altered_path = _manifest_path(manifest, dataset_dir, "altered_cluster_signatures")
    assert altered_path.name == "altered_cluster_signatures.arrow"
    assert _read_table(str(altered_path)).to_pydict() == {"signature_id": ["s1"]}

    assert _read_table(str(_manifest_path(manifest, dataset_dir, "signatures"))).num_rows == 3
    assert _read_table(str(_manifest_path(manifest, dataset_dir, "papers"))).num_rows == 3
    paper_authors = _read_table(str(_manifest_path(manifest, dataset_dir, "paper_authors")))
    assert paper_authors.num_rows == 3
    # Raw intake: the author name is written as the source holds it.
    assert {"paper_id": "1", "position": 0, "author_name": "24"} in paper_authors.to_pylist()
    assert _read_table(str(_manifest_path(manifest, dataset_dir, "specter"))).num_rows == 2
    assert manifest["validation"]["missing_specter_paper_count"] == 1
    assert manifest["validation"]["missing_specter_paper_examples"] == ["3"]
    rows = _read_table(str(_manifest_path(manifest, dataset_dir, "profile_exclusions"))).to_pydict()
    assert rows == {"anchor_signature_id": ["s1"], "excluded_signature_id": ["q"]}
    assert manifest["validation"]["profile_exclusion_count"] == 1
    assert Path(manifest["paths"]["signatures_batch_index"]).name == "signatures.signatures_batch_index.bin"
    assert _manifest_path(manifest, dataset_dir, "papers_batch_index").exists()
    assert "signatures_json" not in manifest["paths"]
    assert "papers_json" not in manifest["paths"]
    assert "cluster_seeds_json" not in manifest["paths"]
    assert not (_manifest_path(manifest, dataset_dir, "signatures").parent / "signatures.json").exists()


def _three_signature_payload() -> dict[str, Any]:
    payload = _minimal_service_payload()
    first_signature = payload["signatures"][0]
    first_paper = payload["papers"][0]
    payload["signatures"] = [
        first_signature,
        {**first_signature, "signature_id": "s2", "paper_id": 2},
        {**first_signature, "signature_id": "q", "paper_id": 3},
    ]
    payload["papers"] = [first_paper, {**first_paper, "paper_id": 2}, {**first_paper, "paper_id": 3}]
    payload["cluster_seeds"] = {"s1": {"s2": "require"}}
    return payload


@pytest.mark.parametrize(
    ("profile_exclusions", "message"),
    [([["s1", "missing"]], "unknown signature ids"), ([["s1", "s2"]], "contradicts a placement")],
)
def test_convert_service_json_to_arrow_rejects_bad_profile_exclusions(
    tmp_path: Path, profile_exclusions: Any, message: str
) -> None:
    payload = _three_signature_payload()
    payload["profile_exclusions"] = profile_exclusions

    with pytest.raises(ValueError, match=message):
        _convert_service_payload(tmp_path, payload)


def test_convert_service_json_to_arrow_emits_empty_specter_for_empty_embeddings(tmp_path: Path) -> None:
    payload = _minimal_service_payload("s1", 1)
    payload["paper_embeddings"] = {}

    manifest, dataset_dir = _convert_service_payload(tmp_path, payload)
    resolved_paths = {key: str(_manifest_path(manifest, dataset_dir, key)) for key in manifest["paths"]}

    specter = _read_table(resolved_paths["specter"])
    embedding_type = specter.schema.field("embedding").type
    assert specter.num_rows == 0
    assert pa.types.is_fixed_size_list(embedding_type)
    assert embedding_type.list_size == 1
    assert manifest["validation"]["specter_count"] == 0
    assert manifest["validation"]["missing_specter_paper_count"] == 1
    assert "specter_batch_index" in resolved_paths
    assert "profile_exclusions" not in resolved_paths
    assert not (dataset_dir / "profile_exclusions.arrow").exists()
    with ArrowDataset.open(dataset_dir, require_specter=True):
        pass


def test_root_manifest_upsert_uses_bounded_shared_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_path = tmp_path / "manifest.json.lock"
    observed: dict[str, object] = {}

    class FailingLock:
        def __enter__(self) -> None:
            raise TimeoutError("simulated contention")

        def __exit__(self, *_args: object) -> None:
            return None

    def failing_lock(path: Path, *, timeout_seconds: float) -> FailingLock:
        observed["path"] = path
        observed["timeout_seconds"] = timeout_seconds
        return FailingLock()

    monkeypatch.setattr(convert_module, "exclusive_file_lock", failing_lock)

    with pytest.raises(TimeoutError, match="simulated contention"):
        convert_module._upsert_root_manifest(
            tmp_path,
            dataset_name="tiny",
            dataset_dir=tmp_path / "tiny",
        )

    assert observed == {
        "path": lock_path,
        "timeout_seconds": convert_module._ROOT_MANIFEST_LOCK_TIMEOUT_SECONDS,
    }


def test_convert_service_json_to_arrow_rejects_ambiguous_service_shaped_cluster_seeds(tmp_path: Path) -> None:
    payload = _minimal_service_payload()
    payload["cluster_seeds"] = {"require": {"c0": ["s1"]}, "disallow": [], "unexpected": []}

    with pytest.raises(ValueError, match="unsupported keys"):
        _convert_service_payload(tmp_path, payload)


def test_convert_service_json_to_arrow_rejects_duplicate_list_ids(tmp_path: Path) -> None:
    payload = {"signatures": [{"signature_id": "s1"}, {"signature_id": "s1"}], "papers": []}
    with pytest.raises(ValueError, match="duplicate signature_id"):
        _convert_service_payload(tmp_path, payload, overwrite=False)


def test_service_json_cli_converts_and_reports_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "request.json"
    input_path.write_text(json.dumps(_minimal_service_payload()), encoding="utf-8")
    output_root = tmp_path / "arrow"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_to_arrow.py",
            "service-json",
            "--input-json",
            str(input_path),
            "--output-root",
            str(output_root),
            "--n-jobs",
            "1",
            "--skip-name-counts-index",
            "--copy-source-json",
        ],
    )

    try:
        convert_module.main()
    except SystemExit as exc:
        pytest.fail(f"service-json CLI exited with {exc.code!r}")
    report = json.loads(capsys.readouterr().out)
    assert report["dataset"] == "request"
    assert report["signature_count"] == report["paper_count"] == 1
    assert (output_root / "manifest.json").is_file()
    dataset_dir = output_root / "request"
    with ArrowDataset.open(dataset_dir):
        pass
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    for key in ("signatures_json", "papers_json", "cluster_seeds_json"):
        assert _manifest_path(manifest, dataset_dir, key).is_file()


def test_service_conversion_checks_index_before_loading_input(tmp_path: Path) -> None:
    from s2and.arrow_inputs import MissingArrowArtifactError

    output_root = tmp_path / "arrow"
    with pytest.raises(MissingArrowArtifactError, match="name_counts_index"):
        convert_service_json_to_arrow(
            input_json=tmp_path / "does-not-exist.json",
            output_root=output_root,
            dataset_name="request",
            n_jobs=1,
            overwrite=False,
            skip_name_counts_index=False,
        )
    assert not output_root.exists()


def test_convert_service_json_to_arrow_overwrite_preserves_other_root_manifest_entries(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "arrow"
    output_root.mkdir()
    existing_dataset_dir = output_root / "existing_dataset"
    existing_dataset_dir.mkdir()
    (existing_dataset_dir / "manifest.json").write_text(
        json.dumps({"dataset": "existing_dataset", "paths": {}}),
        encoding="utf-8",
    )
    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "kind": ARROW_COLLECTION_KIND,
                "format_version": PUBLIC_DATA_FORMAT_VERSION,
                "dataset_manifests": {
                    "existing_dataset": {
                        "path": "existing_dataset/manifest.json",
                        "sha256": hashlib.sha256((existing_dataset_dir / "manifest.json").read_bytes()).hexdigest(),
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    new_dataset = output_root / "new_dataset"
    new_dataset.mkdir()
    stale = new_dataset / "signatures.arrow"
    stale.write_bytes(b"stale")
    with pytest.raises(FileExistsError, match="overwrite"):
        _convert_service_payload(tmp_path, _minimal_service_payload(), dataset_name="new_dataset", overwrite=False)
    assert stale.read_bytes() == b"stale"
    _convert_service_payload(tmp_path, _minimal_service_payload(), dataset_name="new_dataset", overwrite=True)
    with ArrowDataset.open(new_dataset):
        pass

    root_manifest = json.loads((output_root / "manifest.json").read_text(encoding="utf-8"))
    assert set(root_manifest) == {"kind", "format_version", "dataset_manifests"}
    assert root_manifest["kind"] == ARROW_COLLECTION_KIND
    assert root_manifest["format_version"] == PUBLIC_DATA_FORMAT_VERSION
    assert set(root_manifest["dataset_manifests"]) == {"existing_dataset", "new_dataset"}
    for binding in root_manifest["dataset_manifests"].values():
        assert set(binding) == {"path", "sha256"}
        assert len(binding["sha256"]) == 64


@pytest.mark.parametrize(
    ("binding", "message"),
    [
        ({"path": "existing/manifest.json", "sha256": "0" * 64}, "manifest does not exist"),
        ({"path": "existing/manifest.json"}, "path and sha256"),
    ],
    ids=["missing-manifest", "missing-checksum"],
)
def test_convert_service_json_to_arrow_rejects_invalid_root_before_writing_dataset(
    tmp_path: Path, binding: dict[str, str], message: str
) -> None:
    output_root = tmp_path / "arrow"
    output_root.mkdir()
    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "kind": ARROW_COLLECTION_KIND,
                "format_version": PUBLIC_DATA_FORMAT_VERSION,
                "dataset_manifests": {"existing": binding},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=rf"dataset_manifests\.existing.*{message}"):
        _convert_service_payload(tmp_path, _minimal_service_payload(), dataset_name="new_dataset")

    assert not (output_root / "new_dataset").exists()


@pytest.mark.parametrize(
    "payload",
    [
        {7: [1.0, 0.0], "7": [0.0, 1.0]},
        ([[1.0, 0.0], [0.0, 1.0]], [7, "7"]),
    ],
)
def test_specter_keys_that_collide_as_strings_are_rejected(payload: Any) -> None:
    with pytest.raises(ValueError, match="collide after string normalization"):
        convert_module._specter_mapping(payload)
