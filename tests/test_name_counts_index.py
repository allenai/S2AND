"""Name-count index publication, native loading, and bounded writer contracts."""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import weakref
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from s2and import arrow_tables
from s2and.arrow_inputs import MissingArrowArtifactError, require_name_counts_index_artifact
from s2and.incremental_linking.feature_block_arrow import write_name_counts_index
from s2and.name_counts_index import NameCountsIndex
from s2and.runtime import load_s2and_rust_extension
from tests.helpers import tiny_name_counts_tuple


@pytest.fixture(scope="module")
def write_index(tmp_path_factory: pytest.TempPathFactory) -> Callable[[Path], Path]:
    """Return a writer that copies one tiny index, so each case gets its own mutable index."""

    # The index writer is slow relative to a copy, and these tests read or corrupt only the published files.
    template_path, _metrics = write_name_counts_index(tmp_path_factory.mktemp("name_counts"), tiny_name_counts_tuple())
    template = Path(template_path)

    def write(root: Path) -> Path:
        target = root / "name_counts_index"
        shutil.copytree(template, target)
        return target

    return write


def test_open_cache_retains_only_four_paths(tmp_path: Path, write_index: Callable[[Path], Path]) -> None:
    references: list[weakref.ReferenceType[NameCountsIndex]] = []
    for index in range(5):
        path = write_index(tmp_path / str(index))
        opened = NameCountsIndex.open(path)
        assert NameCountsIndex.open(path) is opened
        references.append(weakref.ref(opened))
    del opened
    gc.collect()

    assert references[0]() is None
    assert all(reference() is not None for reference in references[1:])


def _read_manifest(index_dir: Path) -> dict[str, Any]:
    return json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))


def _write_manifest(index_dir: Path, manifest: dict[str, Any]) -> None:
    (index_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_native_manifest_validation_rejects_structural_identity_and_material_corruption(
    tmp_path: Path, write_index: Callable[[Path], Path]
) -> None:
    index_dir = write_index(tmp_path / "missing-format")
    manifest = _read_manifest(index_dir)
    del manifest["format_version"]
    _write_manifest(index_dir, manifest)
    with pytest.raises(MissingArrowArtifactError, match="format_version"):
        require_name_counts_index_artifact(
            index_dir, context="test Arrow boundary", producer_hint="write a complete test index"
        )

    index_dir = write_index(tmp_path / "wrong-byte-count")
    manifest = _read_manifest(index_dir)
    manifest["files"]["first"]["byte_count"] += 1
    _write_manifest(index_dir, manifest)
    with pytest.raises(ValueError, match="byte_count"):
        NameCountsIndex.open(index_dir)

    index_dir = write_index(tmp_path / "format-before-payload")
    manifest = _read_manifest(index_dir)
    manifest["format_version"] = 2
    _write_manifest(index_dir, manifest)
    (index_dir / "first.bin").unlink()
    with pytest.raises(ValueError, match="format_version"):
        NameCountsIndex.open(index_dir)


def test_fast_open_checks_layout_and_verify_checks_contents(
    tmp_path: Path, write_index: Callable[[Path], Path]
) -> None:
    corrupt = write_index(tmp_path / "corrupt-name")
    first = corrupt / "first.bin"
    payload = bytearray(first.read_bytes())
    payload[-1] ^= 0x01
    first.write_bytes(bytes(payload))

    opened = NameCountsIndex.open(corrupt)
    with pytest.raises(ValueError, match="SHA-256"):
        opened.verify()
    with pytest.raises(ValueError, match="SHA-256"):
        NameCountsIndex.open(corrupt, verify=True)
    with pytest.raises(ValueError, match="SHA-256"):
        load_s2and_rust_extension().NameCountsIndex.open(str(corrupt), verify=True)
    with pytest.raises(MissingArrowArtifactError, match="SHA-256"):
        require_name_counts_index_artifact(corrupt, context="publication check", producer_hint="rebuild", verify=True)

    bad_header = write_index(tmp_path / "corrupt-header")
    header = bytearray((bad_header / "last.bin").read_bytes())
    header[0:8] = b"NOTANIDX"
    (bad_header / "last.bin").write_bytes(bytes(header))
    with pytest.raises(ValueError, match="magic"):
        NameCountsIndex.open(bad_header)

    valid = NameCountsIndex.open(write_index(tmp_path / "valid"), verify=True)
    assert valid.verify() is None

    index_dir = Path(valid.path)

    python_index = valid
    rust_index = load_s2and_rust_extension().NameCountsIndex.open(str(index_dir))
    manifest_sha256 = hashlib.sha256((index_dir / "manifest.json").read_bytes()).hexdigest()

    assert python_index.manifest_sha256 == manifest_sha256
    assert rust_index.name_counts_manifest_sha256 == manifest_sha256
    assert Path(python_index.path) == index_dir.resolve()


class _DuplicateNameMapping(Mapping[str, float]):
    """Deliberately violate Mapping uniqueness to exercise streaming validation."""

    def __getitem__(self, key: str) -> float:
        if key != "ada":
            raise KeyError(key)
        return 2.0

    def __iter__(self) -> Iterator[str]:
        return iter(("ada", "ada"))

    def __len__(self) -> int:
        return 2


def _read_index(path: Path) -> dict[str, float]:
    header_struct = arrow_tables._NAME_COUNTS_INDEX_HEADER_STRUCT
    record_struct = arrow_tables._NAME_COUNTS_INDEX_RECORD_STRUCT
    payload = path.read_bytes()
    magic, record_count, blob_offset, blob_size = header_struct.unpack_from(payload)
    assert magic == arrow_tables._NAME_COUNTS_INDEX_MAGIC
    blob = payload[blob_offset : blob_offset + blob_size]
    observed: dict[str, float] = {}
    for index in range(record_count):
        offset = header_struct.size + index * record_struct.size
        _hash_1, _hash_2, name_offset, name_length, reserved, count = record_struct.unpack_from(payload, offset)
        assert reserved == 0
        observed[blob[name_offset : name_offset + name_length].decode("utf-8")] = count
    return observed


def test_bounded_sort_runs_preserve_exact_binary_lookup_values(tmp_path: Path) -> None:
    names = ("ada", "bea", "cy", "dee", "eve", "fay", "gia", "hal", "ian", "jay", "kim")
    mapping = {name: float(index + 2) for index, name in enumerate(names)}
    output_path = tmp_path / "first.bin"
    metrics = arrow_tables._write_name_count_index_file(
        output_path,
        "first",
        mapping,
        max_records_in_memory=3,
    )

    assert _read_index(output_path) == mapping
    assert metrics["sort_run_count"] == 4
    assert metrics["peak_buffered_records"] == 3
    assert metrics["record_count"] == len(mapping)
    assert metrics["temporary_byte_count"] > metrics["byte_count"]
    assert list(tmp_path.glob(".first.bin.*")) == []


def test_writer_rejects_duplicate_nonstring_and_invalid_count_entries(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate UTF-8 name 'ada'"):
        arrow_tables.write_name_counts_index(
            tmp_path,
            (_DuplicateNameMapping(), {}, {}, {}),
        )

    with pytest.raises(TypeError, match="name-count first keys must be strings"):
        arrow_tables.write_name_counts_index(
            tmp_path,
            ({1: 2.0, "1": 3.0}, {}, {}, {}),
        )
    with pytest.raises(ValueError, match="finite positive number"):
        arrow_tables.write_name_counts_index(tmp_path, ({"ada": float("nan")}, {}, {}, {}))
    assert not (tmp_path / "name_counts_index").exists()


@pytest.mark.parametrize(
    ("kind", "name"),
    (
        ("first", "Ada"),
        ("first_last", "adasmith"),
        ("last_first_initial", "smith ad"),
    ),
    ids=(
        "first-uppercase",
        "first-last-unseparated",
        "last-first-initial-long",
    ),
)
def test_writer_rejects_noncanonical_name_count_keys(tmp_path: Path, kind: str, name: str) -> None:
    mappings = {"first": {}, "last": {}, "first_last": {}, "last_first_initial": {}}
    mappings[kind] = {name: 2.0}

    with pytest.raises(ValueError) as exc_info:
        arrow_tables.write_name_counts_index(
            tmp_path,
            (mappings["first"], mappings["last"], mappings["first_last"], mappings["last_first_initial"]),
        )
    assert f"name-count {kind} key" in str(exc_info.value)
    assert "canonical_v2" in str(exc_info.value)


def test_name_count_key_contract_accepts_producible_canonical_keys() -> None:
    cases = (
        ("first-single-token", "first", "ada"),
        ("first-multiple-token", "first", "a b"),
        ("last-particle", "last", "van der berg"),
        ("first-last", "first_last", "ada smith"),
        ("first-multiple-last", "first_last", "a b smith"),
        ("first-last-particle", "first_last", "ada van der berg"),
        ("last-particle-initial", "last_first_initial", "van der berg a"),
    )
    for case_id, kind, name in cases:
        assert arrow_tables._validated_name_count_entry(kind, name, 2.0) == (name, 2.0), case_id


def test_fresh_writer_validates_each_name_count_entry_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mappings = ({"ada": 2.0, "grace": 3.0}, {"smith": 4.0}, {"ada smith": 2.0}, {"smith a": 2.0})
    validation_calls = 0
    original_validator = arrow_tables._validated_name_count_entry

    def counted_validator(kind: str, raw_name: object, raw_count: object) -> tuple[str, float]:
        nonlocal validation_calls
        validation_calls += 1
        return original_validator(kind, raw_name, raw_count)

    monkeypatch.setattr(arrow_tables, "_validated_name_count_entry", counted_validator)

    arrow_tables.write_name_counts_index(
        tmp_path,
        mappings,
    )

    assert validation_calls == sum(len(mapping) for mapping in mappings)


def test_identical_counts_produce_byte_identical_flat_indexes(
    tmp_path: Path,
) -> None:
    mappings = (
        {"ada": 2.0, "grace": 3},
        {"lovelace": 4.0, "hopper": 5},
        {"ada lovelace": 2.0, "grace hopper": 3},
        {"lovelace a": 2.0, "hopper g": 3},
    )
    first, last, first_last, last_first_initial = (dict(reversed(tuple(mapping.items()))) for mapping in mappings)
    reversed_mappings = (first, last, first_last, last_first_initial)
    outputs = [
        arrow_tables.write_name_counts_index(tmp_path / label, values)
        for label, values in (("first", mappings), ("second", reversed_mappings))
    ]
    indexes = [Path(index_path) for index_path, _metrics in outputs]
    for _index_path, metrics in outputs:
        assert "reused" not in metrics
        assert metrics["row_count"] == 8
        assert metrics["first_count"] == 2
    kinds = ("first", "last", "first_last", "last_first_initial")
    expected_files = {"manifest.json", *(f"{kind}.bin" for kind in kinds)}

    assert all({path.name for path in index.iterdir()} == expected_files for index in indexes)
    manifests = [(index / "manifest.json").read_bytes() for index in indexes]
    assert manifests[0] == manifests[1]
    manifest = json.loads(manifests[0])
    assert manifest["kind"] == "s2and_name_counts"
    assert manifest["format_version"] == 1
    assert all(set(entry) == {"byte_count", "sha256"} for entry in manifest["files"].values())


def test_reused_kind_hash_seed_preserves_binary_index_hashes() -> None:
    for case_id, kind, name in (
        ("first-ascii", "first", "ada"),
        ("last-unicode", "last", "李"),
        ("first-last-spaces", "first_last", "anne marie o connor"),
    ):
        name_bytes = name.encode("utf-8")
        expected = arrow_tables._fnv64_bytes(
            arrow_tables._NAME_COUNTS_INDEX_HASH_DOMAIN + kind.encode("utf-8") + b"\x00" + name_bytes
        )

        # The writer hashes each name from the kind's seed instead of the full prefix.
        seed = arrow_tables._name_counts_index_kind_hash_seed(kind)
        assert arrow_tables._fnv64_update(seed, name_bytes) == expected, case_id


def _temporary_indexes(root: Path) -> list[Path]:
    return list(root.glob(".name_counts_index.*"))


def test_name_count_publication_retries_and_preserves_existing_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_rename = Path.rename
    real_writer = arrow_tables._write_name_count_index_file
    fail_material = True

    def fail_publication(path: Path, target: str | Path) -> Path:
        if Path(target) == tmp_path / "name_counts_index":
            raise OSError("injected publication failure")
        return original_rename(path, target)

    written_kinds: list[str] = []

    def observe_write(path: Path, kind: str, mapping: Any, **kwargs: Any) -> dict[str, int]:
        assert not (tmp_path / "name_counts_index").exists()
        assert path.is_relative_to(tmp_path)
        assert path.parent.name.startswith(".name_counts_index.")
        assert path.name == f"{kind}.bin"
        if fail_material and kind == "last":
            raise OSError("injected material failure")
        written_kinds.append(kind)
        return real_writer(path, kind, mapping, **kwargs)

    monkeypatch.setattr(arrow_tables, "_write_name_count_index_file", observe_write)

    with pytest.raises(OSError, match="injected material failure"):
        write_name_counts_index(tmp_path, tiny_name_counts_tuple())
    assert not (tmp_path / "name_counts_index").exists()
    assert _temporary_indexes(tmp_path) == []

    fail_material = False
    with monkeypatch.context() as failing_rename:
        failing_rename.setattr(Path, "rename", fail_publication)
        with pytest.raises(OSError, match="injected publication failure"):
            write_name_counts_index(tmp_path, tiny_name_counts_tuple())
    assert not (tmp_path / "name_counts_index").exists()
    assert _temporary_indexes(tmp_path) == []

    written_kinds.clear()
    index_path, _metrics = write_name_counts_index(
        tmp_path,
        tiny_name_counts_tuple(),
    )

    assert set(written_kinds) == {"first", "last", "first_last", "last_first_initial"}
    assert Path(index_path).is_dir()
    assert _temporary_indexes(tmp_path) == []
    manifest_path = Path(index_path) / "manifest.json"
    original_manifest = manifest_path.read_bytes()
    with pytest.raises(FileExistsError, match="target already exists"):
        write_name_counts_index(tmp_path, tiny_name_counts_tuple())
    assert manifest_path.read_bytes() == original_manifest
    assert _temporary_indexes(tmp_path) == []
