from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import BinaryIO

import pytest

from s2and import arrow_tables
from s2and.incremental_linking.feature_block import (
    validate_arrow_batch_lookup_index,
    write_arrow_batch_lookup_index,
    write_arrow_ipc_table,
)


def _indexed_batches(index_path: Path, values: list[str]) -> set[int]:
    """Return the batches the index lists for ``values``, read from its raw records."""
    body = Path(index_path).read_bytes()[32:]
    wanted = {arrow_tables._fnv64_bytes(value.encode("utf-8")) for value in values}  # noqa: SLF001
    return {batch for key_hash, batch, _ in struct.iter_unpack("<QII", body) if key_hash in wanted}


def _write_tiny_index(tmp_path: Path) -> tuple[str, Path]:
    import pyarrow as pa

    path = write_arrow_ipc_table(
        pa.table({"signature_id": pa.array(["s1", "s2", "s3"], type=pa.string())}),
        tmp_path / "signatures.arrow",
        max_record_batch_rows=1,
    )
    index_path = tmp_path / "signatures.signatures_batch_index.bin"
    write_arrow_batch_lookup_index(path, index_path, key_column="signature_id", table_name="signatures")
    return path, index_path


def test_lookup_returns_every_batch_for_repeated_keys_and_omits_absent_keys(tmp_path: Path) -> None:
    """A paper's authors can span several batches, all of which must be selected."""
    import pyarrow as pa

    keys = ["paper-a", "paper-a", "paper-b", "paper-c", "paper-a", "paper-c", "paper-d"]
    path = write_arrow_ipc_table(
        pa.table({"paper_id": pa.array(keys, type=pa.string())}),
        tmp_path / "paper_authors.arrow",
        max_record_batch_rows=2,
    )
    index_path = tmp_path / "paper_authors.index"
    write_arrow_batch_lookup_index(path, index_path, key_column="paper_id", table_name="paper_authors")

    for requested, expected in (
        (["paper-a"], {0, 2}),
        (["paper-c", "paper-c", "missing"], {1, 2}),
        (["paper-a", "paper-d"], {0, 2, 3}),
        (["missing"], set()),
        ([], set()),
    ):
        assert _indexed_batches(index_path, requested) == expected


@pytest.mark.parametrize("arrow_type", ["string", "large_string"])
def test_vectorized_arrow_hash_matches_python_fnv1a64(arrow_type: str) -> None:
    import pyarrow as pa

    # Mixed lengths, multi-byte UTF-8, an empty key, and one long key exercise the byte-position loop.
    values = ["", "abc", "Renée", "李", "emoji-🧪", "x" * 300, "12345678-9"]
    array = pa.array(["skipped", *values, "tail"], type=getattr(pa, arrow_type)()).slice(1, len(values))

    hashes = arrow_tables._fnv64_arrow_utf8(array)  # noqa: SLF001

    expected = [arrow_tables._fnv64_bytes(v.encode("utf-8")) for v in values]  # noqa: SLF001
    assert hashes.tolist() == expected
    assert arrow_tables._fnv64_utf8_batch(values) == expected  # noqa: SLF001


def test_vectorized_arrow_hash_uses_text_form_for_non_string_keys() -> None:
    import pyarrow as pa

    hashes = arrow_tables._fnv64_arrow_utf8(pa.array([7, 1234], type=pa.int64()))  # noqa: SLF001

    assert hashes.tolist() == [arrow_tables._fnv64_bytes(v) for v in (b"7", b"1234")]  # noqa: SLF001


def test_write_uses_bounded_sorted_runs_and_emits_v3_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyarrow as pa

    keys = ["zeta", "alpha", "theta", "beta", "eta", "gamma", "delta"]
    path = write_arrow_ipc_table(
        pa.table({"signature_id": pa.array(keys, type=pa.string())}),
        tmp_path / "signatures.arrow",
        max_record_batch_rows=2,
    )
    index_path = tmp_path / "signatures.signatures_batch_index.bin"
    buffered_run_sizes: list[int] = []
    original_run_writer = arrow_tables._write_arrow_batch_lookup_sort_run  # noqa: SLF001

    def record_run(run_path: Path, records: list[tuple[int, int]]) -> None:
        buffered_run_sizes.append(len(records))
        original_run_writer(run_path, records)

    monkeypatch.setattr(arrow_tables, "_ARROW_BATCH_LOOKUP_SORT_BUFFER_RECORDS", 2)
    monkeypatch.setattr(arrow_tables, "_write_arrow_batch_lookup_sort_run", record_run)

    write_arrow_batch_lookup_index(
        path,
        index_path,
        key_column="signature_id",
        table_name="signatures",
        max_record_batch_rows=2,
    )

    source_path = Path(path)
    source_size = source_path.stat().st_size
    records = sorted(
        (arrow_tables._fnv64_bytes(key.encode("utf-8")), row_index // 2, 0)  # noqa: SLF001
        for row_index, key in enumerate(keys)
    )
    expected = bytearray(
        arrow_tables._ARROW_BATCH_LOOKUP_INDEX_HEADER_STRUCT.pack(  # noqa: SLF001
            arrow_tables._ARROW_BATCH_LOOKUP_INDEX_MAGIC,  # noqa: SLF001
            len(keys),
            source_size,
            arrow_tables._fnv64_bytes(b"signature_id"),  # noqa: SLF001
        )
    )
    for record in records:
        expected.extend(arrow_tables._ARROW_BATCH_LOOKUP_INDEX_RECORD_STRUCT.pack(*record))  # noqa: SLF001

    assert expected[:8] == b"S2ABI003"
    assert len(expected) == 32 + 16 * len(keys)
    assert buffered_run_sizes == [2, 2, 2, 1]
    assert index_path.read_bytes() == expected
    assert not list(tmp_path.glob(f".{index_path.name}.*"))


def test_validation_rejects_decreasing_batch_index_hashes(tmp_path: Path) -> None:
    path, index_path = _write_tiny_index(tmp_path)
    payload = bytearray(index_path.read_bytes())
    header_size = arrow_tables._ARROW_BATCH_LOOKUP_INDEX_HEADER_STRUCT.size  # noqa: SLF001
    record_struct = arrow_tables._ARROW_BATCH_LOOKUP_INDEX_RECORD_STRUCT  # noqa: SLF001
    records = [
        bytes(payload[offset : offset + record_struct.size])
        for offset in range(header_size, len(payload), record_struct.size)
    ]
    assert record_struct.unpack(records[0])[0] < record_struct.unpack(records[-1])[0]
    payload[header_size:] = b"".join(reversed(records))
    index_path.write_bytes(payload)

    with pytest.raises(ValueError, match="key hashes are not nondecreasing"):
        validate_arrow_batch_lookup_index(path, index_path, key_column="signature_id")


def test_write_reuse_validates_last_record(tmp_path: Path) -> None:
    path, index_path = _write_tiny_index(tmp_path)
    payload = bytearray(index_path.read_bytes())
    header_struct = arrow_tables._ARROW_BATCH_LOOKUP_INDEX_HEADER_STRUCT  # noqa: SLF001
    record_struct = arrow_tables._ARROW_BATCH_LOOKUP_INDEX_RECORD_STRUCT  # noqa: SLF001
    record_count = int(header_struct.unpack_from(payload)[1])
    last_record_offset = header_struct.size + (record_count - 1) * record_struct.size
    key_hash, _batch_index, reserved = record_struct.unpack_from(payload, last_record_offset)
    record_struct.pack_into(payload, last_record_offset, key_hash, 3, reserved)
    index_path.write_bytes(payload)

    with pytest.raises(ValueError, match="batch index 3 is out of bounds"):
        validate_arrow_batch_lookup_index(path, index_path, key_column="signature_id")
    with pytest.raises(ValueError, match="batch index 3 is out of bounds"):
        write_arrow_batch_lookup_index(
            path,
            index_path,
            key_column="signature_id",
            table_name="signatures",
            overwrite=False,
        )


def test_raw_planner_index_rejects_source_changed_while_building(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyarrow as pa

    path = write_arrow_ipc_table(
        pa.table({"signature_id": pa.array(["s1", "s2"], type=pa.string())}),
        tmp_path / "signatures.arrow",
        max_record_batch_rows=1,
    )
    real_reader = arrow_tables._read_arrow_batch_lookup_records  # noqa: SLF001

    def mutating_reader(*args, **kwargs):
        result = real_reader(*args, **kwargs)
        arrow_path = Path(args[0])
        stat = arrow_path.stat()
        os.utime(arrow_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
        return result

    monkeypatch.setattr(arrow_tables, "_read_arrow_batch_lookup_records", mutating_reader)

    with pytest.raises(ValueError, match="changed while building batch lookup index"):
        write_arrow_batch_lookup_index(
            path,
            tmp_path / "signatures.signatures_batch_index.bin",
            key_column="signature_id",
            table_name="signatures",
        )


def test_index_header_and_body_corruption_are_rejected(tmp_path: Path) -> None:
    path, index_path = _write_tiny_index(tmp_path)
    current = index_path.read_bytes()
    # Include the source fingerprint word from the old format.
    index_path.write_bytes(b"S2ABI002" + current[8:32] + struct.pack("<Q", 123) + current[32:])
    with pytest.raises(ValueError, match="invalid magic bytes.*Rebuild"):
        validate_arrow_batch_lookup_index(path, index_path, key_column="signature_id")

    data = bytearray(current)
    struct.pack_into("<Q", data, 16, Path(path).stat().st_size + 1)
    index_path.write_bytes(data)
    with pytest.raises(ValueError, match="stale.*indexed size"):
        validate_arrow_batch_lookup_index(path, index_path, key_column="signature_id")

    index_path.write_bytes(current[:-1])

    with pytest.raises(ValueError, match="does not match expected length"):
        validate_arrow_batch_lookup_index(path, index_path, key_column="signature_id")


def test_structural_reuse_preserves_bytes_and_does_not_claim_content_validation(tmp_path: Path) -> None:
    import pyarrow as pa

    path, index_path = _write_tiny_index(tmp_path)
    original_index = index_path.read_bytes()
    original = Path(path).read_bytes()
    assert b"s2" in original
    Path(path).write_bytes(original.replace(b"s2", b"t2"))
    with pa.memory_map(path, "r") as source:
        assert pa.ipc.open_file(source).read_all()["signature_id"].to_pylist() == ["s1", "t2", "s3"]
    metrics = validate_arrow_batch_lookup_index(path, index_path, key_column="signature_id")
    assert metrics == {
        "magic": "S2ABI003",
        "record_count": 3,
        "source_size": len(original),
        "key_column_hash": arrow_tables._fnv64_bytes(b"signature_id"),  # noqa: SLF001
    }
    _, reused = write_arrow_batch_lookup_index(path, index_path, key_column="signature_id", overwrite=False)
    assert reused["reused"] is True
    assert reused["magic"] == "S2ABI003"
    assert index_path.read_bytes() == original_index
    # The stale key remains reachable: the caller owns table/index pairing.
    assert _indexed_batches(index_path, ["s2"]) == {1}
    assert _indexed_batches(index_path, ["t2"]) == set()


def test_source_changed_while_publishing_preserves_previous_index_and_cleans_temporary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, index_path = _write_tiny_index(tmp_path)
    previous = index_path.read_bytes()
    original_write = arrow_tables._write_sorted_arrow_batch_lookup_records  # noqa: SLF001

    def mutate_after_write(*args):
        original_write(*args)
        stat = Path(path).stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    monkeypatch.setattr(arrow_tables, "_write_sorted_arrow_batch_lookup_records", mutate_after_write)
    with pytest.raises(ValueError, match="changed while publishing batch lookup index"):
        write_arrow_batch_lookup_index(path, index_path, key_column="signature_id")
    assert index_path.read_bytes() == previous
    assert not list(tmp_path.glob(f".{index_path.name}.*"))


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("hardlink", [False, True])
def test_index_rejects_output_referring_to_source(tmp_path: Path, durable: bool, hardlink: bool) -> None:
    source, index_path = _write_tiny_index(tmp_path)
    source_path = Path(source)
    original = source_path.read_bytes()
    if hardlink:
        index_path.unlink()
        index_path.hardlink_to(source_path)
    else:
        index_path = source_path

    with pytest.raises(ValueError, match="same file as the Arrow source"):
        write_arrow_batch_lookup_index(source_path, index_path, key_column="signature_id", durable=durable)

    assert source_path.read_bytes() == index_path.read_bytes() == original
    assert source_path.samefile(index_path)


def test_nondurable_overwrite_preserves_the_previous_index_inode(tmp_path: Path) -> None:
    source, index_path = _write_tiny_index(tmp_path)
    expected = index_path.read_bytes()
    previous = b"old index"
    index_path.write_bytes(previous)
    retained_path = tmp_path / "retained.bin"
    retained_path.hardlink_to(index_path)

    _, metrics = write_arrow_batch_lookup_index(source, index_path, key_column="signature_id", durable=False)

    assert metrics["reused"] is False
    assert index_path.read_bytes() == expected
    assert retained_path.read_bytes() == previous


@pytest.mark.parametrize("spill", [False, True])
def test_nondurable_raw_indexes_match_durable_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spill: bool
) -> None:
    arrow_path, original = _write_tiny_index(tmp_path)
    syncs: list[int] = []
    sort_dirs: list[Path] = []
    temporary_directory = arrow_tables.tempfile.TemporaryDirectory

    def track_sort_dir(**kwargs):
        directory = temporary_directory(**kwargs)
        sort_dirs.append(Path(directory.name))
        return directory

    def reject_temporary_index(*args: object, **kwargs: object) -> None:
        pytest.fail("a nondurable write must open the destination directly")

    monkeypatch.setattr(arrow_tables, "_ARROW_BATCH_LOOKUP_SORT_BUFFER_RECORDS", 2 if spill else 100)
    monkeypatch.setattr(arrow_tables.os, "fsync", syncs.append)
    monkeypatch.setattr(arrow_tables.tempfile, "TemporaryDirectory", track_sort_dir)

    indexed_paths, expected_metrics = arrow_tables.write_raw_arrow_batch_lookup_indexes(
        {"signatures": arrow_path}, tmp_path / "durable"
    )
    index_key = "signatures_batch_index"
    assert len(syncs) == 1
    assert len(sort_dirs) == int(spill)
    assert Path(indexed_paths[index_key]).read_bytes() == original.read_bytes()

    syncs.clear()
    sort_dirs.clear()
    monkeypatch.setattr(arrow_tables.tempfile, "NamedTemporaryFile", reject_temporary_index)
    scratch_paths, metrics = arrow_tables.write_raw_arrow_batch_lookup_indexes(
        {"signatures": arrow_path}, tmp_path / "nondurable", durable=False
    )
    assert metrics == expected_metrics
    assert Path(scratch_paths[index_key]).read_bytes() == original.read_bytes()
    assert not syncs
    assert len(sort_dirs) == int(spill)
    assert all(not directory.exists() for directory in sort_dirs)

    _, reused = arrow_tables.write_raw_arrow_batch_lookup_indexes(
        {"signatures": arrow_path}, tmp_path / "nondurable", overwrite=False, durable=False
    )
    assert reused[index_key]["reused"] is True
    assert not syncs
    assert len(sort_dirs) == int(spill)
    assert Path(scratch_paths[index_key]).read_bytes() == original.read_bytes()


@pytest.mark.parametrize("failure", ["write", "source_changed"])
def test_nondurable_index_removes_partial_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    arrow_path, index_path = _write_tiny_index(tmp_path)
    write_records = arrow_tables._write_sorted_arrow_batch_lookup_records  # noqa: SLF001

    def fail_write(output: BinaryIO, records) -> None:
        assert Path(output.name) == index_path
        write_records(output, records)
        if failure == "write":
            raise OSError("injected write failure")
        stat = Path(arrow_path).stat()
        os.utime(arrow_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    monkeypatch.setattr(arrow_tables, "_ARROW_BATCH_LOOKUP_SORT_BUFFER_RECORDS", 2)
    monkeypatch.setattr(arrow_tables, "_write_sorted_arrow_batch_lookup_records", fail_write)
    error, message = (
        (OSError, "injected write failure")
        if failure == "write"
        else (ValueError, "changed while publishing batch lookup index")
    )
    with pytest.raises(error, match=message):
        write_arrow_batch_lookup_index(arrow_path, index_path, key_column="signature_id", durable=False)
    assert not index_path.exists()
    assert list(tmp_path.iterdir()) == [Path(arrow_path)]


@pytest.mark.parametrize(
    ("key_column", "keys", "error", "message"),
    [
        ("missing", ["s1"], KeyError, "missing key column"),
        ("signature_id", ["s1", None], ValueError, "null values in key column"),
        ("signature_id", ["s1", "s2", "s3"], ValueError, "exceeding the raw-planner limit of 2"),
    ],
)
def test_nondurable_index_validates_source_before_writing(
    tmp_path: Path, key_column: str, keys: list[str | None], error: type[Exception], message: str
) -> None:
    import pyarrow as pa

    path = write_arrow_ipc_table(
        pa.table({"signature_id": pa.array(keys, type=pa.string())}), tmp_path / "signatures.arrow"
    )
    index_path = tmp_path / "signatures.bin"
    with pytest.raises(error, match=message):
        write_arrow_batch_lookup_index(path, index_path, key_column=key_column, max_record_batch_rows=2, durable=False)
    assert not index_path.exists()
