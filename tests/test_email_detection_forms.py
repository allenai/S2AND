"""Email forms the publication scrubber and the independent scan must catch, and text they must keep."""

from __future__ import annotations

import gzip
from pathlib import Path

import pyarrow as pa
import pytest

from scripts.common.email_redaction import (
    EMAIL_REDACTED_TOKEN,
    find_plaintext_emails,
    hash_feature_email,
    independent_email_findings,
    scan_tree_for_plaintext_emails,
    scrub_text_emails,
    text_email_findings,
)

# Masked shapes of forms seen in real benchmark and request text.
ADDRESSES = [
    "x.yz@ abc.ac.kr",  # space after the at-sign
    "x.yz @abc.ac.kr",  # space before it
    "jsmith@uni edu",  # dots lost
    "jsmith@snu ac kr",  # dots lost, several labels
    "Gil-dong}@korea.ac.kr",  # closing brace before the at-sign
    "(kim)@snu.ac.kr",  # parenthesized local part
    "john [at] mit [dot] edu",  # bracketed obfuscation
    "john{AT}mit.edu",
    "user＠uni.de",  # fullwidth at-sign
    "X1@MIT.edu",  # looks like a formula, is an address
    "a.b@example.co.uk",
]


@pytest.mark.parametrize("address", ADDRESSES)
def test_both_detectors_catch_each_form(address: str) -> None:
    text = f"Dept. of Physics, {address}, Seoul"
    assert scrub_text_emails(text) == f"Dept. of Physics, {EMAIL_REDACTED_TOKEN}, Seoul"
    assert independent_email_findings(text), address


@pytest.mark.parametrize(
    "text",
    [
        "Fe3O4@SiO2.The catalyst",
        "meet at the lab, dot product, at home",
        "john at mit dot edu",
        "doi:10.1000/xyz@abc",
        "0000-0002-1825-0097",
        "see a@b for details",
        "price @ 5 dollars",
        "a" * 64 + "@" + "b" * 64,
    ],
)
def test_non_addresses_are_kept(text: str) -> None:
    assert find_plaintext_emails(text) == []
    assert scrub_text_emails(text) == text
    assert independent_email_findings(text) == []


@pytest.mark.parametrize(
    "tail",
    [
        "x.yz@163.c",  # one letter of the last label is left
        "x.yz@163.c…",
        'x.yz@163.c"',
        "abc99@uni.edu.A",
        "name@uni.",  # cut at the first dot
        "first.last@gm",  # cut before it
        "First.Last@uni-koeln",
        "12345678@qq.",
    ],
)
def test_address_cut_by_a_length_limit_is_caught(tail: str) -> None:
    # Source length limits cut affiliations and titles mid-address. What is left still names a person.
    text = f"Dept. of Physics, Seoul; {tail}"
    assert scrub_text_emails(text).startswith(f"Dept. of Physics, Seoul; {EMAIL_REDACTED_TOKEN}")
    assert text_email_findings(text)


def test_text_that_only_resembles_a_cut_address_is_kept() -> None:
    kept = [
        "ratio x@abc.k of the sample",  # a one-letter label inside the text
        "x@abc of the sample",
        "Hollow spheres of Pd@Ni.B",
        "Synthesis of Au@SiO2.",
        "Records of ScholarWorks@UARK",
        "Anodes of Ni0.5Co0.5@carbon",
        "ratio 3@1",
        "a" * 64 + "@" + "b" * 20,  # a scan window that ends inside a hashed address
    ]
    for text in kept:
        assert scrub_text_emails(text) == text
        assert text_email_findings(text) == []


def test_marker_adds_no_text_features() -> None:
    from s2and.text import normalize_text

    assert normalize_text(f"Lab {EMAIL_REDACTED_TOKEN} Seoul") == "lab seoul"


def test_strict_scan_reads_every_container_and_rejects_unknown_files(tmp_path: Path) -> None:
    with gzip.open(tmp_path / "notes.json.gz", "wt", encoding="utf-8") as handle:
        handle.write('{"a": "write to jsmith@uni edu"}')
    schema = pa.schema([pa.field("x", pa.int64(), metadata={"contact": "a@b.org"})], metadata={"k": "v"})
    with pa.OSFile(str(tmp_path / "t.arrow"), "wb") as sink, pa.ipc.new_file(sink, schema) as writer:
        writer.write_table(pa.table({"x": [1]}, schema=schema))
    (tmp_path / "me@example.org.txt").write_text("nothing", encoding="utf-8")
    (tmp_path / "blob.xyz").write_bytes(b"\x80\x04")
    findings = scan_tree_for_plaintext_emails(tmp_path, strict=True)
    locations = sorted({(item["path"], item["location"]) for item in findings})
    assert ("notes.json.gz", "chunk:0") in locations
    assert ("t.arrow", "field metadata") in locations
    # The reported path is masked, so the address in the file name is never printed.
    assert any(path.startswith("[***]") and loc == "file name" for path, loc in locations)
    assert not any("example" in path for path, _ in locations)
    assert ("blob.xyz", "unclassified file type") in locations
    assert not any(item["path"] == "blob.xyz" for item in scan_tree_for_plaintext_emails(tmp_path))


def test_binary_files_are_scanned_by_layout(tmp_path: Path) -> None:
    import pickle
    import struct

    import numpy as np

    from s2and.arrow_tables import (
        _ARROW_BATCH_LOOKUP_INDEX_MAGIC,
        _NAME_COUNTS_INDEX_HEADER_STRUCT,
        _NAME_COUNTS_INDEX_MAGIC,
    )

    # Packed numbers decode to address-like text (0x40 is "@"); a lookup index holds no text at all.
    noise = b"ab\x17@cd\x00\x00ef.gh" * 50
    (tmp_path / "t.t_batch_index.bin").write_bytes(
        _ARROW_BATCH_LOOKUP_INDEX_MAGIC + struct.pack("<QQQ", 1, 2, 3) + noise
    )
    # Numeric arrays are skipped; strings, keys and text arrays are read.
    vectors = {"p1": np.frombuffer(noise[:48], dtype=np.float32), "p2": np.zeros(4, dtype=np.float32)}
    (tmp_path / "vectors.pkl").write_bytes(pickle.dumps(vectors, protocol=4))
    np.savez(tmp_path / "features.npz", X=vectors["p1"].reshape(3, 4), y=np.array([0, 1, 1]))
    assert scan_tree_for_plaintext_emails(tmp_path, strict=True) == []

    (tmp_path / "keyed.pkl").write_bytes(pickle.dumps({"someone@example.org": vectors["p2"]}, protocol=4))
    ids = np.array(["p1", "write to x.y@abc.ac.kr"])
    (tmp_path / "ids.pkl").write_bytes(pickle.dumps((np.zeros((2, 4)), ids), protocol=5))
    (tmp_path / "code.pkl").write_bytes(pickle.dumps(Path("x"), protocol=4))
    np.savez(tmp_path / "ids.npz", ids=ids)
    np.save(tmp_path / "objects.npy", np.array([Path("x")], dtype=object))
    (tmp_path / "objects.npy").rename(tmp_path / "objects.npz")
    # Canonical name keys cannot hold an at-sign; the scan still reads the name blob, not the packed records.
    blob = b"john" + b"mail jsmith@uni.edu"
    header = _NAME_COUNTS_INDEX_HEADER_STRUCT.pack(_NAME_COUNTS_INDEX_MAGIC, 1, 32 + len(noise), len(blob))
    (tmp_path / "first.bin").write_bytes(header + noise + blob)
    (tmp_path / "other.bin").write_bytes(b"\x00" * 64)
    locations = {(item["path"], item["location"]) for item in scan_tree_for_plaintext_emails(tmp_path, strict=True)}
    assert locations == {
        ("keyed.pkl", "pickle value"),
        ("ids.pkl", "pickle value"),
        ("code.pkl", "unreadable pickle"),
        ("ids.npz", "npz value"),
        ("objects.npz", "unreadable npz"),
        ("first.bin", "chunk:0"),
        ("other.bin", "unclassified binary index"),
    }


def test_control_characters_end_address_tokens() -> None:
    text = "ab\x00\x00cd\x17@ef\x00gh.ijk"
    assert find_plaintext_emails(text) == []
    assert independent_email_findings(text) == []


# Forms where only one detector may fire; the scrubber removes the union, so the scan passes after it.
UNION_FORMS = [
    "user@uni..edu",
    "user@uni. edu",
    "user@uni .edu",
    "user@uni,edu",
    "a@b.c!d.org",
    "Dept (user)@uni.org",
]


@pytest.mark.parametrize("text", UNION_FORMS)
def test_scrubbed_text_passes_both_detectors(text: str) -> None:
    from scripts.common.email_redaction import text_email_findings

    scrubbed = scrub_text_emails(text)
    assert scrubbed is not None and EMAIL_REDACTED_TOKEN in scrubbed
    assert text_email_findings(scrubbed) == []


def test_scrubber_keeps_a_state_code_after_an_address() -> None:
    assert scrub_text_emails("Lab, user@uni.edu MA 02139") == f"Lab, {EMAIL_REDACTED_TOKEN} MA 02139"


def test_independent_detector_tokens_end_at_every_at_sign() -> None:
    # Consecutive at-sign tokens must only leave the final valid address.
    for at in ("@", "＠", " [at] "):
        assert independent_email_findings(f"a{at}" * 3 + "uni.edu") == ["a@uni.edu"]


def _nested_schema_table() -> pa.Table:
    child = pa.field("x@example.org", pa.int64(), metadata={"owner": "y@example.org"})
    schema = pa.schema(
        [
            pa.field("raw", pa.binary()),
            pa.field("nested", pa.struct([child, pa.field("ok", pa.int64())])),
        ]
    )
    return pa.table(
        {"raw": [b"mail z@example.org"], "nested": [{"x@example.org": 1, "ok": 2}]},
        schema=schema,
    )


@pytest.mark.parametrize("suffix", [".arrow", ".parquet"])
def test_scan_reads_binary_columns_and_nested_schema_without_printing_addresses(tmp_path: Path, suffix: str) -> None:
    import pyarrow.parquet as pq

    table = _nested_schema_table()
    path = tmp_path / f"t{suffix}"
    if suffix == ".arrow":
        with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
    else:
        pq.write_table(table, path)

    findings = scan_tree_for_plaintext_emails(tmp_path, strict=True)
    locations = {item["location"] for item in findings}
    assert "field name" in locations
    assert "field metadata" in locations
    assert any("raw" in location for location in locations)
    assert "example.org" not in repr(findings)


def _write_arrow(path: Path, table: pa.Table) -> None:
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le"])
def test_scan_decodes_wide_text(tmp_path: Path, encoding: str) -> None:
    (tmp_path / "notes.txt").write_text("contact jsmith@uni.edu for data", encoding=encoding)
    findings = scan_tree_for_plaintext_emails(tmp_path, strict=True)
    assert len(findings) == 1 and findings[0]["location"].startswith("chunk:")


def test_strict_scan_rejects_undecodable_text(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_bytes(b"caf\xe9 at the lab \xff\xfe\xfd")
    findings = scan_tree_for_plaintext_emails(tmp_path, strict=True)
    assert [item["location"] for item in findings] == ["undecodable utf-8 text"]
    # Outside strict mode the scan reads what it can instead of failing.
    assert scan_tree_for_plaintext_emails(tmp_path) == []


def test_strict_scan_passes_email_hashes_anywhere(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    pair = hash_feature_email("J.Smith@MIT.edu")
    whole = hash_feature_email("a@b@c")
    (tmp_path / "rows.jsonl").write_text(f'{{"contact": "{pair}"}}\n', encoding="utf-8")
    (tmp_path / "rows.csv").write_text(f"id,contact\n1,{whole}\n", encoding="utf-8")
    pq.write_table(pa.table({"contact": [pair]}), tmp_path / "rows.parquet")

    assert scan_tree_for_plaintext_emails(tmp_path, strict=True) == []


@pytest.mark.parametrize("kind", ["union", "run_end", "list_view"])
def test_strict_scan_rejects_column_types_it_cannot_read(tmp_path: Path, kind: str) -> None:
    if kind == "union":
        column = pa.UnionArray.from_sparse(pa.array([0], type=pa.int8()), [pa.array(["x@uni.edu"])])
    elif kind == "run_end":
        column = pa.RunEndEncodedArray.from_arrays(pa.array([1], type=pa.int32()), pa.array(["x@uni.edu"]))
    else:
        column = pa.ListViewArray.from_arrays(pa.array([0]), pa.array([1]), pa.array(["x@uni.edu"]))
    _write_arrow(tmp_path / "t.arrow", pa.table({"col": column}))
    findings = scan_tree_for_plaintext_emails(tmp_path, strict=True)
    assert [item["location"] for item in findings] == ["unreadable column type:col"]
