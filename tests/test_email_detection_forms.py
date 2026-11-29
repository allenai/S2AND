"""Email forms the publication scrubber and the independent scan must catch, and text they must keep."""

from __future__ import annotations

import gzip
from pathlib import Path

import pyarrow as pa
import pytest

from scripts.common.email_redaction import (
    EMAIL_HMAC_KEY_ENV,
    EMAIL_REDACTED_TOKEN,
    EmailHmacKeyError,
    configure_email_hmac_key,
    find_plaintext_emails,
    hash_feature_email,
    independent_email_findings,
    scan_tree_for_plaintext_emails,
    scrub_text_emails,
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
    "john(at)mit.edu",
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


def test_glued_affiliation_id_is_kept() -> None:
    assert scrub_text_emails("Univ, x.y@abc.ac.kr60032882") == f"Univ, {EMAIL_REDACTED_TOKEN}60032882"


def test_marker_adds_no_text_features() -> None:
    from s2and.text import normalize_text

    assert normalize_text(f"Lab {EMAIL_REDACTED_TOKEN} Seoul") == "lab seoul"


def test_hashing_requires_the_release_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # setenv first, so teardown also removes the key configure_email_hmac_key writes below.
    monkeypatch.setenv(EMAIL_HMAC_KEY_ENV, "placeholder")
    monkeypatch.delenv(EMAIL_HMAC_KEY_ENV)
    with pytest.raises(EmailHmacKeyError):
        hash_feature_email("a@b.org")
    key_file = tmp_path / "key"
    key_file.write_text("k" * 40, encoding="utf-8")
    configure_email_hmac_key(key_file)
    keyed = hash_feature_email("A@B.org")
    assert keyed == hash_feature_email("a@b.org")  # normalized parts, so equality survives
    assert keyed is not None and keyed.count("@") == 1
    key_file.write_text("short", encoding="utf-8")
    with pytest.raises(EmailHmacKeyError):
        configure_email_hmac_key(key_file)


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
    assert scan_tree_for_plaintext_emails(tmp_path, strict=True) == []

    (tmp_path / "keyed.pkl").write_bytes(pickle.dumps({"someone@example.org": vectors["p2"]}, protocol=4))
    ids = np.array(["p1", "write to x.y@abc.ac.kr"])
    (tmp_path / "ids.pkl").write_bytes(pickle.dumps((np.zeros((2, 4)), ids), protocol=5))
    (tmp_path / "code.pkl").write_bytes(pickle.dumps(Path("x"), protocol=4))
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
    "contact: user＠uni.jp",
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
    from scripts.common.email_redaction import _INDEPENDENT_STOP

    # Every at-sign form ends the tokens beside it, so each character is read a bounded number of
    # times and the scan stays linear. (A wall-clock bound would fail under load.)
    assert {"@", "＠"} <= _INDEPENDENT_STOP
    assert set("[](){}<>") <= _INDEPENDENT_STOP  # the edges of "[at]" and its kin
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


def test_key_file_ignores_a_byte_order_mark_and_whitespace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    key = "k" * 40
    monkeypatch.setenv(EMAIL_HMAC_KEY_ENV, key)
    from scripts.common.email_redaction import email_key_id

    expected = email_key_id()
    key_file = tmp_path / "email.key"
    key_file.write_bytes(b"\xef\xbb\xbf" + key.encode() + b"\r\n")
    monkeypatch.delenv(EMAIL_HMAC_KEY_ENV)
    configure_email_hmac_key(key_file)
    assert email_key_id() == expected
    key_file.write_bytes(key.encode("utf-16"))
    with pytest.raises(EmailHmacKeyError, match="UTF-8"):
        configure_email_hmac_key(key_file)


def test_scan_finds_the_key_in_decoded_content_and_file_names(tmp_path: Path) -> None:
    secret = "s" * 40
    (tmp_path / "model.json.gz").write_bytes(gzip.compress(f'{{"note": "{secret}"}}'.encode()))
    (tmp_path / "notes.txt").write_text(f"key {secret}", encoding="utf-16")
    _write_arrow(tmp_path / "t.arrow", pa.table({"note": [secret]}))
    (tmp_path / f"{secret}.json").write_text("{}", encoding="utf-8")

    findings = scan_tree_for_plaintext_emails(tmp_path, secret=secret, detect_emails=False)

    assert {item["path"] for item in findings} == {"model.json.gz", "notes.txt", "t.arrow", "[key].json"}
    assert all("release key" in item["location"] and item["match_sha256"] == "" for item in findings)
    assert secret not in repr(findings)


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


def test_strict_scan_flags_unkeyed_and_other_key_hashes_anywhere(tmp_path: Path, email_hmac_key: str) -> None:
    import hashlib

    import pyarrow.parquet as pq

    pair = "@".join(hashlib.sha256(part.encode()).hexdigest() for part in ("j.smith", "mit.edu"))
    whole = "sha256:" + hashlib.sha256(b"a@b@c").hexdigest()
    other = "s2e1:" + "0" * 8 + ":" + "c" * 64 + "@" + "d" * 64
    (tmp_path / "rows.jsonl").write_text(f'{{"contact": "{pair}"}}\n', encoding="utf-8")
    (tmp_path / "rows.csv").write_text(f"id,contact\n1,{whole}\n", encoding="utf-8")
    pq.write_table(pa.table({"contact": [other]}), tmp_path / "rows.parquet")
    current = hash_feature_email("J.Smith@MIT.edu")
    (tmp_path / "current.json").write_text(f'{{"email": "{current}"}}', encoding="utf-8")

    findings = scan_tree_for_plaintext_emails(tmp_path, strict=True)

    from scripts.common.email_redaction import email_key_id

    if email_key_id() == "0" * 8:
        pytest.skip("test key id collides with the planted id")
    kinds = {item["path"]: item["location"] for item in findings}
    assert set(kinds) == {"rows.jsonl", "rows.csv", "rows.parquet"}
    assert "legacy email hash" in kinds["rows.jsonl"] and "legacy email hash" in kinds["rows.csv"]
    assert "another key" in kinds["rows.parquet"]
    # Outside strict mode hashes are not findings.
    assert scan_tree_for_plaintext_emails(tmp_path) == []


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
