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
    (tmp_path / "blob.pkl").write_bytes(b"\x80\x04")
    findings = scan_tree_for_plaintext_emails(tmp_path, strict=True)
    locations = sorted({(item["path"], item["location"]) for item in findings})
    assert ("notes.json.gz", "chunk:0") in locations
    assert ("t.arrow", "field_metadata:x") in locations
    assert ("me@example.org.txt", "file name") in locations
    assert ("blob.pkl", "unclassified file type") in locations
    assert not any(item["path"] == "blob.pkl" for item in scan_tree_for_plaintext_emails(tmp_path))
