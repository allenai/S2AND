"""Obfuscate emails in published data, and scan published trees for plaintext emails.

Published datasets keep raw text; the only change is email obfuscation:

- Free text (affiliations, names, titles, abstracts, venues): each detected address becomes
  ``EMAIL_REDACTED_TOKEN``, a marker with no letters or digits, so text features ignore it.
- Dedicated email fields (``email``, ``emails``, ``author_email``): SHA-256 of the
  normalized local part and of the normalized domain separately (the 1.4 format), so pair
  email features still compare prefixes and suffixes. Addresses in publications are public;
  this is privacy hygiene, not secrecy.

Two detectors with different implementations guard publication: the scrubber's regular
expression and an independent token scanner. The final scan fails on a finding from either.
"""

from __future__ import annotations

import codecs
import gzip
import hashlib
import io
import json
import pickle
import re
import tempfile
import zipfile
from collections.abc import Callable, Collection, Iterator
from functools import partial
from pathlib import Path
from typing import Any, Literal

import ijson
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from s2and._sha256 import sha256_file
from s2and.arrow_schema import _contract_tables
from s2and.arrow_tables import (
    _ARROW_BATCH_LOOKUP_INDEX_MAGIC,
    _NAME_COUNTS_INDEX_HEADER_STRUCT,
    _NAME_COUNTS_INDEX_MAGIC,
)
from s2and.incremental_linking.feature_block_arrow import write_arrow_batch_lookup_index
from s2and.text import email_prefix_suffix

# No letters or digits: text normalization removes it, so it adds no shared tokens or n-grams.
EMAIL_REDACTED_TOKEN = "[***]"
_HASHED_EMAIL = re.compile(r"[0-9a-f]{64}@[0-9a-f]{64}|(?:hmac-sha256|sha256):[0-9a-f]{64}")

# Top-level labels accepted after a space when an address lost its dots ("user@uni edu").
# Two-letter country codes that are also common short words are left out.
_SPACED_TLDS = frozenset(
    "com org net edu gov mil int info biz ac co "
    "ad ae af ag ai al ao ar au aw az ba bb bd bf bg bh bi bj bm bn bo br bs bt bw bz ca cc cd cf cg ch ci "
    "ck cl cm cn cr cu cv cw cx cy cz de dj dk dm dz ec ee eg er es et eu fi fj fk fm fo fr ga gb gd ge gf "
    "gg gh gi gl gm gn gp gq gr gs gt gu gw gy hk hm hn hr ht hu ie il im iq ir je jm jo jp ke kg kh ki km "
    "kn kp kr kw ky kz la lb lc li lk lr ls lt lu lv ly ma mc md mg mh mk ml mm mn mo mp mq mr ms mt mu "
    "mv mw mx mz na nc ne nf ng ni nl np nr nu nz om pa pe pf pg ph pk pl pm pn pr ps pt pw py qa re ro "
    "rs ru rw sa sb sc sd se sg sh si sk sl sm sn sr ss st sv sx sy sz tc td tf tg th tj tk tl tm tn tr "
    "tt tw tz ua ug uk uy uz va vc ve vg vi vn vu wf ws ye yt za zm zw".split()
)

# Use token boundaries instead of Unicode letter classes so contextual IDNA characters survive matching.
# Control characters never occur in addresses; they end tokens in decoded binary files.
_TOKEN_DELIMITERS = r'\s\x00-\x1f\x7f@＠<>()\[\]{}"“”‘’,;:/\\，；：、。！？〈〉《》「」『』【】（）'
_LOCAL_CHAR = rf"[^{_TOKEN_DELIMITERS}]"
_DOMAIN_CHAR = rf"[^{_TOKEN_DELIMITERS}.!?]"
# "@", fullwidth at, or a bracketed "[at]" / "(at)" / "{at}" / "<at>"; plain "at" words are not addresses.
_AT = r"(?:[@＠]|[\[({<][ \t]*(?i:at)[ \t]*[\])}>])"
_DOT = r"(?:\.|[ \t]*[\[({<][ \t]*(?i:dot)[ \t]*[\])}>][ \t]*)"
_SPACED_TLD = r"(?i:" + "|".join(sorted(_SPACED_TLDS, key=lambda value: (-len(value), value))) + r")"
_SPACED_TLD_LABEL = rf"[ \t]{_SPACED_TLD}(?!{_DOMAIN_CHAR})"
# After a dotted domain, only lowercase labels continue it ("snu.ac kr"); an uppercase word such
# as a state code ("uni.edu MA") is the next word, not part of the address.
_SPACED_TLD_LOWER = "(?:" + "|".join(sorted(_SPACED_TLDS, key=lambda value: (-len(value), value))) + ")"
_SPACED_TLD_LABEL_AFTER_DOTS = rf"[ \t]{_SPACED_TLD_LOWER}(?!{_DOMAIN_CHAR})"
_PLAINTEXT_EMAIL_RE = re.compile(
    # Local part: a {brace,group}, a "quoted" or (parenthesized) local, or a token that may end in a
    # closing bracket or quote ("(kim)@", "name}@").
    rf'(?:\{{[^{{}}@＠\r\n]+\}}|"[^"@＠\r\n]+"|\([^()@＠\r\n]+\)'
    rf"|(?<!{_LOCAL_CHAR}){_LOCAL_CHAR}++[)\]}}\"'’]?)"
    # Up to two spaces may surround the at-sign ("user @ uni.edu", "user@ uni.edu").
    rf"[ \t]{{0,2}}{_AT}[ \t]{{0,2}}\.?{_DOMAIN_CHAR}++"
    # Domain: dotted labels, optionally followed by space-separated top-level labels, or only
    # space-separated top-level labels when the dots were lost ("user@uni edu", "user@snu ac kr").
    rf"(?:(?:{_DOT}{_DOMAIN_CHAR}++)++(?:{_SPACED_TLD_LABEL_AFTER_DOTS})*|(?:{_SPACED_TLD_LABEL})++)"
)
# Avoid flagging chemical nanoparticle formulas like "Fe3O4@SiO2.The" in abstracts: both sides
# are element formulas and the shell side carries a count. "X1@MIT.edu" is still an address.
_CHEMICAL_FORMULA_PREFIX_RE = re.compile(r"^[A-Z][a-z]?\d+(?:[A-Z][a-z]?\d*)*[@＠](?=[A-Za-z]*\d)(?:[A-Z][a-z]?\d*)+\.")
# An address that a source length limit cut at or before its first dot ("first.last@gm", "name@uni."),
# at the end of the text. The local part is lowercase or dotted and the domain part lowercase, so a
# repository name ("ScholarWorks@UARK") or a formula that ends a title ("Au@SiO2.") stays. A path
# component of a DOI or link ("10.1000/xyz@abc") is not a local part.
_CUT_ADDRESS_RE = re.compile(
    rf"(?<!{_LOCAL_CHAR})(?<![/\\])(?P<local>[A-Za-z0-9_+\-]+(?:\.[A-Za-z0-9_+\-]+)*)[@＠](?P<domain>[a-z0-9\-]*)"
    r"""\.?["'’”)\]}]*\s*(?:…|\.\.\.)?\s*\Z"""
)
# An affiliation ID glued after the address ("user@uni.edu60032882") is kept, not scrubbed.
_TRAILING_ID = re.compile(r"(?<=[^\W\d_]{2})\d+$")
_JSON_ESCAPED_AT_RE = re.compile(r"\\u0040|\\uff20", re.IGNORECASE)
_TEXT_SCAN_SUFFIXES = frozenset({".json", ".jsonl", ".tsv", ".csv", ".txt", ".md", ".yaml", ".yml", ".html"})
_TEXT_SCAN_CHUNK_CHARS = 2 * 1024 * 1024
_TEXT_SCAN_OVERLAP_CHARS = 512
_AT_MARKER_HINT = re.compile(r"[@＠]|[\[({<][ \t]*(?i:at)[ \t]*[\])}>]")


def hash_feature_email(value: str | None) -> str | None:
    """Preserve normalized email equality and malformed-value missingness (the 1.4 format).

    Args:
        value: A raw email, an existing component hash, or a missing value.

    Returns:
        ``<sha256 of local part>@<sha256 of domain>``, ``sha256:<hash>`` of the whole value for
        malformed input, or ``value`` unchanged when missing or already hashed.
    """
    if not value or _HASHED_EMAIL.fullmatch(value):
        return value
    local, domain = email_prefix_suffix(value)
    if local is None or domain is None:
        return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()
    return "@".join(hashlib.sha256(part.encode("utf-8")).hexdigest() for part in (local, domain))


def _ends_cut_off(text: str, end: int) -> bool:
    """Whether ``text`` stops at ``end`` (closing quotes and brackets aside) or an ellipsis marks a cut there."""
    rest = text[end:].lstrip(" \t\r\n\"'’”)]}")
    return not rest or rest.startswith(("…", "...")) or text[:end].endswith("…")


def _is_real_plaintext_email(token: str, *, cut_off: bool = False) -> bool:
    if _HASHED_EMAIL.fullmatch(token):
        return False
    if _CHEMICAL_FORMULA_PREFIX_RE.match(token):
        return False
    # A top-level label has letters; "rate @ 1.5%" or "x@1.2" is not an address.
    labels = re.split(r"[.\s\])}>]", token.rstrip(".,;:!?%…"))
    letters = [character for character in labels[-1] if character.isalpha()]
    # Internationalized top-level labels can be one character ("中").
    if len(letters) >= 2 or any(not character.isascii() for character in letters):
        return True
    # A source length limit can cut an address after one letter of its last label ("name@uni.ac.j").
    # Element symbols are uppercase, so a formula that ends a title ("Pd@Ni.B") stays; an uppercase
    # letter still ends an address when nothing before it is uppercase.
    return (
        cut_off
        and len(labels) >= 2
        and len(labels[-1]) == 1
        and (labels[-1].islower() or not any(character.isupper() for label in labels[:-1] for character in label))
        and sum(character.isalnum() for character in labels[-2].split("@")[-1]) >= 2
    )


def _cut_address_span(text: str) -> tuple[int, int, str] | None:
    """Return the span of an address cut at or before its first dot at the end of ``text``."""
    # The pattern is anchored at the end, so only the tail is searched; the lookbehind still sees all of ``text``.
    match = _CUT_ADDRESS_RE.search(text, max(0, len(text) - 512))
    if match is None:
        return None
    local, domain = match["local"], match["domain"]
    # A window of a scanned file can end inside the second half of a hashed address.
    if len(local) < 2 or re.fullmatch(r"[0-9a-f]{64}", local):
        return None
    # "ratio 3@1" has no letter.
    if not any(character.isalpha() for character in local + domain):
        return None
    # With an uppercase letter only "First.Last@" counts: "Watson@work" and "Ni0.5Co0.5@carbon" are not addresses.
    if any(character.isupper() for character in local) and not (
        "." in local and all(piece[:1].isalpha() for piece in local.split("."))
    ):
        return None
    return match.start(), match.end("domain"), text[match.start() : match.end("domain")]


def _split_trailing_id(token: str) -> tuple[str, str]:
    """Return (address, glued numeric affiliation ID) for a matched token."""
    last_label = re.split(r"[.\s\])}>]", token)[-1]
    match = _TRAILING_ID.search(last_label)
    if match is None:
        return token, ""
    cut = len(token) - len(match.group(0))
    return token[:cut], token[cut:]


def _find_plaintext_emails_with_offsets(text: str) -> list[tuple[int, int, str]]:
    found: list[tuple[int, int, str]] = []
    if not _AT_MARKER_HINT.search(text):
        return found
    for match in _PLAINTEXT_EMAIL_RE.finditer(text):
        token = match.group(0)
        if not _is_real_plaintext_email(token, cut_off=_ends_cut_off(text, match.end())):
            continue
        address, _glued_id = _split_trailing_id(token)
        found.append((match.start(), match.start() + len(address), address))
    cut = _cut_address_span(text)
    if cut is not None and not any(start <= cut[0] < end for start, end, _ in found):
        found.append(cut)
    return found


def scrub_text_emails(value: str | None, *, replacement: str = EMAIL_REDACTED_TOKEN) -> str | None:
    """Replace plaintext email mentions in free text, keeping everything else as written.

    Handles dotted domains in any script, the fullwidth at-sign, bracketed ``[at]``/``[dot]``,
    spaces around the at-sign, addresses whose dots were lost (``user@uni edu``), brace-grouped,
    quoted and parenthesized locals, malformed ``user@.domain.tld`` variants, and an address
    that a length limit cut at the end of the text (``first.last@gm``, ``name@uni.``). Existing
    hashes, chemical formulas and glued affiliation IDs are kept. Everything the independent
    scan detector flags is removed too, so a scrubbed value cannot fail the publication scan.
    """
    if not value:
        return value
    spans = sorted(
        [(start, end) for start, end, _ in _find_plaintext_emails_with_offsets(value)]
        + [(start, end) for start, end, _ in _independent_email_spans(value)]
    )
    if not spans:
        return value
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    pieces: list[str] = []
    position = 0
    for start, end in merged:
        pieces.append(value[position:start])
        pieces.append(replacement)
        position = end
    pieces.append(value[position:])
    return "".join(pieces)


def find_plaintext_emails(text: str) -> list[str]:
    """Return the addresses the scrubber's main pattern would replace in ``text``."""
    return [token for _, _, token in _find_plaintext_emails_with_offsets(text)]


# Independent detector: tokenize around each at-sign instead of one regular expression, so a
# form the scrubber's pattern misses is still caught by the final scan.
_INDEPENDENT_STOP = frozenset(" \t\r\n\x0b\x0c,;:<>()[]{}\"'“”‘’，；：、。！？〈〉《》「」『』【】（）/\\|@＠") | {
    chr(code) for code in (*range(32), 127)
}
_INDEPENDENT_AT = re.compile(r"[@＠]|[\[({<]\s*(?i:at)\s*[\])}>]")
_INDEPENDENT_BRACKET_DOT = re.compile(r"\s*[\[({<]\s*(?i:dot)\s*[\])}>]\s*")
_INDEPENDENT_WORD = re.compile(r"[^\s.,;:!?]+")
# Only this much text after a domain is read for a dotless top-level label ("user@uni edu"),
# so the scan stays linear in the text length.
_INDEPENDENT_LOOKAHEAD = 64


def _independent_email_spans(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, normalized address) spans in ``text`` found by the independent tokenizer."""
    if not _INDEPENDENT_AT.search(text):
        return []
    # Bracketed dots become dots of the same length, so offsets still index ``text``.
    masked = _INDEPENDENT_BRACKET_DOT.sub(lambda match: "." * len(match.group(0)), text)
    size = len(masked)
    spans: list[tuple[int, int, str]] = []
    for at_match in _INDEPENDENT_AT.finditer(masked):
        left_end = at_match.start()
        for _ in range(2):
            if left_end > 0 and masked[left_end - 1] in " \t":
                left_end -= 1
        if left_end > 0 and masked[left_end - 1] in ")]}\"'’":
            left_end -= 1
        left_start = left_end
        while left_start > 0 and masked[left_start - 1] not in _INDEPENDENT_STOP:
            left_start -= 1
        right_start = at_match.end()
        for _ in range(2):
            if right_start < size and masked[right_start] in " \t":
                right_start += 1
        right_end = right_start
        while right_end < size and masked[right_end] not in _INDEPENDENT_STOP:
            right_end += 1
        left = masked[left_start:left_end]
        right = masked[right_start:right_end].rstrip(".,;:!?")
        if not any(c.isalnum() for c in left) or not right:
            continue
        end = right_start + len(right)
        labels = [label for label in right.split(".") if label]
        domain_like = len(labels) >= 2 and any(c.isalpha() for c in labels[-1])
        if not domain_like and labels:
            # Read past the stop character too, so the span includes the dotless label.
            look = masked[right_start + len(right) : right_start + len(right) + _INDEPENDENT_LOOKAHEAD]
            stripped = look.lstrip(" \t.,")
            word = _INDEPENDENT_WORD.match(stripped)
            if word is not None and word.group(0).lower() in _SPACED_TLDS:
                domain_like = True
                end = right_start + len(right) + (len(look) - len(stripped)) + word.end()
        if not domain_like:
            continue
        candidate = f"{left}@{right}".replace("＠", "@")
        if not _is_real_plaintext_email(candidate, cut_off=_ends_cut_off(masked, end)):
            continue
        address, _glued_id = _split_trailing_id(text[left_start:end])
        spans.append((left_start, left_start + len(address), candidate))
    return spans


def independent_email_findings(text: str) -> list[str]:
    """Return address-like tokens found by a tokenizer that shares no pattern with the scrubber."""
    return [candidate for _, _, candidate in _independent_email_spans(text)]


def text_email_findings(text: str) -> list[str]:
    """Union of both detectors; the publication scan fails on any of these.

    An independent finding that overlaps a scrubber finding is the same address and is not
    reported twice.
    """
    found = find_plaintext_emails(text)
    # The independent tokenizer rewrites the fullwidth at-sign; compare in that form.
    covered = [address.replace("＠", "@") for address in found]
    extra = [
        token
        for token in independent_email_findings(text)
        if not any(token in address or address in token for address in covered)
    ]
    return [*found, *extra]


def _atomic_temp_path(target: Path, suffix: str = ".email_hashing.tmp") -> Path:
    handle = tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=suffix, delete=False)
    temp_path = Path(handle.name)
    handle.close()
    return temp_path


def _write_json(path: Path, payload: Any) -> None:
    # Replace the directory entry atomically because release staging may use hardlinks.
    temporary = _atomic_temp_path(path, suffix=".json.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _scrub_arrow_string_or_list(
    array: pa.Array, field: pa.Field
) -> tuple[list[str | None] | list[list[str | None] | None], int]:
    """Scrub plaintext emails in a string or list<string> Arrow column."""
    values = array.to_pylist()
    if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
        after = [scrub_text_emails(v) if isinstance(v, str) else v for v in values]
        changed = sum(a != b for a, b in zip(values, after, strict=True))
        return after, changed
    if (pa.types.is_list(field.type) or pa.types.is_large_list(field.type)) and (
        pa.types.is_string(field.type.value_type) or pa.types.is_large_string(field.type.value_type)
    ):
        after_list: list[list[str | None] | None] = []
        changed = 0
        for row in values:
            if row is None:
                after_list.append(None)
                continue
            cleaned = [scrub_text_emails(item) if isinstance(item, str) else item for item in row]
            changed += sum(a != b for a, b in zip(row, cleaned, strict=True))
            after_list.append(cleaned)
        return after_list, changed
    raise ValueError(f"Cannot scrub Arrow string column {field.name!r} of type {field.type}")


# Preserve identifiers and controlled values so a scrub cannot break joins.
_ARROW_EMAIL_POLICY: dict[str, dict[str, Literal["hash", "scrub", "preserve"]]] = {
    "altered_cluster_signatures": {"signature_id": "preserve"},
    "cluster_seed_disallows": {"signature_id_1": "preserve", "signature_id_2": "preserve"},
    "cluster_seeds": {"signature_id": "preserve", "cluster_id": "preserve"},
    "incremental_query_signatures": {
        "signature_id": "preserve",
        "query_view": "preserve",
        "query_author": "scrub",
    },
    "paper_authors": {"paper_id": "preserve", "author_name": "scrub"},
    "papers": {
        "paper_id": "preserve",
        "title": "scrub",
        "abstract": "scrub",
        "venue": "scrub",
        "journal_name": "scrub",
        "predicted_language": "preserve",
    },
    "profile_exclusions": {"anchor_signature_id": "preserve", "excluded_signature_id": "preserve"},
    "signatures": {
        "signature_id": "preserve",
        "paper_id": "preserve",
        "author_first": "scrub",
        "author_middle": "scrub",
        "author_last": "scrub",
        "author_suffix": "scrub",
        "author_affiliations": "scrub",
        "author_orcid": "preserve",
        "author_block": "preserve",
        "author_email": "hash",
        "source_author_ids": "preserve",
    },
    "specter": {"paper_id": "preserve"},
}
_ARROW_COUNT_FIELDS = {
    "signatures": "signature_arrow_values",
    "papers": "paper_arrow_values",
    "paper_authors": "paper_author_arrow_values",
}


def _validate_arrow_email_policy() -> None:
    for table, columns in _contract_tables().items():
        strings = {col["name"] for col in columns if col["datatype"] in {"string", "list<string>"}}
        classified = _ARROW_EMAIL_POLICY.get(table, {}).keys()
        if strings != classified:
            raise ValueError(
                f"Arrow email policy differs from the contract for {table}: {sorted(strings ^ classified)}"
            )


def _redact_arrow(path: Path, destination: Path, *, scrub_free_text: bool) -> int:
    changed = 0
    with pa.memory_map(str(path), "r") as source:
        reader = pa.ipc.open_file(source)
        policies = _ARROW_EMAIL_POLICY[path.stem]
        if path.stem == "signatures" and "affiliations" in reader.schema.names:
            policies = {**policies, "affiliations": "scrub"}
        columns = []
        for index, field in enumerate(reader.schema):
            if not _type_contains_string(field.type):
                continue
            if field.name not in policies:
                raise ValueError(f"Unclassified Arrow string column {path.name}:{field.name}")
            action = policies[field.name]
            if action == "hash" or (action == "scrub" and scrub_free_text):
                columns.append((index, field, action))
        if not columns:
            return 0
        with pa.OSFile(str(destination), "wb") as sink, pa.ipc.new_file(sink, reader.schema) as writer:
            for index in range(reader.num_record_batches):
                batch = reader.get_batch(index)
                for col_idx, field, action in columns:
                    if action == "hash":
                        before = batch.column(col_idx).to_pylist()
                        after = [hash_feature_email(value) for value in before]
                        col_changed = sum(a != b for a, b in zip(before, after, strict=True))
                    else:
                        after, col_changed = _scrub_arrow_string_or_list(batch.column(col_idx), field)
                    changed += col_changed
                    batch = batch.set_column(col_idx, field, pa.array(after, type=field.type))
                writer.write_batch(batch)
    return changed


def _redact_signature(record: Any, *, scrub_free_text: bool) -> int:
    if not isinstance(record, dict) or not isinstance(info := record.get("author_info"), dict):
        return 0
    changed = 0
    for field in ("email", "emails"):
        if field in info:
            before = info[field]
            after = [hash_feature_email(v) for v in before] if isinstance(before, list) else hash_feature_email(before)
            changed += before != after
            info[field] = after
    if scrub_free_text:
        for field in ("affiliations", "affiliation"):
            before = info.get(field)
            if isinstance(before, list):
                after = [scrub_text_emails(v) if isinstance(v, str) else v for v in before]
            elif isinstance(before, str):
                after = scrub_text_emails(before)
            else:
                continue
            changed += before != after
            info[field] = after
    return changed


def _redact_paper(record: Any) -> int:
    if not isinstance(record, dict):
        return 0
    changed = 0
    for field in ("title", "abstract"):
        before = record.get(field)
        if isinstance(before, str) and (after := scrub_text_emails(before)) != before:
            changed += 1
            record[field] = after
    for author in record.get("authors") or ():
        name = author.get("author_name") if isinstance(author, dict) else None
        if isinstance(name, str) and (cleaned := scrub_text_emails(name)) != name:
            changed += 1
            author["author_name"] = cleaned
    return changed


def _redact_json(path: Path, destination: Path, *, redact_record: Callable[[Any], int]) -> int:
    with path.open("rb") as source:
        records = ijson.kvitems(source, "", use_float=True)
        changed = 0
        with destination.open("w", encoding="utf-8", newline="\n") as output:
            output.write("{")
            for index, (key, record) in enumerate(records):
                changed += redact_record(record)
                if index:
                    output.write(",")
                output.write(json.dumps(key) + ":" + json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            output.write("}\n")
    return changed


def _replace_redacted(path: Path, redact: Callable[[Path, Path], int]) -> int:
    """Replace the file only after redaction succeeds and its input handles close."""
    temporary = _atomic_temp_path(path)
    try:
        changed = redact(path, temporary)
        if changed:
            temporary.replace(path)
        return changed
    finally:
        temporary.unlink(missing_ok=True)


_TABLE_INDEX_KEYS = {"signatures": "signature_id", "papers": "paper_id", "paper_authors": "paper_id"}


def _refresh_arrow_dataset_manifest(directory: Path, changed_tables: Collection[str]) -> bool:
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = manifest.get("paths", {})
    files = manifest.setdefault("files", {})
    updated = False
    for table in changed_tables:
        if table not in paths:
            continue
        table_path = directory / paths[table]
        index_name = f"{table}_batch_index"
        if index_name in paths:
            # A rewritten table invalidates its lookup index, so rebuild it with the table.
            index_path = directory / paths[index_name]
            write_arrow_batch_lookup_index(
                table_path, index_path, key_column=_TABLE_INDEX_KEYS[table], table_name=table, overwrite=True
            )
            files[index_name] = {"byte_count": index_path.stat().st_size, "sha256": sha256_file(index_path)}
        files[table] = {"byte_count": table_path.stat().st_size, "sha256": sha256_file(table_path)}
        updated = True
    if updated:
        _write_json(manifest_path, manifest)
    return updated


def _refresh_source_inventory(source_root: Path, modified_paths: list[Path]) -> None:
    """Update SHA-256 entries in ``source/corrected_sources/manifest.json`` after source edits."""
    inventory_path = source_root / "corrected_sources" / "manifest.json"
    if not modified_paths or not inventory_path.is_file():
        return
    payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    files = payload.get("files")
    if not isinstance(files, dict):
        return
    dirty = False
    for path in modified_paths:
        rel = path.relative_to(source_root).as_posix()
        if rel in files:
            files[rel] = sha256_file(path)
            dirty = True
    if dirty:
        _write_json(inventory_path, payload)


def redact_source_tree(source_root: Path, *, scrub_free_text: bool = True) -> dict[str, int]:
    """Redact emails once at intake across JSON and Arrow files under ``source_root``.

    Hashes structured ``email`` / ``emails`` / ``author_email`` fields while preserving
    normalized pairwise equality, and optionally scrubs plaintext email mentions from
    JSON free text and classified Arrow text. Refreshes any sibling Arrow
    manifests, the batch lookup index of each rewritten table, and the
    ``corrected_sources/manifest.json`` inventory when ``source_root`` holds one.
    """
    _validate_arrow_email_policy()
    source_root = source_root.resolve()
    counts = {
        "signature_json_fields": 0,
        "paper_json_fields": 0,
        "signature_arrow_values": 0,
        "paper_arrow_values": 0,
        "paper_author_arrow_values": 0,
    }
    arrow_dirs: dict[Path, set[str]] = {}
    modified: list[Path] = []
    redact_signature = partial(_redact_signature, scrub_free_text=scrub_free_text)
    for path in sorted(source_root.rglob("*")):
        if not path.is_file():
            continue
        name = path.name
        if name == "signatures.json" or name.endswith("_signatures.json"):
            redact = partial(_redact_json, redact_record=redact_signature)
            key = "signature_json_fields"
        elif scrub_free_text and (name == "papers.json" or name.endswith("_papers.json")):
            redact = partial(_redact_json, redact_record=_redact_paper)
            key = "paper_json_fields"
        elif path.suffix == ".arrow" and path.stem in _ARROW_EMAIL_POLICY:
            redact = partial(_redact_arrow, scrub_free_text=scrub_free_text)
            key = _ARROW_COUNT_FIELDS.get(path.stem, f"{path.stem}_arrow_values")
        else:
            continue
        changed = _replace_redacted(path, redact)
        if changed:
            counts[key] = counts.get(key, 0) + changed
            modified.append(path)
            if path.suffix == ".arrow":
                arrow_dirs.setdefault(path.parent, set()).add(path.stem)
    for directory, tables in sorted(arrow_dirs.items()):
        if _refresh_arrow_dataset_manifest(directory, sorted(tables)):
            # The refresh rewrote the manifest and the rewritten tables' lookup indexes.
            paths = json.loads((directory / "manifest.json").read_text(encoding="utf-8")).get("paths", {})
            modified.append(directory / "manifest.json")
            modified += [
                directory / paths[f"{table}_batch_index"] for table in tables if f"{table}_batch_index" in paths
            ]
    _refresh_source_inventory(source_root, modified)
    return counts


def _type_contains_string(ftype: pa.DataType) -> bool:
    if pa.types.is_string(ftype) or pa.types.is_large_string(ftype) or pa.types.is_string_view(ftype):
        return True
    if pa.types.is_dictionary(ftype):
        return _type_contains_string(ftype.value_type)
    if pa.types.is_list(ftype) or pa.types.is_large_list(ftype) or pa.types.is_fixed_size_list(ftype):
        return _type_contains_string(ftype.value_type)
    if pa.types.is_struct(ftype):
        return any(_type_contains_string(field.type) for field in ftype)
    if pa.types.is_map(ftype):
        return _type_contains_string(ftype.key_type) or _type_contains_string(ftype.item_type)
    return False


def _type_contains_text(ftype: pa.DataType) -> bool:
    """Whether an Arrow type can hold text the scan must read: strings and binary, nested or not."""
    if pa.types.is_binary(ftype) or pa.types.is_large_binary(ftype) or pa.types.is_fixed_size_binary(ftype):
        return True
    if pa.types.is_binary_view(ftype):
        return True
    if _type_contains_string(ftype):
        return True
    if pa.types.is_dictionary(ftype):
        return _type_contains_text(ftype.value_type)
    if pa.types.is_list(ftype) or pa.types.is_large_list(ftype) or pa.types.is_fixed_size_list(ftype):
        return _type_contains_text(ftype.value_type)
    if pa.types.is_struct(ftype):
        return any(_type_contains_text(field.type) for field in ftype)
    if pa.types.is_map(ftype):
        return _type_contains_text(ftype.key_type) or _type_contains_text(ftype.item_type)
    return False


def _scan_tokens(text: str) -> list[tuple[str, str]]:
    """Find plaintext emails and retired email tokens."""
    findings = [("email", token) for token in text_email_findings(text)]
    if "s2e1:" in text:
        findings.append(("former_email_token", "s2e1:"))
    return findings


def _unreadable_arrow_type(ftype: pa.DataType) -> bool:
    """Whether a column type (or a nested child) is one the value walk does not read."""
    for predicate in ("is_union", "is_run_end_encoded", "is_list_view", "is_large_list_view"):
        check = getattr(pa.types, predicate, None)
        if check is not None and check(ftype):
            return True
    if pa.types.is_dictionary(ftype):
        return _unreadable_arrow_type(ftype.value_type)
    if pa.types.is_list(ftype) or pa.types.is_large_list(ftype) or pa.types.is_fixed_size_list(ftype):
        return _unreadable_arrow_type(ftype.value_type)
    if pa.types.is_struct(ftype):
        return any(_unreadable_arrow_type(field.type) for field in ftype)
    if pa.types.is_map(ftype):
        return _unreadable_arrow_type(ftype.key_type) or _unreadable_arrow_type(ftype.item_type)
    return False


def _masked(text: str) -> str:
    """Return ``text`` (a path or location) with any address replaced, for safe reporting."""
    return scrub_text_emails(text) or text


def _add_findings(
    findings: list[dict[str, str]],
    tokens: list[tuple[str, str]],
    *,
    rel_path: str,
    location: str,
    max_findings: int,
) -> None:
    for kind, token in tokens:
        if len(findings) >= max_findings:
            return
        masked_location = _masked(location)
        findings.append(
            {
                "path": _masked(rel_path),
                "location": masked_location if kind == "email" else f"{masked_location} ({kind})",
                # A short digest identifies the match without printing the address.
                "match_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest()[:12],
            }
        )


def _scan_nested_python_value(
    value: Any,
    *,
    rel_path: str,
    location: str,
    findings: list[dict[str, str]],
    max_findings: int,
) -> None:
    if value is None or len(findings) >= max_findings:
        return
    if isinstance(value, str):
        _add_findings(findings, _scan_tokens(value), rel_path=rel_path, location=location, max_findings=max_findings)
    elif isinstance(value, bytes):
        _scan_nested_python_value(
            value.decode("utf-8", errors="ignore"),
            rel_path=rel_path,
            location=location,
            findings=findings,
            max_findings=max_findings,
        )
    elif isinstance(value, list | tuple):
        for item in value:
            _scan_nested_python_value(
                item, rel_path=rel_path, location=location, findings=findings, max_findings=max_findings
            )
            if len(findings) >= max_findings:
                return
    elif isinstance(value, dict):
        for key, nested in value.items():
            for part in (key, nested):
                _scan_nested_python_value(
                    part, rel_path=rel_path, location=location, findings=findings, max_findings=max_findings
                )
                if len(findings) >= max_findings:
                    return


def _nested_fields(field: pa.Field) -> Iterator[pa.Field]:
    """Yield ``field`` and every child field of its nested type."""
    yield field
    ftype = field.type
    if pa.types.is_struct(ftype):
        for child in ftype:
            yield from _nested_fields(child)
    elif pa.types.is_list(ftype) or pa.types.is_large_list(ftype) or pa.types.is_fixed_size_list(ftype):
        yield from _nested_fields(ftype.value_field)
    elif pa.types.is_map(ftype):
        yield from _nested_fields(ftype.key_field)
        yield from _nested_fields(ftype.item_field)


def _scan_schema_metadata(schema: pa.Schema, rel_path: str, findings: list[dict[str, str]], max_findings: int) -> None:
    """Scan schema metadata, every (nested) field name and field metadata, which table scans do not visit."""
    if schema.metadata:
        _scan_nested_python_value(
            dict(schema.metadata),
            rel_path=rel_path,
            location="schema_metadata",
            findings=findings,
            max_findings=max_findings,
        )
    for top in schema:
        for field in _nested_fields(top):
            _scan_nested_python_value(
                field.name, rel_path=rel_path, location="field name", findings=findings, max_findings=max_findings
            )
            if field.metadata:
                _scan_nested_python_value(
                    dict(field.metadata),
                    rel_path=rel_path,
                    location="field metadata",
                    findings=findings,
                    max_findings=max_findings,
                )


def _scan_arrow_batch(
    batch: pa.RecordBatch, rel_path: str, findings: list[dict[str, str]], max_findings: int, *, strict: bool
) -> None:
    for col_idx, field in enumerate(batch.schema):
        if len(findings) >= max_findings:
            return
        if strict and _unreadable_arrow_type(field.type):
            findings.append(
                {
                    "path": _masked(rel_path),
                    "location": _masked(f"unreadable column type:{field.name}"),
                    "match_sha256": "",
                }
            )
            continue
        if not _type_contains_text(field.type):
            continue
        col = batch.column(col_idx)
        # For dictionary-encoded string columns, scanning the unique dictionary is both faster and complete.
        if pa.types.is_dictionary(field.type):
            values = col.dictionary.to_pylist()
        else:
            values = col.to_pylist()
        location = _masked(f"column:{field.name}")
        for value in values:
            _scan_nested_python_value(
                value, rel_path=rel_path, location=location, findings=findings, max_findings=max_findings
            )
            if len(findings) >= max_findings:
                return


def _scan_text_stream(
    chunks: Iterator[str], *, rel_path: str, json_like: bool, findings: list[dict[str, str]], max_findings: int
) -> None:
    """Scan text in overlapping windows with both detectors."""
    tail = ""
    seen: set[tuple[str, str]] = set()
    overlap = _TEXT_SCAN_OVERLAP_CHARS
    for chunk_index, chunk in enumerate(chunks):
        if len(findings) >= max_findings:
            return
        window = tail + chunk
        scan_window = _JSON_ESCAPED_AT_RE.sub("@", window) if json_like else window
        for item in _scan_tokens(scan_window):
            # Overlapping windows can see one match twice; report it once.
            if item in seen:
                continue
            seen.add(item)
            _add_findings(
                findings, [item], rel_path=rel_path, location=f"chunk:{chunk_index}", max_findings=max_findings
            )
        tail = window[-overlap:]


def _read_chunks(stream: Any) -> Iterator[str]:
    while chunk := stream.read(_TEXT_SCAN_CHUNK_CHARS):
        yield chunk


_TEXT_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def _text_encoding(head: bytes) -> str:
    """Pick the encoding of a text file from its first bytes: a byte-order mark, else NUL layout."""
    for bom, encoding in _TEXT_BOMS:
        if head.startswith(bom):
            return encoding
    if len(head) >= 4 and head.count(0) * 4 >= len(head):
        # Mostly-ASCII UTF-16/32 without a byte-order mark: NUL bytes sit at fixed offsets.
        def nul_share(offset: int, step: int) -> float:
            sample = head[offset::step]
            return sample.count(0) / max(len(sample), 1)

        if min(nul_share(1, 4), nul_share(2, 4), nul_share(3, 4)) > 0.9:
            return "utf-32-le"
        if min(nul_share(0, 4), nul_share(1, 4), nul_share(2, 4)) > 0.9:
            return "utf-32-be"
        return "utf-16-le" if nul_share(1, 2) >= nul_share(0, 2) else "utf-16-be"
    return "utf-8"


def _scan_text_handle(
    handle: Any, *, rel_path: str, json_like: bool, findings: list[dict[str, str]], max_findings: int, strict: bool
) -> None:
    """Decode a binary text handle as its encoding and scan it; undecodable text is a strict finding."""
    head = handle.read(4096)
    handle.seek(0)
    encoding = _text_encoding(head)
    stream = io.TextIOWrapper(handle, encoding=encoding, errors="strict" if strict else "replace", newline="")
    try:
        _scan_text_stream(
            _read_chunks(stream), rel_path=rel_path, json_like=json_like, findings=findings, max_findings=max_findings
        )
    except UnicodeDecodeError:
        findings.append({"path": _masked(rel_path), "location": f"undecodable {encoding} text", "match_sha256": ""})
    finally:
        stream.detach()


def _read_byte_chunks(handle: Any, size: int) -> Iterator[str]:
    """Decode ``size`` bytes from ``handle`` in chunks; a split character only costs one window's overlap."""
    remaining = size
    while remaining > 0:
        chunk = handle.read(min(remaining, _TEXT_SCAN_CHUNK_CHARS))
        if not chunk:
            return
        remaining -= len(chunk)
        yield chunk.decode("utf-8", errors="ignore")


def _scan_binary_index(
    path: Path, rel_path: str, findings: list[dict[str, str]], max_findings: int, *, strict: bool
) -> None:
    """Scan a binary index by its layout: lookup indexes hold no text; name-count indexes hold a name blob.

    Decoding the whole file would turn packed integers and floats (0x40 is "@") into false matches.
    """
    with path.open("rb") as handle:
        header = handle.read(_NAME_COUNTS_INDEX_HEADER_STRUCT.size)
        magic = header[:8]
        if magic == _ARROW_BATCH_LOOKUP_INDEX_MAGIC:
            return  # Counts, key hashes and batch numbers only.
        if magic == _NAME_COUNTS_INDEX_MAGIC and len(header) == _NAME_COUNTS_INDEX_HEADER_STRUCT.size:
            _magic, _records, blob_offset, blob_size = _NAME_COUNTS_INDEX_HEADER_STRUCT.unpack(header)
            handle.seek(blob_offset)
            _scan_text_stream(
                _read_byte_chunks(handle, blob_size),
                rel_path=rel_path,
                json_like=False,
                findings=findings,
                max_findings=max_findings,
            )
            return
    if strict:
        findings.append({"path": _masked(rel_path), "location": "unclassified binary index", "match_sha256": ""})


# Globals a pickle of strings and NumPy arrays needs; anything else is not loaded.
_PICKLE_ALLOWED_GLOBALS = frozenset(
    {
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("collections", "OrderedDict"),
    }
)


class _ArrayOnlyUnpickler(pickle.Unpickler):
    """Load only containers, strings and NumPy arrays, so scanning a pickle runs no other code."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _PICKLE_ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"global {module}.{name} is not allowed")
        return super().find_class(module, name)


def _pickle_text_values(value: Any) -> Iterator[Any]:
    """Yield the strings, bytes and mapping keys inside a loaded pickle; numeric arrays yield nothing."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "USO":
            for item in value.ravel().tolist():
                yield from _pickle_text_values(item)
    elif isinstance(value, str | bytes):
        yield value
    elif isinstance(value, dict):
        for key, nested in value.items():
            yield from _pickle_text_values(key)
            yield from _pickle_text_values(nested)
    elif isinstance(value, list | tuple | set | frozenset):
        for item in value:
            yield from _pickle_text_values(item)


def _scan_pickle(path: Path, rel_path: str, findings: list[dict[str, str]], max_findings: int, *, strict: bool) -> None:
    """Scan every string, key and text array element in a pickle of containers and NumPy arrays.

    Numeric array payloads are skipped, so packed floats (0x40 is "@") cannot make false matches.
    A pickle that needs any other global is not loaded and, in strict mode, is a finding.
    """
    try:
        with path.open("rb") as handle:
            loaded = _ArrayOnlyUnpickler(handle).load()
    except pickle.UnpicklingError:
        if strict:
            findings.append({"path": _masked(rel_path), "location": "unreadable pickle", "match_sha256": ""})
        return
    for value in _pickle_text_values(loaded):
        _scan_nested_python_value(
            value, rel_path=rel_path, location="pickle value", findings=findings, max_findings=max_findings
        )
        if len(findings) >= max_findings:
            return


def _scan_npz(path: Path, rel_path: str, findings: list[dict[str, str]], max_findings: int, *, strict: bool) -> None:
    """Scan member names and text arrays of an NPZ archive; numeric arrays hold no text.

    The archive loads without pickle, so an object array is unreadable and, in strict mode, a finding.
    """
    try:
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                _add_findings(
                    findings, _scan_tokens(name), rel_path=rel_path, location="npz member", max_findings=max_findings
                )
                array = archive[name]
                if array.dtype.kind in "US":
                    for value in array.ravel().tolist():
                        _scan_nested_python_value(
                            value, rel_path=rel_path, location="npz value", findings=findings, max_findings=max_findings
                        )
                elif array.dtype.kind not in "biuf" and strict:
                    findings.append({"path": _masked(rel_path), "location": "unreadable npz", "match_sha256": ""})
                if len(findings) >= max_findings:
                    return
    except (OSError, ValueError, zipfile.BadZipFile):
        if strict:
            findings.append({"path": _masked(rel_path), "location": "unreadable npz", "match_sha256": ""})


def _scan_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _TEXT_SCAN_SUFFIXES or suffix == ".lgb":  # LightGBM models are text.
        return "text"
    if suffix == ".arrow":
        return "arrow"
    if suffix == ".parquet":
        return "parquet"
    if suffix == ".gz":
        return "gzip"
    if suffix == ".bin":
        return "binary_index"
    if suffix == ".pkl":
        return "pickle"
    if suffix == ".npz":
        return "npz"
    return "unclassified"


def _scan_file(path: Path, rel_path: str, findings: list[dict[str, str]], max_findings: int, *, strict: bool) -> None:
    kind = _scan_kind(path)
    if kind == "text":
        with path.open("rb") as handle:
            _scan_text_handle(
                handle,
                rel_path=rel_path,
                json_like=path.suffix.lower() in {".json", ".jsonl"},
                findings=findings,
                max_findings=max_findings,
                strict=strict,
            )
    elif kind == "binary_index":
        _scan_binary_index(path, rel_path, findings, max_findings, strict=strict)
    elif kind == "pickle":
        _scan_pickle(path, rel_path, findings, max_findings, strict=strict)
    elif kind == "npz":
        _scan_npz(path, rel_path, findings, max_findings, strict=strict)
    elif kind == "gzip":
        # Decompressed members are scanned as text; a compressed Arrow or Parquet file is rejected in strict mode.
        inner_suffix = Path(path.stem).suffix.lower()
        if strict and inner_suffix not in _TEXT_SCAN_SUFFIXES:
            findings.append(
                {"path": _masked(rel_path), "location": "unclassified compressed member", "match_sha256": ""}
            )
            return
        with gzip.open(path, "rb") as handle:
            _scan_text_handle(
                handle,
                rel_path=rel_path,
                json_like=inner_suffix in {".json", ".jsonl"},
                findings=findings,
                max_findings=max_findings,
                strict=strict,
            )
    elif kind == "arrow":
        with pa.memory_map(str(path), "r") as source:
            reader = pa.ipc.open_file(source)
            _scan_schema_metadata(reader.schema, rel_path, findings, max_findings)
            for batch_index in range(reader.num_record_batches):
                _scan_arrow_batch(reader.get_batch(batch_index), rel_path, findings, max_findings, strict=strict)
                if len(findings) >= max_findings:
                    return
    elif kind == "parquet":
        parquet = pq.ParquetFile(path)
        _scan_schema_metadata(parquet.schema_arrow, rel_path, findings, max_findings)
        for batch in parquet.iter_batches():
            _scan_arrow_batch(batch, rel_path, findings, max_findings, strict=strict)
            if len(findings) >= max_findings:
                return
    elif strict:
        findings.append({"path": _masked(rel_path), "location": "unclassified file type", "match_sha256": ""})


def scan_tree_for_plaintext_emails(
    root: Path,
    *,
    max_findings: int = 20,
    strict: bool = False,
) -> list[dict[str, str]]:
    """Scan every file under ``root`` for plaintext emails and retired email tokens.

    Both email detectors cover file names, JSON and other text (including JSON-escaped at-signs), gzip members,
    Arrow and Parquet columns of any nested string type, and their schema and field metadata,
    LightGBM text models, the strings and text arrays stored in pickles and NPZ archives, and the
    name blob of name-count indexes (Arrow lookup indexes hold no text). With ``strict``, any file type outside that
    inventory, undecodable text, and Arrow column types the walk cannot read are findings, so
    publication cannot ship unread content. Findings carry a short hash of the match, never the address.
    """
    root = root.resolve()
    findings: list[dict[str, str]] = []
    for path in sorted(root.rglob("*")):
        if len(findings) >= max_findings:
            break
        rel_path = path.relative_to(root).as_posix()
        _add_findings(
            findings, _scan_tokens(rel_path), rel_path=rel_path, location="file name", max_findings=max_findings
        )
        if path.is_file():
            _scan_file(path, rel_path, findings, max_findings, strict=strict)
    return findings
