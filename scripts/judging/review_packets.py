"""Sanitize, validate, and render blind review packets.

Enforces strict field allowlists (raw paper metadata only — never ``signature_id``,
``paper_id``, ``author_id``, predicted cluster summaries, ORCIDs, scores, ranks, model
names, or ground-truth flags), flattens author lists to plain strings, scrubs incidental
ORCIDs and emails, and keeps the private answer key outside the packet tree.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Any

from s2and.consts import PLACEHOLDER_YEARS, normalize_paper_year
from s2and.text import ORCID_DASH_CLASS, ORCID_PATTERN, normalize_orcid
from scripts.common.email_redaction import scrub_text_emails, text_email_findings

ORCID_REDACTED_TOKEN = "[ORCID_REDACTED]"
# Note: signature_id and paper_id are intentionally EXCLUDED from blind payloads (kept only in answer_key)
# so synthetic prefixes like visibleq:/visiblep:/qian___ can never leak to judges.
ALLOWED_PAPER_ITEM_FIELDS = frozenset(
    {
        "title",
        "abstract",
        "venue",
        "year",
        "authors",
        "author_name",
        "affiliations",
        "coauthors",
    }
)
ALLOWED_PAIR_RECORD_FIELDS = frozenset({"item_id", "block_key", "paper_a", "paper_b"})
ALLOWED_LINKER_CANDIDATE_FIELDS = frozenset({"candidate_slot", "exemplars"})
ALLOWED_LINKER_RECORD_FIELDS = frozenset({"item_id", "block_key", "query", "candidates"})

# Matches hyphenated, Unicode-dash, space-separated, and compact 16-char ORCIDs.
_BROAD_ORCID_RE = re.compile(
    rf"(?i)(?<![0-9x])"
    rf"[0-9]{{4}}[{ORCID_DASH_CLASS}\s]?"
    rf"[0-9]{{4}}[{ORCID_DASH_CLASS}\s]?"
    rf"[0-9]{{4}}[{ORCID_DASH_CLASS}\s]?"
    rf"[0-9]{{3}}[0-9x](?![0-9x])"
)
_FORBIDDEN_KEY_SUBSTRINGS = (
    "orcid",
    "score",
    "prob",
    "rank",
    "cluster",
    "model",
    "label",
    "gold",
    "control",
    "summary",
    "margin",
    "gate",
    "action",
    "eps",
    "truth",
    "pred",
    "source_model",
    "winner",
    "author_id",
    "signature_id",
    "paper_id",
    "decision",
    "identity",
)


def _contains_valid_orcid(text: str) -> bool:
    for pattern in (ORCID_PATTERN, _BROAD_ORCID_RE):
        for match in pattern.finditer(text):
            compact = re.sub(r"\s+", "", match.group(0))
            if normalize_orcid(compact) is not None:
                return True
    return False


def scrub_text_orcids(value: str) -> str:
    """Replace any valid ISO-7064 ORCID (hyphenated, Unicode-dash, spaced, or compact) with a neutral token."""

    def _replace(match: re.Match[str]) -> str:
        compact = re.sub(r"\s+", "", match.group(0))
        return ORCID_REDACTED_TOKEN if normalize_orcid(compact) is not None else match.group(0)

    return _BROAD_ORCID_RE.sub(_replace, value)


def _clean_text(value: str) -> str:
    scrubbed = scrub_text_emails(value) or ""
    return scrub_text_orcids(scrubbed)


def _flatten_author_entry(entry: Any) -> str | None:
    """Extract only a plain author name string from an author list item (stripping IDs/ORCIDs)."""
    if isinstance(entry, str):
        text = _clean_text(entry).strip()
        return text or None
    if isinstance(entry, Mapping):
        for key in ("author_name", "name"):
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                return _clean_text(val).strip()
        return None
    return None


def sanitize_paper_item(raw: Mapping[str, Any], *, max_abstract_chars: int = 1200) -> dict[str, Any]:
    """Extract only allowlisted raw paper metadata fields as strict scalars or lists of strings."""
    clean: dict[str, Any] = {}
    for key in sorted(ALLOWED_PAPER_ITEM_FIELDS):
        if key not in raw:
            continue
        value = raw[key]
        if value is None:
            clean[key] = None
        elif key in {"authors", "coauthors"}:
            if isinstance(value, list):
                names = [name for item in value if (name := _flatten_author_entry(item)) is not None]
                clean[key] = names
            elif isinstance(value, str):
                clean[key] = [_clean_text(value)]
            else:
                clean[key] = []
        elif key == "affiliations":
            if isinstance(value, list):
                clean[key] = [_clean_text(item) for item in value if isinstance(item, str) and item.strip()]
            elif isinstance(value, str):
                clean[key] = [_clean_text(value)] if value.strip() else []
            else:
                clean[key] = []
        elif key == "year":
            if isinstance(value, int) and not isinstance(value, bool):
                clean[key] = normalize_paper_year(value)
            elif isinstance(value, str) and value.strip().isdigit():
                clean[key] = normalize_paper_year(int(value.strip()))
            else:
                clean[key] = None
        elif isinstance(value, str):
            text = _clean_text(value)
            if key == "abstract" and len(text) > max_abstract_chars:
                text = text[:max_abstract_chars].rstrip() + "..."
            clean[key] = text
        else:
            clean[key] = _clean_text(str(value))
    return clean


def _scan_blind_value(value: Any, *, path: str, violations: list[str], allow_nested_dicts: bool = True) -> None:
    if isinstance(value, Mapping):
        if not allow_nested_dicts:
            violations.append(f"{path}: unexpected nested mapping inside blind leaf list")
            return
        for key, nested in value.items():
            key_str = str(key)
            key_lower = key_str.lower()
            if any(token in key_lower for token in _FORBIDDEN_KEY_SUBSTRINGS):
                violations.append(f"{path}.{key_str}: forbidden key")
            _scan_blind_value(nested, path=f"{path}.{key_str}", violations=violations, allow_nested_dicts=True)
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _scan_blind_value(item, path=f"{path}[{idx}]", violations=violations, allow_nested_dicts=allow_nested_dicts)
    elif isinstance(value, str):
        if _contains_valid_orcid(value):
            violations.append(f"{path}: ORCID pattern found in blind packet text")
        # Both detectors, with no at-sign prefilter: bracketed forms such as "[at]" carry none.
        if text_email_findings(value):
            violations.append(f"{path}: plaintext email found in blind packet text")


def _validate_paper_item(item: Any, *, prefix: str, violations: list[str]) -> None:
    if not isinstance(item, Mapping):
        violations.append(f"{prefix}: expected mapping")
        return
    extra = sorted(set(item) - ALLOWED_PAPER_ITEM_FIELDS)
    if extra:
        violations.append(f"{prefix}: disallowed item keys {extra}")
    for key, val in item.items():
        if key in {"authors", "coauthors", "affiliations"}:
            if val is not None:
                if not isinstance(val, list) or any(not isinstance(elem, str) for elem in val):
                    violations.append(f"{prefix}.{key}: must be a list of plain strings")
        elif key == "year":
            if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
                violations.append(f"{prefix}.year: must be an integer or None")
            elif val in PLACEHOLDER_YEARS:
                violations.append(f"{prefix}.year: replace a corpus placeholder with None")
        elif val is not None and not isinstance(val, str):
            violations.append(f"{prefix}.{key}: must be a plain string or None")
    _scan_blind_value(item, path=prefix, violations=violations, allow_nested_dicts=True)


def validate_blind_packet_records(records: Sequence[Mapping[str, Any]], *, packet_type: str) -> list[str]:
    """Validate that blind packet records obey the strict allowlist and leak zero side-channel info."""
    if packet_type not in {"pair", "linker"}:
        raise ValueError(f"Unsupported packet_type: {packet_type!r}")
    violations: list[str] = []
    allowed_top = ALLOWED_PAIR_RECORD_FIELDS if packet_type == "pair" else ALLOWED_LINKER_RECORD_FIELDS
    for idx, record in enumerate(records):
        prefix = f"records[{idx}]"
        extra_top = sorted(set(record) - allowed_top)
        if extra_top:
            violations.append(f"{prefix}: disallowed top-level keys {extra_top}")
        if packet_type == "pair":
            _validate_paper_item(record.get("paper_a"), prefix=f"{prefix}.paper_a", violations=violations)
            _validate_paper_item(record.get("paper_b"), prefix=f"{prefix}.paper_b", violations=violations)
        else:
            _validate_paper_item(record.get("query"), prefix=f"{prefix}.query", violations=violations)
            candidates = record.get("candidates")
            if not isinstance(candidates, list):
                violations.append(f"{prefix}.candidates: expected list")
            else:
                for c_idx, cand in enumerate(candidates):
                    if not isinstance(cand, Mapping):
                        violations.append(f"{prefix}.candidates[{c_idx}]: expected mapping")
                        continue
                    extra_c = sorted(set(cand) - ALLOWED_LINKER_CANDIDATE_FIELDS)
                    if extra_c:
                        violations.append(f"{prefix}.candidates[{c_idx}]: disallowed candidate keys {extra_c}")
                    exemplars = cand.get("exemplars", [])
                    if not isinstance(exemplars, list):
                        violations.append(f"{prefix}.candidates[{c_idx}].exemplars: expected list")
                        continue
                    for e_idx, exemplar in enumerate(exemplars):
                        _validate_paper_item(
                            exemplar,
                            prefix=f"{prefix}.candidates[{c_idx}].exemplars[{e_idx}]",
                            violations=violations,
                        )
        _scan_blind_value(record, path=prefix, violations=violations)
    return violations


def render_author_pair_package(records: Sequence[Mapping[str, Any]], *, private_ids: Collection[str]) -> str:
    """Render validated author evidence as one blind Markdown package."""
    if violations := validate_blind_packet_records(records, packet_type="linker"):
        raise ValueError("\n".join(violations))
    secret = (
        re.compile(r"(?<![\w-])(?:" + "|".join(map(re.escape, sorted(private_ids))) + r")(?![\w-])")
        if private_ids
        else None
    )
    lines = [
        "# Author identity judging package",
        "",
        "Compare the author in Record A with the author represented by Group B.",
        "Choose Cannot tell when the evidence is insufficient or Group B contains multiple people.",
        "",
        "Return one JSON line per item with its number in `item`,",
        "`same`, `different`, or `cannot_tell` in `verdict`,",
        "and `high`, `medium`, or `low` in `confidence`.",
        "",
    ]
    for number, record in enumerate(records, 1):
        lines.extend([f"## Item {number}", ""])
        for heading, papers in (
            ("Record A", [record["query"]]),
            ("Group B", record["candidates"][0]["exemplars"]),
        ):
            lines.extend([f"### {heading}", ""])
            for paper in papers:
                for field, value in paper.items():
                    if value is None or value == []:
                        continue
                    text = " · ".join(value) if isinstance(value, list) else str(value)
                    if secret is not None and isinstance(value, (str, list)):
                        text = secret.sub("[ID_REDACTED]", text)
                    escaped = re.sub(r"([\\`*_[\]~|])", r"\\\1", escape(" ".join(text.split())))
                    lines.append(f"- **{field.replace('_', ' ').capitalize()}** {escaped}")
                lines.append("")
    return "\n".join(lines)


def resolve_answer_key_path(output_dir: Path, answer_key_path: Path | None) -> Path:
    """Resolve a fresh private key destination outside the blind directory."""
    resolved_out = output_dir.resolve()
    key_path = (
        (resolved_out.parent / f"{resolved_out.name}_answer_key.json")
        if answer_key_path is None
        else answer_key_path.resolve()
    )
    if key_path.is_relative_to(resolved_out):
        raise ValueError(
            f"Private answer_key_path ({key_path}) must be outside the blind packet directory ({resolved_out})"
        )
    if key_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing answer_key_path: {key_path}")
    return key_path
