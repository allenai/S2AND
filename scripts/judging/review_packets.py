"""Sanitize, validate, and render blind review packets.

Enforces strict field allowlists (raw paper metadata only — never ``signature_id``,
``paper_id``, ``author_id``, predicted cluster summaries, ORCIDs, scores, ranks, model
names, or ground-truth flags), flattens author lists to plain strings, scrubs incidental
ORCIDs and emails, and keeps the private answer key outside the packet tree.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from s2and._atomic_io import write_fresh_json
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.consts import PLACEHOLDER_YEARS, normalize_paper_year
from s2and.text import ORCID_DASH_CLASS, ORCID_PATTERN, normalize_orcid
from scripts.common.email_redaction import scrub_text_emails, text_email_findings
from scripts.common.identity_ledger import IdentityLedger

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
# Matches hyphenated, Unicode-dash, space-separated, and compact 16-char ORCIDs.
_BROAD_ORCID_RE = re.compile(
    rf"(?i)(?<![0-9x])"
    rf"[0-9]{{4}}[{ORCID_DASH_CLASS}\s]?"
    rf"[0-9]{{4}}[{ORCID_DASH_CLASS}\s]?"
    rf"[0-9]{{4}}[{ORCID_DASH_CLASS}\s]?"
    rf"[0-9]{{3}}[0-9x](?![0-9x])"
)


@dataclass(frozen=True)
class Question:
    """One private question. A target switch has two questions for the same decision."""

    block: str
    query_signature_id: str
    target_signature_ids: tuple[str, ...]
    shown_group_signature_ids: tuple[str, ...]
    stratum: str
    decision: int | None = None
    arm: str | None = None
    gold_verdict: str | None = None
    target_component: str | None = None

    @property
    def identity(self) -> tuple[str, ...]:
        """Treat a reversed single-paper question as the same display."""
        shown = self.shown_group_signature_ids
        query = self.query_signature_id
        if len(shown) == 1:
            return (self.block, *sorted((query, shown[0])))
        return (self.block, query, *sorted(shown))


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

    value = re.sub(r"(?i)\b(?:https?://)?(?:www\.)?orcid\.org/\S+", ORCID_REDACTED_TOKEN, value)
    return _BROAD_ORCID_RE.sub(_replace, value)


def clean_separators(value: str) -> str:
    """Remove non-JSON line separators without joining neighboring words."""
    return re.sub(r"[\u2028\u2029\x85\x0b\x0c]", " ", value)


def _clean_text(value: str) -> str:
    scrubbed = scrub_text_emails(clean_separators(value)) or ""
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
            if key == "abstract":
                # Release datasets hold a marker in place of a withheld abstract. It is not evidence.
                if text.strip() in {"", "Has Abstract"}:
                    continue
                if len(text) > max_abstract_chars:
                    text = text[:max_abstract_chars].rstrip() + "..."
            clean[key] = text
        else:
            clean[key] = _clean_text(str(value))
    return clean


def _validate_paper(paper: Mapping[str, Any]) -> None:
    """Allow only display fields with plain text, text lists or a known year."""
    if not paper.keys() <= ALLOWED_PAPER_ITEM_FIELDS:
        raise ValueError("Unexpected field in blind paper metadata")
    for field, value in paper.items():
        if value is None:
            continue
        if field == "year":
            if type(value) is not int or value in PLACEHOLDER_YEARS:
                raise ValueError("Expected a known year or None")
            continue
        if field in {"authors", "coauthors", "affiliations"}:
            if not isinstance(value, list):
                raise ValueError(f"Expected a list of names for {field}")
            values = value
        else:
            values = [value]
        for text in values:
            if not isinstance(text, str) or _contains_valid_orcid(text) or text_email_findings(text):
                raise ValueError(f"Unsafe text in {field} of a blind paper")


def render_author_pair_package(
    records: Sequence[tuple[dict[str, Any], list[dict[str, Any]]]], *, private_ids: Collection[str]
) -> str:
    """Render only a query paper and its displayed group, without any of the private question metadata."""
    # Numeric paper IDs and paper-position keys dominate a release packet. Use one
    # token lookup instead of trying every private identifier at every word boundary.
    ids = set(private_ids)
    exceptional = sorted(key for key in ids if not re.fullmatch(r"[\w-]+", key))
    extra = (
        re.compile(r"(?<![\w-])(?:" + "|".join(map(re.escape, exceptional)) + r")(?![\w-])") if exceptional else None
    )

    def redact(text: str) -> str:
        if extra is not None:
            text = extra.sub("[ID_REDACTED]", text)
        return re.sub(r"[\w-]+", lambda m: "[ID_REDACTED]" if m[0] in ids else m[0], text)

    lines = [
        "# Author identity judging package",
        "",
        "Compare the author in Record A with the author represented by Group B.",
        "Choose Cannot tell when the evidence is insufficient or Group B contains multiple people.",
        "",
        "Return one JSON line per item with its number in `item`,",
        "`same`, `different`, or `cannot_tell` in `verdict`,",
        "and `high`, `medium`, or `low` in `confidence`.",
        "Include the query surname and a short public evidence reference in `reason`.",
        "",
    ]
    for number, (query, shown) in enumerate(records, 1):
        lines.extend([f"## Item {number}", ""])
        for heading, papers in (("Record A", [query]), ("Group B", shown)):
            lines.extend([f"### {heading}", ""])
            for paper in papers:
                _validate_paper(paper)
                for field, value in paper.items():
                    if value is None or value == []:
                        continue
                    text = " · ".join(value) if isinstance(value, list) else str(value)
                    if isinstance(value, (str, list)):
                        text = redact(text)
                    # Quotes need no escape outside an HTML attribute; "O&#x27;Brien" only hinders the judge.
                    escaped = re.sub(r"([\\`*_[\]~|])", r"\\\1", escape(" ".join(text.split()), quote=False))
                    lines.append(f"- **{field.replace('_', ' ').capitalize()}** {escaped}")
                lines.append("")
    return "\n".join(lines)


def _display_byline(authors: list[tuple[int, str]], position: int | None) -> list[str]:
    """Keep the byline ends and the focal author's neighbors on consortium papers."""
    if len(authors) <= 40:
        return [name for _, name in authors]
    middle = next((i for i, (slot, _) in enumerate(authors) if slot == position), None)
    names = []
    skipped = 0
    for i, (_, name) in enumerate(authors):
        if i < 8 or i >= len(authors) - 8 or (middle is not None and abs(i - middle) <= 4):
            if skipped:
                names.append(f"… ({skipped} omitted) …")
                skipped = 0
            names.append(name)
        else:
            skipped += 1
    return names


def _paper_items(
    arrow: ArrowDataset, signature_ids: set[str], *, abbreviate_bylines: bool = False
) -> dict[str, dict[str, Any]]:
    def read_rows(key: str, id_column: str, ids: set[str], columns: list[str]) -> list[dict[str, Any]]:
        with arrow.use() as lease, lease.open_file(key) as file, pa.PythonFile(file, mode="r") as source:
            table = pa.ipc.open_file(source).read_all()
            table = table.select([column for column in columns if column in table.column_names])
            return table.filter(pc.field(id_column).isin(pa.array(sorted(ids), type=pa.string()))).to_pylist()

    names = ["author_first", "author_middle", "author_last", "author_suffix"]
    signatures = read_rows(
        "signatures",
        "signature_id",
        signature_ids,
        ["signature_id", "paper_id", *names, "author_affiliations", "author_position"],
    )
    if {row["signature_id"] for row in signatures} != signature_ids:
        raise ValueError("Frozen query or exemplar signatures are missing from the Arrow dataset")
    paper_ids = {row["paper_id"] for row in signatures}
    papers = {
        row["paper_id"]: row
        for row in read_rows("papers", "paper_id", paper_ids, ["paper_id", "title", "abstract", "venue", "year"])
    }
    authors: dict[str, list[tuple[int, str]]] = defaultdict(list)
    author_rows = read_rows("paper_authors", "paper_id", paper_ids, ["paper_id", "position", "author_name"])
    for row in sorted(author_rows, key=lambda row: (row["paper_id"], row["position"])):
        authors[row["paper_id"]].append((row["position"], row["author_name"]))
    return {
        row["signature_id"]: {
            **papers[row["paper_id"]],
            "signature_id": row["signature_id"],
            "authors": (
                _display_byline(authors[row["paper_id"]], row.get("author_position"))
                if abbreviate_bylines
                else [name for _, name in authors[row["paper_id"]]]
            ),
            "author_name": " ".join(row[field] for field in names if row[field]),
            "affiliations": row.get("author_affiliations"),
        }
        for row in signatures
    }


def _check_control_coverage(
    questions: Sequence[Question], records: Sequence[tuple[dict[str, Any], list[dict[str, Any]]]]
) -> None:
    """Require controls for hard displays and keep finer-grained warnings private."""
    sample: Counter[tuple[int, bool]] = Counter()
    controls: Counter[tuple[int, bool]] = Counter()
    for item, (query, group) in zip(questions, records, strict=True):
        counts = sample if item.gold_verdict is None else controls
        counts[len(group), any(query.get("affiliations") or [])] += 1
    if any(n >= 3 for n, _ in sample) and not any(n >= 3 for n, _ in controls):
        raise ValueError("The sample needs a verified control showing at least three target papers")
    if any(not aff for _, aff in sample) and not any(not aff for _, aff in controls):
        raise ValueError("The sample needs a verified control without a query affiliation")
    missing = sum(n for key, n in sample.items() if key not in controls)
    if missing:
        logging.getLogger(__name__).warning(
            "%d/%d new questions have no control with the same number of shown target papers and "
            "the same availability of a query affiliation. Check control difficulty before dispatch. "
            "Counts by (papers, affiliation present) for sample %s and controls %s",
            missing,
            sample.total(),
            dict(sorted(sample.items())),
            dict(sorted(controls.items())),
        )


def publish_package(
    questions: Sequence[Question],
    *,
    package: str,
    output_dir: Path,
    key_path: Path,
    ledger: IdentityLedger,
    study: dict[str, Any],
    frozen_ids: set[str] | None,
) -> None:
    """Render evidence from the frozen requests and keep the answer key outside the packet."""
    if key_path.resolve().is_relative_to(output_dir.resolve()):
        raise ValueError("The answer key must stay outside the blind packet directory")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    requested: dict[str, set[str]] = defaultdict(set)
    private_ids = frozen_ids if frozen_ids is not None else set()
    for item in questions:
        requested[item.block].update((item.query_signature_id, *item.shown_group_signature_ids))
        private_ids.update((item.query_signature_id, *item.target_signature_ids))
        if item.target_component and frozen_ids is None:
            private_ids.add(item.target_component)

    papers = {}
    for block, directory in ledger.evidence.dataset_dirs(requested.keys()).items():
        if sha256_file(directory / "manifest.json") != ledger.evidence.blocks[block]["dataset_manifest_sha256"]:
            raise ValueError(f"Packet snapshot differs from the identity evidence for {block!r}")
        with ArrowDataset.open(directory) as arrow:
            for sid, row in _paper_items(arrow, requested[block], abbreviate_bylines=True).items():
                private_ids.add(str(row["paper_id"]))
                papers[block, sid] = sanitize_paper_item(row)
    records = [
        (papers[q.block, q.query_signature_id], [papers[q.block, sid] for sid in q.shown_group_signature_ids])
        for q in questions
    ]
    body = render_author_pair_package(records, private_ids=private_ids).encode()
    _check_control_coverage(questions, records)
    key = {
        "package": package,
        "package_sha256": hashlib.sha256(body).hexdigest(),
        "ledger": ledger.bindings,
        "study": study,
        "items": {str(i): asdict(q) for i, q in enumerate(questions, 1)},
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".package-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        (staging / "package.md").write_bytes(body)
        write_fresh_json(key_path, key, private=True)
        try:
            staging.rename(output_dir)
        except OSError:
            key_path.unlink()
            raise
