"""Lazy metadata adapters shared by Python and Arrow incremental completion."""

import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import Protocol

from s2and.name_tuple_artifact import is_packaged_name_tuple_pairs, load_packaged_name_tuple_artifact
from s2and.text import (
    canonical_name_tuple_pair,
    canonicalize_name_parts,
    given_name_for_constraint,
    normalize_orcid_compact,
)
from s2and.text.name_rules import ResolvedAliasSet

logger = logging.getLogger("s2and")


class CompletionSignature(Protocol):
    """Read-only signature fields used by completion and its diagnostics."""

    @property
    def author_info_first(self) -> str | None: ...

    @property
    def author_info_first_normalized(self) -> str | None: ...

    @property
    def author_info_middle(self) -> str | None: ...

    @property
    def author_info_last(self) -> str | None: ...

    @property
    def paper_id(self) -> object: ...


def signature_first(signature: CompletionSignature) -> str:
    """Preserve prepared names, canonicalizing raw input only when unprepared."""
    prepared_first = signature.author_info_first_normalized
    if prepared_first is not None:
        return prepared_first
    return canonicalize_name_parts(signature.author_info_first, None, signature.author_info_last).first


class SignatureFirstNames(Mapping[str, str]):
    """Project signatures to first names without copying or scanning them."""

    def __init__(self, signatures: Mapping[str, CompletionSignature]) -> None:
        self._signatures = signatures

    def __getitem__(self, signature_id: str) -> str:
        return signature_first(self._signatures[signature_id])

    def __iter__(self) -> Iterator[str]:
        return iter(self._signatures)

    def __len__(self) -> int:
        return len(self._signatures)


class SignatureCjkGivenNames(Mapping[str, str | None]):
    """Project signatures to the given-name value of the hard name rule (CJK name or joined initials)."""

    def __init__(self, signatures: Mapping[str, CompletionSignature]) -> None:
        self._signatures = signatures

    def __getitem__(self, signature_id: str) -> str | None:
        signature = self._signatures[signature_id]
        return given_name_for_constraint(signature.author_info_first, signature.author_info_middle)

    def __iter__(self) -> Iterator[str]:
        return iter(self._signatures)

    def __len__(self) -> int:
        return len(self._signatures)


class SignatureOrcids(Mapping[str, str | None]):
    """Project optional ORCID metadata to its normalized comparison value."""

    def __init__(self, signatures: Mapping[str, CompletionSignature]) -> None:
        self._signatures = signatures

    def __getitem__(self, signature_id: str) -> str | None:
        value = getattr(self._signatures[signature_id], "author_info_orcid", None)
        return None if value is None else normalize_orcid_compact(value)

    def __iter__(self) -> Iterator[str]:
        return iter(self._signatures)

    def __len__(self) -> int:
        return len(self._signatures)


def name_tuples_for_incremental_rules(
    name_tuples: set[tuple[str, str]] | frozenset[tuple[str, str]] | None,
) -> set[tuple[str, str]] | frozenset[tuple[str, str]]:
    """Resolve aliases once at the completion boundary, retaining canonical sets.

    The packaged table stays the packaged frozenset, whose native rules the process owns. A
    caller's set becomes a ``ResolvedAliasSet``, so every later pass passes the same object and
    its native rules are built at most once and released with the request.
    """
    if isinstance(name_tuples, ResolvedAliasSet):
        return name_tuples
    if name_tuples is None:
        return load_packaged_name_tuple_artifact().pairs
    if isinstance(name_tuples, frozenset):
        if is_packaged_name_tuple_pairs(name_tuples):
            return name_tuples
        return ResolvedAliasSet(name_tuples)
    if isinstance(name_tuples, set):
        return ResolvedAliasSet(canonical_name_tuple_pair(first_a, first_b) for first_a, first_b in name_tuples)
    raise TypeError("name_tuples must be None or a set/frozenset of (first_a, first_b) tuples")


def log_rejected_links(signature_ids: Sequence[str], signatures: Mapping[str, CompletionSignature]) -> None:
    """Report name-incompatible assignments without exposing metadata to the core."""
    for signature_id in signature_ids:
        signature = signatures[signature_id]
        logger.info(
            "Incremental clustering prevented a name compatibility issue from being "
            f"added while clustering {signature.author_info_first} {signature.author_info_last} "
            f"on {signature.paper_id}"
        )
