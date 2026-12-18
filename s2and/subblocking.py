import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from s2and.orcid_prefix_counts import (
    DEFAULT_ORCID_PREFIX_COUNTS_DATA_SHA256,
    load_packaged_orcid_prefix_counts,
)
from s2and.text import (
    canonicalize_name_parts,
    normalize_orcid,
)


class _LazyCanonicalOrcidPrefixCounts(Mapping[str, Mapping[str, int]]):
    """Defer canonical artifact I/O until subblocking actually needs the priors."""

    def load(self) -> Mapping[str, Mapping[str, int]]:
        return load_packaged_orcid_prefix_counts(DEFAULT_ORCID_PREFIX_COUNTS_DATA_SHA256).counts

    def __getitem__(self, key: str) -> Mapping[str, int]:
        return self.load()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.load())

    def __len__(self) -> int:
        return len(self.load())


def _resolved_orcid_prefix_counts(
    counts: Mapping[str, Mapping[str, int]],
) -> Mapping[str, Mapping[str, int]]:
    return counts.load() if isinstance(counts, _LazyCanonicalOrcidPrefixCounts) else counts


FIRST_K_LETTER_COUNTS = _LazyCanonicalOrcidPrefixCounts()


def canonical_orcid_prefix_counts_data_sha256() -> str:
    """Return the content hash of the verified default ORCID priors."""

    return load_packaged_orcid_prefix_counts(DEFAULT_ORCID_PREFIX_COUNTS_DATA_SHA256).data_sha256


def normalize_orcid_for_subblocking(value: Any) -> str | None:
    """Return the canonical ORCID key used by Rust Arrow subblocking inputs.

    This mirrors Rust's `normalize_orcid_owned(...)`: find one ORCID-shaped
    token, uppercase the check digit, and format the result with hyphens.
    """

    return normalize_orcid(value)


@dataclass(frozen=True)
class GraphSubblockingConfig:
    """Configuration for the graph fallback used by subblocking."""

    neighbor_mode: str = "projection"
    neighbors: int = 16
    min_edge_score: float = 0.30
    specter_weight: float = 1.0
    coauthor_weight: float = 0.35
    affiliation_weight: float = 0.20
    max_exact_knn_group_size: int = 25_000
    projection_count: int = 12
    projection_window: int = 12
    max_candidate_edges: int = 5_000_000
    pack_components: bool = True
    component_pack_strategy: str = "edge-greedy"
    sparse_evidence_edges: bool = True
    sparse_evidence_max_posting_size: int = 8
    sparse_evidence_neighbors: int = 1
    sparse_evidence_min_weight: float = 0.40
    sparse_evidence_include_coauthors: bool = True
    sparse_evidence_include_affiliations: bool = False
    component_pack_top_k: int = 8
    local_move_passes: int = 0
    adaptive_projection: bool = False
    adaptive_projection_max_group_size: int = 5_000
    adaptive_projection_count: int = 24
    adaptive_projection_window: int = 24


def _resolve_graph_subblocking_config(raw_config: object) -> GraphSubblockingConfig:
    """Resolve one strict graph-subblocking configuration value."""

    if raw_config is None:
        return GraphSubblockingConfig()
    if isinstance(raw_config, GraphSubblockingConfig):
        return raw_config
    if isinstance(raw_config, Mapping):
        return GraphSubblockingConfig(**dict(raw_config))
    raise ValueError(
        f"subblocking_graph_config must be a GraphSubblockingConfig, mapping, or None; got {type(raw_config).__name__}"
    )


def signature_name_parts_for_subblocking(signature) -> tuple[str, str]:
    """Canonical (canonical_v2) first/middle for subblocking keys.

    Dash handling is uniform (D4): every dash-like character binds given-name
    compounds identically.
    """

    first = signature.author_info_first_normalized
    middle = signature.author_info_middle_normalized
    if first is not None and middle is not None:
        return first, middle
    # Rust preprocessing can defer normalized name fields; reconstruct with Python-equivalent logic.
    parts = canonicalize_name_parts(
        signature.author_info_first, signature.author_info_middle, signature.author_info_last
    )
    return parts.first, parts.middle


def subblocking_name_parts(names: Sequence[tuple[str, str]], maximum_size: int) -> list[tuple[str, str]]:
    """Return the first and middle names that key each record of one subblocking request.

    Only subblock keys use these names. Canonical names, features, counts and constraints do not
    change. A canonical first with two or more tokens is a dash-bound compound, for example
    ``"hui min"`` from ``Hui-Min`` or ``"j d"`` from ``J.-D.``. Each compound keys as one token:

    - When every token has one character, the first token is the key first. The other tokens go
      before the canonical middle: ``("j d", "t")`` keys as ``("j", "d t")``.
    - Else the compound keys as its joined form with the canonical middle when the request has at
      most ``maximum_size`` records with that canonical first (``n_join``) and
      ``(n_join + 1) / (n_split + 1) > 8`` (the extension's ``COMPOUND_JOIN_RATIO``). ``n_split`` counts records whose
      canonical first is the first token and whose middle starts with the second token.
    - Else the compound splits as initials do: ``("hui min", "")`` keys as ``("hui", "min")``.

    Args:
        names: Canonical (first, middle) of every record in the request, in request order.
        maximum_size: Maximum subblock size. A joined form with more records is already a prefix
            dead end, and a few joined records would only change its middle-name and fallback groups.

    Returns:
        Key (first, middle) for each record, in the order of ``names``.

    The rule is the extension's (``subblocking_key_names``), the one native subblocking uses.
    """

    from s2and.runtime import load_s2and_rust_extension

    native = load_s2and_rust_extension()
    pairs = [(first, middle) for first, middle in names]
    # A None middle keeps its record's key as it was; it reads as empty for the rule.
    none_middles = [index for index, (_first, middle) in enumerate(pairs) if middle is None]
    pairs = [(first, "" if middle is None else middle) for first, middle in pairs]
    pairs, restore = _swap_lone_surrogates(pairs)
    keys = native.subblocking_key_names(pairs, _native_maximum_size(maximum_size))
    keys = [restore(key) for key in keys]
    for index in none_middles:
        first, middle = keys[index]
        if middle == "":
            keys[index] = (first, None)
    return keys


_NATIVE_MAX_SIZE = 2**63 - 1


def _native_maximum_size(maximum_size: Any) -> int:
    """Map any real ``maximum_size`` to the same decisions as a comparison ``n_join <= maximum_size``."""

    if isinstance(maximum_size, float) and math.isnan(maximum_size):
        return 0  # no count is <= NaN; 0 joins nothing either (a join needs n_join >= 8)
    if maximum_size == math.inf:
        return _NATIVE_MAX_SIZE
    return min(max(math.floor(maximum_size), 0), _NATIVE_MAX_SIZE)


def _swap_lone_surrogates(
    pairs: list[tuple[str, str]],
) -> tuple[list[tuple[str, str]], Any]:
    """Replace each distinct lone surrogate with a distinct unused private-use character.

    Lone surrogates (from escaped JSON) cannot cross into Rust. A private-use character is one
    non-space character, as a surrogate is, so counts, splits and joins are unchanged.
    """

    surrogates = sorted({ch for pair in pairs for text in pair for ch in text if "\ud800" <= ch <= "\udfff"})
    if not surrogates:
        return pairs, lambda key: key
    used = {ch for pair in pairs for text in pair for ch in text}
    candidates = (chr(code) for code in (*range(0xF0000, 0x10FFFE), *range(0xE000, 0xF900)))
    stand_ins = [ch for ch in candidates if ch not in used][: len(surrogates)]
    if len(stand_ins) < len(surrogates):
        raise ValueError("too many distinct characters to stand in for lone surrogates")
    forward = str.maketrans(dict(zip(surrogates, stand_ins, strict=True)))
    backward = str.maketrans(dict(zip(stand_ins, surrogates, strict=True)))
    swapped = [(first.translate(forward), middle.translate(forward)) for first, middle in pairs]
    return swapped, lambda key: (key[0].translate(backward), key[1].translate(backward))


def _require_unique_subblocking_signature_ids(signature_ids: Iterable[Any]) -> list[Any]:
    """Preserve subblocking IDs while rejecting duplicate canonical identities."""

    original_signature_ids = list(signature_ids)
    seen_signature_ids: set[str] = set()
    for signature_id in original_signature_ids:
        normalized_signature_id = str(signature_id)
        if normalized_signature_id in seen_signature_ids:
            raise ValueError(
                f"Subblocking signature_ids must be unique after string coercion: {normalized_signature_id!r}"
            )
        seen_signature_ids.add(normalized_signature_id)
    return original_signature_ids


def _make_subblocks_with_telemetry_arrow_rust(
    arrow_dataset: Any,
    signature_ids,
    maximum_size=15000,
    first_k_letter_counts_sorted=FIRST_K_LETTER_COUNTS,
    graph_subblocking_config: GraphSubblockingConfig | None = None,
    graph_subblocking_random_seed: int = 0,
    use_orcid_subblocking: bool = True,
    *,
    num_threads: int = 1,
    firsts_for_seed_ids: set[str] | None = None,
) -> tuple[dict[str, list[str]], dict[str, Any], dict[str, list[str]]]:
    """Run native Rust graph subblocking with signature rows loaded from Arrow.

    Args:
        num_threads: Threads for the native row read.
        firsts_for_seed_ids: Seed signature IDs; when given, the telemetry also holds
            ``subblock_firsts``, the first name of each subblock's head and of every
            member of a subblock that holds a seed.

    Returns:
        The subblocks, the planner telemetry, and the no-middle bucket of each first-name dead
        end.
    """

    from s2and.runtime import load_s2and_rust_extension

    first_k_letter_counts_sorted = _resolved_orcid_prefix_counts(first_k_letter_counts_sorted)
    rust_prefix_counts = {prefix: dict(nested_counts) for prefix, nested_counts in first_k_letter_counts_sorted.items()}
    rust_make_subblocks = load_s2and_rust_extension().make_subblocks_with_telemetry_arrow_native_graph
    subblocks, telemetry, no_middle_dead_ends = rust_make_subblocks(
        arrow_dataset.native,
        [str(signature_id) for signature_id in _require_unique_subblocking_signature_ids(signature_ids)],
        int(maximum_size),
        rust_prefix_counts,
        graph_subblocking_config,
        int(graph_subblocking_random_seed),
        bool(use_orcid_subblocking),
        num_threads=int(num_threads),
        firsts_for_seed_ids=firsts_for_seed_ids,
    )
    return (
        {str(key): list(values) for key, values in dict(subblocks).items()},
        dict(telemetry),
        {str(first): [str(signature_id) for signature_id in bucket] for first, bucket in no_middle_dead_ends},
    )
