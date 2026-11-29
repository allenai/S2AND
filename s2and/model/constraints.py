"""Resolve pair constraints and request-level supervision."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from s2and.consts import LARGE_DISTANCE
from s2and.incremental_linking.feature_block import normalize_cluster_seed_disallow_pairs
from s2and.incremental_linking.policy import request_cluster_seed_disallow_parts
from s2and.prediction_state import PredictionState

if TYPE_CHECKING:
    pass


def _normalize_cluster_seeds_require(cluster_seeds_require: Mapping[Any, Any]) -> dict[str, int | str]:
    """Return the seed map with the same string policy used by Arrow sidecars."""

    # Attachment passes hand over half a million string ids; when every key and
    # value already is a str, a copy equals the conversion.
    if set(map(type, cluster_seeds_require)) <= {str} and set(map(type, cluster_seeds_require.values())) <= {str}:
        return dict(cluster_seeds_require)
    return {str(signature_id): str(cluster_id) for signature_id, cluster_id in cluster_seeds_require.items()}


def _profile_exclusion_kwargs(prediction_state: PredictionState | None) -> dict[str, Any]:
    """Return the clustering keyword for profile exclusions, empty when there are none."""
    if prediction_state is None or not prediction_state.profile_exclusions:
        return {}
    return {"profile_exclusions": prediction_state.profile_exclusions}


def _cluster_seed_disallows_for_request(
    dataset: Any,
    explicit_disallows: Iterable[tuple[Any, Any]] = (),
) -> set[tuple[str, str]]:
    request_disallows, _dataset_disallows, _arrow_disallows = request_cluster_seed_disallow_parts(
        dataset,
        normalize_cluster_seed_disallow_pairs(explicit_disallows),
    )
    return request_disallows


def _partial_supervision_with_cluster_seed_disallows(
    signatures: Sequence[str],
    dataset: Any,
    partial_supervision: Mapping[tuple[str, str], int | float],
    cluster_seed_disallows: set[tuple[str, str]] | None = None,
) -> dict[tuple[str, str], int | float]:
    merged: dict[tuple[str, str], int | float] = dict(partial_supervision)
    signature_set = {str(signature_id) for signature_id in signatures}
    disallow_pairs = (
        _cluster_seed_disallows_for_request(dataset) if cluster_seed_disallows is None else cluster_seed_disallows
    )
    for left, right in disallow_pairs:
        left_id = str(left)
        right_id = str(right)
        if (
            left_id in signature_set
            and right_id in signature_set
            and (left_id, right_id) not in merged
            and (right_id, left_id) not in merged
        ):
            merged[(left_id, right_id)] = LARGE_DISTANCE
    return merged


def _set_partial_supervision_if_absent_bidirectional(
    merged: dict[tuple[str, str], int | float],
    left_id: str,
    right_id: str,
    value: int | float,
) -> None:
    if left_id == right_id:
        return
    if (left_id, right_id) in merged or (right_id, left_id) in merged:
        return
    merged[(left_id, right_id)] = value


def _partial_supervision_with_cluster_seed_overrides(
    signatures: Sequence[str],
    partial_supervision: Mapping[tuple[str, str], int | float],
    *,
    cluster_seeds_require: Mapping[str, int | str] | None = None,
    cluster_seeds_disallow: Iterable[tuple[str, str]] = (),
    dont_merge_cluster_seeds: bool = True,
    incremental_dont_use_cluster_seeds: bool = False,
) -> dict[tuple[str, str], int | float]:
    """Merge request-scoped seed overrides into block-local partial supervision."""

    merged: dict[tuple[str, str], int | float] = dict(partial_supervision)
    signature_set = {str(signature_id) for signature_id in signatures}
    for left, right in cluster_seeds_disallow:
        left_id = str(left)
        right_id = str(right)
        if left_id in signature_set and right_id in signature_set:
            _set_partial_supervision_if_absent_bidirectional(merged, left_id, right_id, LARGE_DISTANCE)
    if cluster_seeds_require and not incremental_dont_use_cluster_seeds:
        seed_component_by_signature: dict[str, str] = {}
        for signature_id, component_id in cluster_seeds_require.items():
            signature_key = str(signature_id)
            if signature_key in signature_set:
                seed_component_by_signature[signature_key] = str(component_id)
        if dont_merge_cluster_seeds:
            seeded_signatures = list(seed_component_by_signature)
            for left_index, left_id in enumerate(seeded_signatures):
                left_component = seed_component_by_signature[left_id]
                for right_id in seeded_signatures[left_index + 1 :]:
                    if left_component != seed_component_by_signature[right_id]:
                        _set_partial_supervision_if_absent_bidirectional(
                            merged,
                            left_id,
                            right_id,
                            LARGE_DISTANCE,
                        )
        signatures_by_component: dict[str, list[str]] = defaultdict(list)
        for signature_id, component_id in seed_component_by_signature.items():
            signatures_by_component[component_id].append(signature_id)
        for component_signatures in signatures_by_component.values():
            for left_index, left_id in enumerate(component_signatures):
                for right_id in component_signatures[left_index + 1 :]:
                    _set_partial_supervision_if_absent_bidirectional(merged, left_id, right_id, 0)
    return merged


# The fewest full-first-name mentions an ORCID needs, and the largest share of them a
# name may conflict with. See Clusterer.orcid_name_waiver.
DEFAULT_ORCID_NAME_WAIVER: tuple[int, float] = (5, 0.1)


def _orcid_name_waiver_setting(clusterer: Any) -> tuple[int, float] | None:
    """Return a clusterer's ORCID name waiver as the tuple the Rust calls take."""
    setting = getattr(clusterer, "orcid_name_waiver", None)
    if setting is None:
        return None
    # bool is an int, and a string is a sequence; neither is a setting.
    valid = (
        isinstance(setting, tuple | list)
        and len(setting) == 2
        and isinstance(setting[0], int)
        and isinstance(setting[1], int | float)
        and not any(isinstance(value, bool) for value in setting)
        and setting[0] >= 1
        and 0.0 <= setting[1] <= 1.0
    )
    if not valid:
        raise ValueError(f"orcid_name_waiver must be None or (mentions >= 1, share in [0, 1]), got {setting!r}")
    return (setting[0], float(setting[1]))


def _build_signature_index_by_id(rust_featurizer: object) -> dict[str, int]:
    signature_ids = cast(Any, rust_featurizer).signature_ids()
    return {str(sig_id): idx for idx, sig_id in enumerate(signature_ids)}


@dataclass
class _RustFeaturizerPredictDataset:
    """Minimal dataset shape needed after Arrow inputs have entered Rust."""

    cluster_seeds_require: dict[str, int | str]
    cluster_seeds_disallow: set[tuple[str, str]]
    signatures: Mapping[str, Any] = field(default_factory=dict)
    name: str = "rust_featurizer_predict"
    # The stand-in has no signatures; name-conflict repair reads its facts from the featurizer.
    rust_featurizer: Any = None
    # Every required seed group in the request, even when linkage ignores them, so the repair
    # keeps them apart as block clustering does.
    repair_cluster_seeds_require: Mapping[str, Any] = field(default_factory=dict)


def _cluster_seeds_require_from_rust_featurizer(rust_featurizer: Any) -> dict[str, int | str]:
    return {
        str(signature_id): str(component_id) for signature_id, component_id in rust_featurizer.cluster_seeds_require()
    }
