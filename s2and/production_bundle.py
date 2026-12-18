"""Build native production model bundles from trained S2AND artifacts."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from s2and._sha256 import sha256_file as _sha256_file
from s2and.corrections.block_corrections import correction_fingerprint
from s2and.corrections.name_conflict_repair import DEFAULT_MAX_AVERAGE_DISTANCE
from s2and.featurizer import FeaturizationInfo
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.model import (
    DEFAULT_ORCID_NAME_WAIVER,
    Clusterer,
    _orcid_name_waiver_setting,
    _selected_feature_indices,
)
from s2and.model_pairwise import _validated_classifier_features, lightgbm_booster, validate_large_merge_params
from s2and.production_bundle_contract import (
    CALIBRATED_EPS_CALIBRATION,
    CLOSE_PAIR_FIELDS,
    COMPLETE_BUNDLE_KIND,
    LARGE_MERGE_FIELDS,
    PAIRWISE_FEATURE_CONTRACT_VERSION,
    PAIRWISE_ONLY_BUNDLE_KIND,
    PAIRWISE_ONLY_MANIFEST_FILES,
    PAIRWISE_PREDICTION_FIXTURE_TOLERANCE,
    PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES,
    PENDING_EPS_CALIBRATION,
    PENDING_PAIRWISE_EPS,
    PRODUCTION_MODEL_FORMAT_VERSION,
    PRODUCTION_MODEL_KIND,
    BundleKind,
    EpsCalibration,
    production_manifest_files,
    require_bundle_state,
)
from s2and.production_model import (
    _load_pairwise_staging_model,
    load_production_model,
    pairwise_bundle_binding,
    require_canonical_artifact_hashes,
    require_expected_artifact_hashes,
)

PAIRWISE_FIXTURE_SEED = 921
PAIRWISE_FIXTURE_ROWS = 8


@dataclass(frozen=True)
class ProductionBundleSummary:
    """Location and status of a written production bundle."""

    bundle_dir: Path
    release_version: str
    eps_calibration: EpsCalibration
    manifest_path: Path


def _write_json(path: Path, payload: Mapping[str, Any], *, allow_nan: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Checksummed artifacts must have the same bytes on every OS.
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=allow_nan) + "\n", encoding="utf-8", newline="\n"
    )


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _predict_proba(model: Any, features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64, order="C")
    predict_proba = getattr(model, "predict_proba", None)
    if callable(predict_proba):
        probabilities = np.asarray(
            predict_proba(_validated_classifier_features(model, matrix)),
            dtype=np.float64,
        )
    else:
        positive = np.asarray(lightgbm_booster(model).predict(matrix), dtype=np.float64).reshape(-1)
        probabilities = np.column_stack((1.0 - positive, positive))
    if probabilities.ndim == 1:
        probabilities = np.column_stack((1.0 - probabilities, probabilities))
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError(f"Expected binary probability matrix, got shape={probabilities.shape}")
    return probabilities


def _featurization_info_payload(featurizer_info: FeaturizationInfo) -> dict[str, Any]:
    return {"features_to_use": [str(feature) for feature in featurizer_info.features_to_use]}


def _cluster_model_payload(clusterer: Clusterer) -> dict[str, Any]:
    cluster_model = clusterer.cluster_model
    payload: dict[str, Any] = {
        "eps": float(cluster_model.eps),
        "linkage": str(cluster_model.linkage),
    }
    # Written only when on, so bundles without the bonus or large-merge cut keep their exact bytes.
    if float(getattr(cluster_model, "close_pair_bonus", 0.0)) > 0:
        payload.update({field: float(getattr(cluster_model, field)) for field in CLOSE_PAIR_FIELDS})
    large_merge = validate_large_merge_params(
        getattr(cluster_model, "large_merge_eps", None),
        getattr(cluster_model, "large_merge_min_size", None),
    )
    if large_merge is not None:
        payload["large_merge_eps"] = large_merge[0]
        payload["large_merge_min_size"] = large_merge[1]
    return payload


# Clusterer correction switches that a bundle does not record, with the package defaults a
# loaded model gets. Fixed values, so a changed class attribute cannot pass the check.
_UNRECORDED_CORRECTION_SETTINGS: dict[str, object] = {
    "name_conflict_repair_max_distance": DEFAULT_MAX_AVERAGE_DISTANCE,
    "year_gap_split": True,
    "orcid_join": True,
    "orcid_spelling_split": True,
}


def _clusterer_config_payload(
    clusterer: Clusterer,
    *,
    nameless_featurizer_info: FeaturizationInfo,
    expected_artifact_hashes: Mapping[str, Any] | None,
) -> dict[str, Any]:
    raw_feature_contract = getattr(clusterer, "feature_contract", None)
    if not isinstance(raw_feature_contract, Mapping):
        raise ValueError("Production bundle export requires an explicit source feature_contract")
    # Refuse a clusterer that still sets a removed repair setting, as prediction does; a bundle
    # would drop it silently and the loaded model would use the fixed repair settings.
    correction_fingerprint(clusterer)
    for setting, default in _UNRECORDED_CORRECTION_SETTINGS.items():
        # A bundle has no field for these, so a loaded model would silently get the default.
        value = getattr(clusterer, setting, default)
        if value != default:
            raise ValueError(
                f"Production bundle export cannot record {setting}={value!r}; a loaded model uses {default!r}. "
                "Restore the default before export and set the attribute after loading."
            )
    waiver = _orcid_name_waiver_setting(clusterer)
    if waiver != DEFAULT_ORCID_NAME_WAIVER:
        # A bundle has no field for this setting either.
        raise ValueError(
            f"Production bundle export cannot record orcid_name_waiver={waiver!r}; a loaded model uses "
            f"{DEFAULT_ORCID_NAME_WAIVER}. Restore the default before export and set the attribute after loading."
        )
    feature_contract = dict(raw_feature_contract)
    if expected_artifact_hashes is None:
        require_canonical_artifact_hashes(feature_contract, context="Production bundle export feature_contract")
    else:
        require_expected_artifact_hashes(
            feature_contract,
            expected_artifact_hashes,
            context="Production bundle export feature_contract",
        )
    return {
        "batch_size": int(getattr(clusterer, "batch_size", 1_000_000)),
        "cluster_model": _cluster_model_payload(clusterer),
        "dont_merge_cluster_seeds": bool(getattr(clusterer, "dont_merge_cluster_seeds", True)),
        "feature_contract": feature_contract,
        "featurizer_info": _featurization_info_payload(clusterer.featurizer_info),
        # Format 1 still requires these retired settings, which no longer affect prediction.
        # Write their historical defaults so an old pickled clusterer cannot record other values.
        "incremental_mean_min_hybrid_weight": 0.5,
        "incremental_precluster_broadcast_mode": "always",
        "incremental_seed_score_mode": "mean",
        "n_jobs": 1,
        "nameless_featurizer_info": _featurization_info_payload(nameless_featurizer_info),
        "random_state": int(getattr(clusterer, "random_state", 42)),
        "suppress_orcid": bool(getattr(clusterer, "suppress_orcid", False)),
        "use_default_constraints_as_supervision": bool(
            getattr(clusterer, "use_default_constraints_as_supervision", True)
        ),
    }


def _write_pairwise_model(model: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lightgbm_booster(model).save_model(str(path))


def _write_pairwise_fixture(model: Any, path: Path, *, width: int, seed: int) -> None:
    rng = np.random.default_rng(int(seed))
    features = np.vstack(
        (
            rng.normal(size=(PAIRWISE_FIXTURE_ROWS, int(width))),
            np.full((1, int(width)), np.nan),
            np.zeros((1, int(width))),
        )
    )
    feature_rows = features.tolist()
    # JSON null is converted back to NaN by the existing float64 fixture loader.
    feature_rows[-2] = [None] * int(width)
    payload = {
        "atol": PAIRWISE_PREDICTION_FIXTURE_TOLERANCE,
        "expected_probabilities": _predict_proba(model, features).tolist(),
        "feature_source": "numpy_default_rng_normal_with_all_missing_and_zero_rows",
        "features": feature_rows,
        "rtol": PAIRWISE_PREDICTION_FIXTURE_TOLERANCE,
        "seed": int(seed),
    }
    _write_json(path, payload, allow_nan=False)


def _pairwise_reproducibility_present(bundle_dir: Path) -> bool:
    paths = [bundle_dir / relpath for relpath in PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES.values()]
    present = [path.is_file() for path in paths]
    if any(present) and not all(present):
        raise ValueError("Production bundles require both pairwise training reproducibility files or neither")
    return all(present)


def write_production_manifest(
    bundle_dir: Path,
    *,
    release_version: str,
    bundle_kind: BundleKind,
    eps_calibration: EpsCalibration,
) -> ProductionBundleSummary:
    """Write the bundle manifest for either pairwise-only or complete bundles."""

    bundle_dir = Path(bundle_dir)
    if not isinstance(release_version, str) or not release_version or release_version.strip() != release_version:
        raise ValueError("Production model bundle release_version must be a nonempty trimmed string")
    bundle_kind, eps_calibration = require_bundle_state(bundle_kind, eps_calibration)
    files = production_manifest_files(
        bundle_kind=bundle_kind,
        include_pairwise_reproducibility=_pairwise_reproducibility_present(bundle_dir),
    )
    sha256: dict[str, str] = {}
    for relpath in sorted(set(files.values())):
        path = bundle_dir / relpath
        if not path.is_file():
            raise FileNotFoundError(f"Production bundle file is missing or not a regular file: {path}")
        sha256[relpath] = _sha256_file(path)

    clusterer_config = _read_json(bundle_dir / PAIRWISE_ONLY_MANIFEST_FILES["clusterer_config"])
    feature_names = {
        key: FeaturizationInfo(features_to_use=clusterer_config[field]["features_to_use"]).get_feature_names()
        for key, field in (("main", "featurizer_info"), ("nameless", "nameless_featurizer_info"))
    }
    manifest = {
        "eps_calibration": eps_calibration,
        "feature_contract_version": PAIRWISE_FEATURE_CONTRACT_VERSION,
        "feature_names": feature_names,
        "format_version": PRODUCTION_MODEL_FORMAT_VERSION,
        "kind": PRODUCTION_MODEL_KIND,
        "release_version": release_version,
        "sha256": sha256,
    }
    manifest_path = bundle_dir / "manifest.json"
    _write_json(manifest_path, manifest)
    return ProductionBundleSummary(
        bundle_dir=bundle_dir,
        release_version=release_version,
        eps_calibration=eps_calibration,
        manifest_path=manifest_path,
    )


def _write_pairwise_production_bundle_stage(
    clusterer: Clusterer,
    bundle_dir: Path,
    *,
    release_version: str,
    eps_calibration: EpsCalibration,
    pairwise_training_config: Mapping[str, Any] | None = None,
    pairwise_training_summary: Mapping[str, Any] | None = None,
) -> ProductionBundleSummary:
    """Write a pairwise bundle into a private staging directory."""

    if (pairwise_training_config is None) != (pairwise_training_summary is None):
        raise ValueError("Pairwise training config and summary must be provided together")
    nameless_featurizer_info = clusterer.nameless_featurizer_info
    if clusterer.nameless_classifier is None or nameless_featurizer_info is None:
        raise ValueError("Production bundles require a nameless pairwise model")

    bundle_dir = Path(bundle_dir)
    pairwise_dir = bundle_dir / "pairwise"
    expected_artifact_hashes: Mapping[str, Any] | None = None
    if pairwise_training_config is not None:
        expected_artifact_hashes = pairwise_training_config.get("input_artifact_hashes")
        if not isinstance(expected_artifact_hashes, Mapping) or not expected_artifact_hashes:
            raise ValueError(
                "Pairwise training config must contain nonempty input_artifact_hashes "
                "when it is used to publish a production bundle"
            )
    main_width = len(_selected_feature_indices(clusterer.featurizer_info))
    nameless_width = len(_selected_feature_indices(nameless_featurizer_info))
    clusterer_payload = _clusterer_config_payload(
        clusterer,
        nameless_featurizer_info=nameless_featurizer_info,
        expected_artifact_hashes=expected_artifact_hashes,
    )
    _write_pairwise_model(clusterer.classifier, pairwise_dir / "main.lgb")
    _write_pairwise_model(clusterer.nameless_classifier, pairwise_dir / "nameless.lgb")
    _write_pairwise_fixture(
        clusterer.classifier,
        pairwise_dir / "main_prediction_fixture.json",
        width=main_width,
        seed=PAIRWISE_FIXTURE_SEED,
    )
    _write_pairwise_fixture(
        clusterer.nameless_classifier,
        pairwise_dir / "nameless_prediction_fixture.json",
        width=nameless_width,
        seed=PAIRWISE_FIXTURE_SEED + 1,
    )
    _write_json(bundle_dir / "clusterer.json", clusterer_payload)

    reproducibility_dir = bundle_dir / "reproducibility"
    if pairwise_training_config is not None:
        _write_json(reproducibility_dir / "pairwise_training_config.json", dict(pairwise_training_config))
    if pairwise_training_summary is not None:
        _write_json(reproducibility_dir / "pairwise_training_summary.json", dict(pairwise_training_summary))

    return write_production_manifest(
        bundle_dir,
        release_version=release_version,
        bundle_kind=PAIRWISE_ONLY_BUNDLE_KIND,
        eps_calibration=eps_calibration,
    )


def write_pairwise_production_bundle(
    clusterer: Clusterer,
    bundle_dir: Path,
    *,
    release_version: str,
    eps_calibration: EpsCalibration,
    pairwise_training_config: Mapping[str, Any] | None = None,
    pairwise_training_summary: Mapping[str, Any] | None = None,
) -> ProductionBundleSummary:
    """Atomically publish one pairwise stage."""

    bundle_dir = Path(bundle_dir)
    if bundle_dir.exists():
        raise FileExistsError(f"Production bundle output already exists; choose a new directory: {bundle_dir}")

    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    with _staged_production_bundle(bundle_dir) as staging_dir:
        staged_summary = _write_pairwise_production_bundle_stage(
            clusterer,
            staging_dir,
            release_version=release_version,
            eps_calibration=eps_calibration,
            pairwise_training_config=pairwise_training_config,
            pairwise_training_summary=pairwise_training_summary,
        )
        expected_artifact_hashes = (
            pairwise_training_config.get("input_artifact_hashes") if pairwise_training_config is not None else None
        )
        _load_pairwise_staging_model(
            staging_dir,
            expected_eps_calibration=eps_calibration,
            expected_artifact_hashes=expected_artifact_hashes,
        )
    return replace(
        staged_summary,
        bundle_dir=bundle_dir,
        manifest_path=bundle_dir / "manifest.json",
    )


def finalize_pairwise_eps(
    *,
    source_bundle_dir: Path,
    output_bundle_dir: Path,
    expected_manifest_sha256: str,
    new_eps: float,
    close_pair_bonus: float = 0.0,
    close_pair_distance: float = 0.0,
    large_merge_eps: float | None = None,
    large_merge_min_size: int | None = None,
    expected_artifact_hashes: Mapping[str, Any] | None = None,
) -> ProductionBundleSummary:
    """Write a fresh pairwise stage whose only semantic change is the linkage cut.

    The cut is EPS and, when enabled, the close-pair bonus and Large-Merge Cut selected with it.
    """

    source_bundle_dir = Path(source_bundle_dir)
    output_bundle_dir = Path(output_bundle_dir)
    if output_bundle_dir.exists():
        raise FileExistsError(f"Pairwise EPS output already exists: {output_bundle_dir}")
    manifest_path = source_bundle_dir / "manifest.json"
    observed_manifest_sha256 = _sha256_file(manifest_path)
    if observed_manifest_sha256 != expected_manifest_sha256:
        raise ValueError(
            "Pairwise source manifest SHA-256 mismatch: "
            f"expected={expected_manifest_sha256} observed={observed_manifest_sha256}"
        )
    _load_pairwise_staging_model(
        source_bundle_dir,
        expected_eps_calibration=PENDING_EPS_CALIBRATION,
        expected_artifact_hashes=expected_artifact_hashes,
    )
    manifest = _read_json(manifest_path)
    config_path = source_bundle_dir / "clusterer.json"
    config = _read_json(config_path)
    observed_eps = float(config["cluster_model"]["eps"])
    if observed_eps != PENDING_PAIRWISE_EPS:
        raise ValueError(f"Pending pairwise source EPS must be {PENDING_PAIRWISE_EPS}, got {observed_eps}")
    if not np.isfinite(float(new_eps)) or not 0.0 <= float(new_eps) <= 1.0:
        raise ValueError(f"new_eps must be finite and in [0, 1], got {new_eps!r}")
    large_merge = validate_large_merge_params(large_merge_eps, large_merge_min_size)
    if large_merge is not None and not large_merge[0] < float(new_eps):
        raise ValueError(
            f"large_merge_eps must be strictly below new_eps, got {large_merge[0]!r} >= {float(new_eps)!r}"
        )

    output_bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    with _staged_production_bundle(output_bundle_dir) as staging_dir:
        _copy_path(source_bundle_dir, staging_dir)
        config["cluster_model"]["eps"] = float(new_eps)
        # The selected linkage replaces the source's: plain linkage drops optional rules the source carried.
        for name in (*CLOSE_PAIR_FIELDS, *LARGE_MERGE_FIELDS):
            config["cluster_model"].pop(name, None)
        if float(close_pair_bonus) > 0:
            config["cluster_model"]["close_pair_bonus"] = float(close_pair_bonus)
            config["cluster_model"]["close_pair_distance"] = float(close_pair_distance)
        if large_merge is not None:
            config["cluster_model"]["large_merge_eps"] = large_merge[0]
            config["cluster_model"]["large_merge_min_size"] = large_merge[1]
        _write_json(staging_dir / "clusterer.json", config)
        staged_summary = write_production_manifest(
            staging_dir,
            release_version=manifest["release_version"],
            bundle_kind=PAIRWISE_ONLY_BUNDLE_KIND,
            eps_calibration=CALIBRATED_EPS_CALIBRATION,
        )
        source_files = {
            path.relative_to(source_bundle_dir).as_posix(): path
            for path in source_bundle_dir.rglob("*")
            if path.is_file()
        }
        staged_files = {
            path.relative_to(staging_dir).as_posix(): path for path in staging_dir.rglob("*") if path.is_file()
        }
        if set(source_files) != set(staged_files):
            raise RuntimeError("EPS finalization changed the pairwise bundle file inventory")
        for relpath in sorted(set(source_files) - {"clusterer.json", "manifest.json"}):
            if source_files[relpath].read_bytes() != staged_files[relpath].read_bytes():
                raise RuntimeError(f"EPS finalization changed immutable file {relpath}")
        _load_pairwise_staging_model(
            staging_dir,
            expected_eps_calibration=CALIBRATED_EPS_CALIBRATION,
            expected_artifact_hashes=expected_artifact_hashes,
        )
    return replace(
        staged_summary,
        bundle_dir=output_bundle_dir,
        manifest_path=output_bundle_dir / "manifest.json",
    )


def _copy_path(source: Path, destination: Path) -> None:
    if source.resolve() == destination.resolve():
        return
    if source.is_dir():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _copy_pairwise_stage(
    source_bundle_dir: Path,
    output_bundle_dir: Path,
    source_manifest: Mapping[str, Any],
) -> None:
    declared_paths = set(source_manifest["sha256"])
    for relpath in PAIRWISE_ONLY_MANIFEST_FILES.values():
        _copy_path(source_bundle_dir / relpath, output_bundle_dir / relpath)
    for relpath in PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES.values():
        if relpath in declared_paths:
            _copy_path(source_bundle_dir / relpath, output_bundle_dir / relpath)


def _publish_staged_bundle(staging_dir: Path, destination: Path) -> None:
    """Rename one complete staging directory into a new destination."""

    if destination.exists():
        raise FileExistsError(f"Production bundle output already exists; choose a new directory: {destination}")
    try:
        os.replace(staging_dir, destination)
    except OSError:
        if destination.exists():
            raise FileExistsError(
                f"Production bundle output already exists; choose a new directory: {destination}"
            ) from None
        raise


@contextmanager
def _staged_production_bundle(destination: Path) -> Iterator[Path]:
    """Create, publish, and clean up one same-parent staging directory."""

    staging_dir = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
    try:
        yield staging_dir
        _publish_staged_bundle(staging_dir, destination)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


def finalize_production_bundle(
    *,
    pairwise_bundle_dir: Path,
    output_bundle_dir: Path,
    incremental_linker_artifact_dir: Path,
    target_json: Path,
    expected_artifact_hashes: Mapping[str, Any] | None = None,
    extra_markers: Mapping[str, Mapping[str, Any]] | None = None,
) -> ProductionBundleSummary:
    """Finalize a calibrated pairwise-only or complete bundle with the supplied linker."""

    pairwise_bundle_dir = Path(pairwise_bundle_dir)
    output_bundle_dir = Path(output_bundle_dir)
    incremental_linker_artifact_dir = Path(incremental_linker_artifact_dir)
    target_json = Path(target_json)
    if not pairwise_bundle_dir.is_dir():
        raise FileNotFoundError(f"Pairwise bundle directory does not exist: {pairwise_bundle_dir}")
    if output_bundle_dir.exists():
        raise FileExistsError(
            f"Production bundle output already exists; finalization requires a new directory: {output_bundle_dir}"
        )
    if not incremental_linker_artifact_dir.is_dir():
        raise FileNotFoundError(
            f"Incremental linker artifact directory does not exist: {incremental_linker_artifact_dir}"
        )
    if not target_json.exists():
        raise FileNotFoundError(f"Incremental linker target JSON does not exist: {target_json}")

    pairwise_binding = pairwise_bundle_binding(
        pairwise_bundle_dir,
        expected_artifact_hashes=expected_artifact_hashes,
    )
    pairwise_manifest = _read_json(pairwise_bundle_dir / "manifest.json")
    release_version = pairwise_manifest["release_version"]

    linker_metadata = _read_json(incremental_linker_artifact_dir / "metadata.json")
    if linker_metadata.get("pairwise_bundle_binding_digest") != canonical_json_digest(pairwise_binding):
        raise ValueError("Incremental linker pairwise_bundle_binding_digest does not match pairwise bundle")
    target_spec_digest = canonical_json_digest(_read_json(target_json))
    if linker_metadata.get("target_spec_digest") != target_spec_digest:
        raise ValueError("Incremental linker target_spec_digest does not match target JSON")

    output_bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    with _staged_production_bundle(output_bundle_dir) as staging_dir:
        _copy_pairwise_stage(pairwise_bundle_dir, staging_dir, pairwise_manifest)
        for filename in ("booster.lgb", "metadata.json"):
            _copy_path(
                incremental_linker_artifact_dir / filename,
                staging_dir / "incremental_linker" / filename,
            )
        target_destination = staging_dir / "reproducibility" / "incremental_linker_training_target.json"
        _copy_path(target_json, target_destination)
        staged_summary = write_production_manifest(
            staging_dir,
            release_version=release_version,
            bundle_kind=COMPLETE_BUNDLE_KIND,
            eps_calibration=CALIBRATED_EPS_CALIBRATION,
        )
        for marker_name, marker_payload in (extra_markers or {}).items():
            _write_json(staging_dir / marker_name, marker_payload)
        load_production_model(
            staging_dir,
            expected_artifact_hashes=expected_artifact_hashes,
        )
    return replace(
        staged_summary,
        bundle_dir=output_bundle_dir,
        manifest_path=output_bundle_dir / "manifest.json",
    )
