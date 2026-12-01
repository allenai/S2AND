from __future__ import annotations

import copy
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Callable
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pytest

import s2and.incremental_linking.artifact as incremental_artifact_module
import s2and.production_bundle as production_bundle_module
import s2and.production_model as production_model_module
import s2and.runtime as runtime
from s2and.consts import LARGE_INTEGER
from s2and.data import ANDData
from s2and.incremental_linking.artifact import save_incremental_linking_artifact
from s2and.incremental_linking.logistic_gate import logistic_gate_config
from s2and.model import Clusterer, _selected_feature_indices
from s2and.model_pairwise import _validated_classifier_features
from s2and.production_bundle import (
    ProductionBundleSummary,
    finalize_pairwise_eps,
    finalize_production_bundle,
)
from s2and.production_bundle import (
    write_pairwise_production_bundle as _write_pairwise_production_bundle,
)
from s2and.production_bundle_contract import (
    CALIBRATED_EPS_CALIBRATION,
    PAIRWISE_FEATURE_CONTRACT_VERSION,
    PAIRWISE_ONLY_BUNDLE_KIND,
    PENDING_EPS_CALIBRATION,
    PRODUCTION_MODEL_FORMAT_VERSION,
    PRODUCTION_MODEL_KIND,
    EpsCalibration,
)
from s2and.production_model import (
    NativeLightGBMBinaryClassifier,
    load_production_model,
    pairwise_bundle_binding,
)
from s2and.production_model import (
    _load_pairwise_staging_model as _load_pairwise_staging_model_with_state,
)
from s2and.rust_calls import _get_constraint_labels_block_upper_triangle_indexed_rust
from tests.helpers import build_arrow_training_dataset, tiny_name_counts_index
from tests.promoted_linking_helpers import (
    build_tiny_promoted_booster,
    tiny_binary_booster,
    write_synthetic_pairwise_bundle,
)

_TEST_CANONICAL_ARTIFACT_HASHES = production_model_module.canonical_artifact_hashes()
_V132_ORCID_PREFIX_COUNTS_DATA_SHA256 = "fcb4cb7bdf30f07366b946b9fdb1bb0a807bdb00f7dda521575daea6b2b9d8ce"
_TEST_EXPLICIT_ARTIFACT_HASHES = {
    **_TEST_CANONICAL_ARTIFACT_HASHES,
    "name_counts_manifest_sha256": "c" * 64,
}


def write_pairwise_production_bundle(
    clusterer: Clusterer,
    bundle_dir: Path,
    *,
    release_version: str = "9.9",
    eps_calibration: EpsCalibration = CALIBRATED_EPS_CALIBRATION,
    **kwargs: Any,
) -> ProductionBundleSummary:
    """Write the calibrated pairwise fixture used by most bundle tests."""

    return _write_pairwise_production_bundle(
        clusterer,
        bundle_dir,
        release_version=release_version,
        eps_calibration=eps_calibration,
        **kwargs,
    )


def _load_pairwise_staging_model(
    bundle_dir: Path,
    *,
    expected_eps_calibration: EpsCalibration = CALIBRATED_EPS_CALIBRATION,
    **kwargs: Any,
) -> Clusterer:
    """Load the calibrated pairwise fixture used by most bundle tests."""

    return _load_pairwise_staging_model_with_state(
        bundle_dir,
        expected_eps_calibration=expected_eps_calibration,
        **kwargs,
    )


@pytest.fixture(scope="module")
def pairwise_bundle_template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Clusterer]:
    bundle_dir = tmp_path_factory.mktemp("pairwise_bundle_template") / "production_model_v9.9"
    source_clusterer = write_synthetic_pairwise_bundle(
        bundle_dir,
        artifact_hashes=_TEST_CANONICAL_ARTIFACT_HASHES,
        release_version="9.9",
    )
    return bundle_dir, source_clusterer


@pytest.fixture
def synthetic_pairwise_bundle(
    tmp_path: Path, pairwise_bundle_template: tuple[Path, Clusterer]
) -> tuple[Path, Clusterer]:
    template_path, clusterer = pairwise_bundle_template
    bundle_dir = tmp_path / template_path.name
    shutil.copytree(template_path, bundle_dir)
    return bundle_dir, copy.deepcopy(clusterer)


def _write_pairwise_bundle_with_training_hashes(
    clusterer: Clusterer, bundle_dir: Path, training_hashes: dict[str, str], *, release_version: str = "9.9"
) -> ProductionBundleSummary:
    """Export a bundle with the given training hash authority."""
    return write_pairwise_production_bundle(
        clusterer,
        bundle_dir,
        release_version=release_version,
        pairwise_training_config={"input_artifact_hashes": dict(training_hashes)},
        pairwise_training_summary={"pair_count": 11},
    )


@pytest.fixture
def explicit_pairwise_bundle(
    tmp_path: Path, synthetic_pairwise_bundle: tuple[Path, Clusterer]
) -> tuple[Path, Clusterer]:
    _, clusterer = synthetic_pairwise_bundle
    clusterer.feature_contract.update(_TEST_EXPLICIT_ARTIFACT_HASHES)
    bundle_dir = tmp_path / "explicit-pairwise"
    _write_pairwise_bundle_with_training_hashes(clusterer, bundle_dir, _TEST_EXPLICIT_ARTIFACT_HASHES)
    return bundle_dir, clusterer


@pytest.fixture
def pending_pairwise_bundle(tmp_path: Path, synthetic_pairwise_bundle: tuple[Path, Clusterer]) -> Path:
    _, clusterer = synthetic_pairwise_bundle
    bundle_dir = tmp_path / "pending" / "production_model_v9.9"
    write_pairwise_production_bundle(clusterer, bundle_dir, eps_calibration=PENDING_EPS_CALIBRATION)
    return bundle_dir


def _write_synthetic_linker(
    pairwise_bundle: Path,
    linker_dir: Path,
    *,
    expected_artifact_hashes: dict[str, str] | None = None,
) -> Path:
    booster, _fixture = build_tiny_promoted_booster()
    gate_config = logistic_gate_config(
        feature_names=("chosen_probability",),
        weights=np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64),
        bias=np.asarray([0.0, 0.0, 10.0], dtype=np.float64),
        missing_values=np.asarray([0.0], dtype=np.float64),
        calibration_mode="test",
    )
    target_spec: dict[str, Any] = {}
    save_incremental_linking_artifact(
        booster,
        linker_dir,
        gate_config=gate_config,
        target_spec=target_spec,
        pairwise_bundle_binding=pairwise_bundle_binding(
            pairwise_bundle,
            expected_artifact_hashes=expected_artifact_hashes,
        ),
    )
    target = linker_dir.parent / "target.json"
    target.write_text(json.dumps(target_spec) + "\n", encoding="utf-8")
    return target


class _FinalizationArgs(TypedDict):
    pairwise_bundle_dir: Path
    output_bundle_dir: Path
    incremental_linker_artifact_dir: Path
    target_json: Path


def _prepare_finalization(
    pairwise_bundle: Path, output_bundle: Path, *, expected_artifact_hashes: dict[str, str] | None = None
) -> _FinalizationArgs:
    """Build a linker next to the pairwise bundle and return the publication inputs."""
    linker_dir = pairwise_bundle.parent / "linker"
    return {
        "pairwise_bundle_dir": pairwise_bundle,
        "output_bundle_dir": output_bundle,
        "incremental_linker_artifact_dir": linker_dir,
        "target_json": _write_synthetic_linker(
            pairwise_bundle, linker_dir, expected_artifact_hashes=expected_artifact_hashes
        ),
    }


@pytest.fixture
def finalization(tmp_path: Path, synthetic_pairwise_bundle: tuple[Path, Clusterer]) -> _FinalizationArgs:
    """Build a fresh pairwise and linker pair for each case."""
    pairwise, _ = synthetic_pairwise_bundle
    return _prepare_finalization(pairwise, tmp_path / "complete" / "production_model_v9.9")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _refresh_manifest_checksum(bundle_dir: Path, relpath: str) -> None:
    manifest_path = bundle_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    manifest["sha256"][relpath] = hashlib.sha256((bundle_dir / relpath).read_bytes()).hexdigest()
    _write_json(manifest_path, manifest)


def _write_json_and_refresh_checksum(bundle_dir: Path, relpath: str, payload: dict[str, Any]) -> None:
    _write_json(bundle_dir / relpath, payload)
    _refresh_manifest_checksum(bundle_dir, relpath)


def _load_dummy_inference_dataset(name: str) -> ANDData:
    return ANDData(
        "tests/dummy/signatures.json",
        "tests/dummy/papers.json",
        clusters="tests/dummy/clusters.json",
        name=name,
        mode="inference",
        name_counts_index=tiny_name_counts_index(),
        preprocess=True,
        n_jobs=1,
    )


def _reference_bundle_distances(clusterer: Clusterer, dataset: ANDData, signatures: list[str]) -> np.ndarray:
    """Score the training featurizer's pair rows with the original fitted estimators."""
    from s2and.model import distances
    from s2and.model.constraints import _orcid_name_waiver_setting

    native = distances._request_rust_featurizer(clusterer, dataset)
    by_id = {sid: index for index, sid in enumerate(native.signature_ids())}
    indices = [by_id[sid] for sid in signatures]
    pairs = list(combinations(indices, 2))

    def score(classifier, info):
        features = native.featurize_pairs_matrix_indexed(pairs, info.selected_feature_indices(), 1)
        return classifier.predict_proba(_validated_classifier_features(classifier, features))[:, 0]

    assert clusterer.nameless_featurizer_info is not None
    expected = (
        score(clusterer.classifier, clusterer.featurizer_info)
        + score(clusterer.nameless_classifier, clusterer.nameless_featurizer_info)
    ) / 2
    if clusterer.use_default_constraints_as_supervision:
        labels = _get_constraint_labels_block_upper_triangle_indexed_rust(
            indices,
            featurizer=native,
            large_integer=LARGE_INTEGER,
            num_threads=1,
            dont_merge_cluster_seeds=clusterer.dont_merge_cluster_seeds,
            suppress_orcid=bool(getattr(clusterer, "suppress_orcid", False)),
            orcid_name_waiver=_orcid_name_waiver_setting(clusterer),
        )
        labeled = ~np.isnan(labels)
        expected[labeled] = labels[labeled] + LARGE_INTEGER
    return expected


def test_production_name_count_model_requires_exact_binding(
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    bundle_dir, _ = synthetic_pairwise_bundle
    config = _read_json(bundle_dir / "clusterer.json")
    config["featurizer_info"]["features_to_use"] = ["name_counts"]
    _write_json_and_refresh_checksum(bundle_dir, "clusterer.json", config)

    with pytest.raises(ValueError, match="requires name_counts_manifest_sha256"):
        _load_pairwise_staging_model(bundle_dir)


def test_native_classifier_replacement_updates_state_atomically(
    tmp_path: Path,
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    bundle_dir, _ = synthetic_pairwise_bundle
    classifier = _load_pairwise_staging_model(bundle_dir).classifier
    wrong_width_path = tmp_path / "wrong_width.lgb"
    tiny_binary_booster(classifier.n_features_in_ + 1, seed=103).booster_.save_model(str(wrong_width_path))
    original_params = classifier.get_params()
    original_scorer = classifier._rust_scorer
    original_booster = classifier.booster_
    original_fingerprint = classifier.cache_fingerprint()

    with pytest.raises(ValueError, match="Invalid parameter"):
        classifier.set_params(learning_rate=0.1)
    with pytest.raises(ValueError, match="feature-count mismatch"):
        NativeLightGBMBinaryClassifier(wrong_width_path, n_features=classifier.n_features_in_)
    with pytest.raises(ValueError, match="feature-count mismatch"):
        classifier.set_params(
            model_path=wrong_width_path,
            n_features=classifier.n_features_in_,
        )

    assert classifier.get_params() == original_params
    assert classifier._scorer is original_scorer
    assert classifier._lazy_booster is original_booster
    assert classifier.cache_fingerprint() == original_fingerprint

    with pytest.raises(ValueError, match="must not be zero"):
        classifier.set_params(model_path=wrong_width_path, n_jobs=0)

    assert classifier.get_params() == original_params
    assert classifier._scorer is original_scorer
    assert classifier._lazy_booster is original_booster
    assert classifier.cache_fingerprint() == original_fingerprint

    features = np.random.default_rng(104).normal(size=(16, classifier.n_features_in_))
    previous_predictions = classifier.predict_proba_positive(features)
    replacement = tiny_binary_booster(classifier.n_features_in_, seed=103)
    replacement_path = tmp_path / "replacement.lgb"
    replacement.booster_.save_model(str(replacement_path))
    expected = replacement.booster_.predict(features)
    assert not np.allclose(previous_predictions, expected)

    assert classifier.set_params(model_path=replacement_path) is classifier

    np.testing.assert_allclose(classifier.predict_proba_positive(features), expected, rtol=1e-12, atol=1e-12)
    assert classifier.cache_fingerprint() != original_fingerprint
    assert classifier.cache_fingerprint()[1] == hashlib.sha256(replacement_path.read_bytes()).hexdigest()
    assert classifier.booster_ is not original_booster
    np.testing.assert_allclose(classifier.booster_.predict(features), expected, rtol=1e-12, atol=1e-12)

    classifier.model_path = str(tmp_path / "missing_model.txt")

    copied = copy.deepcopy(classifier)

    np.testing.assert_allclose(copied.predict_proba_positive(features), expected)
    assert copied.model_path == classifier.model_path
    assert copied._scorer is classifier._scorer
    copied.n_jobs = 3
    assert classifier.n_jobs != copied.n_jobs


def test_complete_bundle_native_inference_does_not_load_training_libraries(
    tmp_path: Path,
    explicit_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    """Load, score, and cluster with a complete bundle without optimizer or training-library imports.

    scikit-learn, pandas, and LightGBM add about 1.5 s to each new prediction process.
    """
    pairwise_bundle, source_clusterer = explicit_pairwise_bundle
    output_bundle = tmp_path / "complete"
    finalize_production_bundle(
        **_prepare_finalization(
            pairwise_bundle, output_bundle, expected_artifact_hashes=_TEST_EXPLICIT_ARTIFACT_HASHES
        ),
        expected_artifact_hashes=_TEST_EXPLICIT_ARTIFACT_HASHES,
    )
    rng = np.random.default_rng(921)
    assert source_clusterer.nameless_featurizer_info is not None
    assert source_clusterer.nameless_classifier is not None
    main_features = rng.normal(size=(8, len(_selected_feature_indices(source_clusterer.featurizer_info))))
    nameless_features = rng.normal(size=(8, len(_selected_feature_indices(source_clusterer.nameless_featurizer_info))))
    fixture_path = tmp_path / "predictions.npz"
    np.savez(
        fixture_path,
        main_features=main_features,
        nameless_features=nameless_features,
        main_expected=source_clusterer.classifier.predict_proba(
            _validated_classifier_features(source_clusterer.classifier, main_features)
        ),
        nameless_expected=source_clusterer.nameless_classifier.predict_proba(
            _validated_classifier_features(source_clusterer.nameless_classifier, nameless_features)
        ),
    )
    script = textwrap.dedent(
        f"""
        import sys
        import numpy as np
        from s2and import runtime

        load_native = runtime.load_s2and_rust_extension

        def fail():
            raise AssertionError("Python model import must not load the Rust extension")

        runtime.load_s2and_rust_extension = fail
        import s2and.model
        runtime.load_s2and_rust_extension = load_native
        from s2and.model_pairwise import clone_cluster_model
        from s2and.production_model import load_production_model

        forbidden = [
            "seaborn", "matplotlib.pyplot", "hyperopt", "s2and.eval", "sklearn", "pandas", "lightgbm"
        ]
        loaded = [name for name in forbidden if name in sys.modules]
        assert not loaded, f"Unexpected import dependencies: {{loaded}}"

        clusterer = load_production_model(
            {str(output_bundle)!r}, expected_artifact_hashes={_TEST_EXPLICIT_ARTIFACT_HASHES!r}
        )
        assert clusterer.incremental_linker_artifact is not None
        assert "hyperopt" not in sys.modules
        with np.load({str(fixture_path)!r}) as fixture:
            for name, classifier in [("main", clusterer.classifier), ("nameless", clusterer.nameless_classifier)]:
                np.testing.assert_allclose(
                    classifier.predict_proba(fixture[name + "_features"]),
                    fixture[name + "_expected"], rtol=1e-10, atol=1e-10,
                )
        cluster_model = clone_cluster_model(clusterer.cluster_model)
        labels = cluster_model.fit(np.asarray([0.1, 0.9, 0.9], dtype=np.float64)).labels_
        assert labels[0] == labels[1] != labels[2]
        loaded = [name for name in forbidden if name in sys.modules]
        assert not loaded, f"Unexpected import dependencies after inference: {{loaded}}"
        """
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_native_pairwise_bundle_preserves_predictions_and_runtime_settings(
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
    tmp_path: Path,
) -> None:
    """Fail if the native bundle changes the source estimators’ clusters or runtime settings."""
    bundle_dir, source_clusterer = synthetic_pairwise_bundle
    (bundle_dir / "pairwise" / "stale.lgb").write_text("ignored", encoding="utf-8")
    native_clusterer = _load_pairwise_staging_model(bundle_dir)

    assert type(native_clusterer.cluster_model) is type(source_clusterer.cluster_model)
    assert native_clusterer.cluster_model.linkage == source_clusterer.cluster_model.linkage
    assert native_clusterer.cluster_model.eps == source_clusterer.cluster_model.eps
    assert native_clusterer.featurizer_info.features_to_use == source_clusterer.featurizer_info.features_to_use
    assert native_clusterer.nameless_featurizer_info is not None
    assert source_clusterer.nameless_featurizer_info is not None
    assert (
        native_clusterer.nameless_featurizer_info.features_to_use
        == source_clusterer.nameless_featurizer_info.features_to_use
    )
    assert native_clusterer.best_params == source_clusterer.best_params
    assert native_clusterer.batch_size == source_clusterer.batch_size
    assert native_clusterer.dont_merge_cluster_seeds == source_clusterer.dont_merge_cluster_seeds
    assert (
        native_clusterer.use_default_constraints_as_supervision
        == source_clusterer.use_default_constraints_as_supervision
    )
    assert native_clusterer.random_state == source_clusterer.random_state

    assert getattr(native_clusterer, "suppress_orcid", False) == getattr(source_clusterer, "suppress_orcid", False)
    source_clusterer.n_jobs = native_clusterer.n_jobs = 1
    dataset = build_arrow_training_dataset(_load_dummy_inference_dataset("bundle-prediction"), tmp_path / "arrow")
    assert dataset.arrow_dataset is not None
    signatures = [str(index) for index in range(9)]
    blocks = {"a sattar": signatures}
    try:
        expected = _reference_bundle_distances(source_clusterer, dataset, signatures)
        expected_clusters, _ = source_clusterer.predict(blocks, dataset, dists={"a sattar": expected})
        clusters, dists = native_clusterer.predict(blocks, dataset)
    finally:
        dataset.arrow_dataset.close()
    assert dists is None
    assert clusters == expected_clusters

    assert isinstance(native_clusterer.classifier, NativeLightGBMBinaryClassifier)
    assert isinstance(native_clusterer.nameless_classifier, NativeLightGBMBinaryClassifier)
    assert native_clusterer.incremental_linker_artifact_dir is None
    assert native_clusterer.production_model_release_version == "9.9"

    native_clusterer.n_jobs = 2
    native_clusterer.cluster_model.eps = 0.5

    assert native_clusterer.n_jobs == 2
    assert native_clusterer.classifier.n_jobs == 2
    assert native_clusterer.nameless_classifier.n_jobs == 2
    assert native_clusterer.cluster_model.eps == 0.5
    assert {
        field: native_clusterer.feature_contract[field] for field in _TEST_CANONICAL_ARTIFACT_HASHES
    } == _TEST_CANONICAL_ARTIFACT_HASHES


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("name_tuples_data_sha256", None, "name_tuples_data_sha256"),
        ("name_tuples_data_sha256", "f" * 63, "name_tuples_data_sha256"),
        ("orcid_prefix_counts_data_sha256", "F" * 64, "orcid_prefix_counts_data_sha256"),
        ("orcid_prefix_counts_data_sha256", "c" * 64, "Unknown orcid_prefix_counts_data_sha256"),
        ("retired_sha256", "f" * 64, r"extra=\['retired_sha256'\]"),
    ],
    ids=["missing-name-tuples", "short-name-tuples", "uppercase-orcid-prefix", "unknown-orcid-prefix", "retired-field"],
)
def test_canonical_artifact_hash_contract_rejects_missing_malformed_or_mismatched_values(
    field: str, value: str | None, message: str
) -> None:
    feature_contract = dict(_TEST_CANONICAL_ARTIFACT_HASHES)
    if value is None:
        del feature_contract[field]
    else:
        feature_contract[field] = value
    with pytest.raises(ValueError, match=message):
        production_model_module.require_canonical_artifact_hashes(feature_contract, context="test feature_contract")


@pytest.mark.parametrize(
    ("feature_contract", "authority", "message"),
    [
        (
            _TEST_EXPLICIT_ARTIFACT_HASHES,
            {
                key: value
                for key, value in _TEST_EXPLICIT_ARTIFACT_HASHES.items()
                if key != "name_counts_manifest_sha256"
            },
            r"field mismatch: missing=\['name_counts_manifest_sha256'\]",
        ),
        (
            _TEST_EXPLICIT_ARTIFACT_HASHES,
            {**_TEST_EXPLICIT_ARTIFACT_HASHES, "unreviewed_sha256": "e" * 64},
            r"extra=\['unreviewed_sha256'\]",
        ),
        (
            {**_TEST_EXPLICIT_ARTIFACT_HASHES, "retired_sha256": "f" * 64},
            _TEST_EXPLICIT_ARTIFACT_HASHES,
            r"artifact hash field mismatch.*extra=\['retired_sha256'\]",
        ),
    ],
    ids=["missing-authority-field", "extra-authority-field", "extra-contract-field"],
)
def test_explicit_artifact_authority_requires_exact_fields(
    feature_contract: dict[str, str], authority: dict[str, str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        production_model_module.require_expected_artifact_hashes(
            feature_contract, authority, context="test feature_contract"
        )


def test_bundle_export_uses_explicit_name_tuple_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    _, source_clusterer = synthetic_pairwise_bundle
    explicit_hashes = {
        "name_tuples_data_sha256": "e" * 64,
        "orcid_prefix_counts_data_sha256": _V132_ORCID_PREFIX_COUNTS_DATA_SHA256,
        "name_counts_manifest_sha256": "1" * 64,
    }
    source_clusterer.feature_contract.update(explicit_hashes)
    package_loads = 0

    load_name_tuples = production_model_module.load_packaged_name_tuple_artifact

    def counted_load():
        nonlocal package_loads
        package_loads += 1
        return load_name_tuples()

    monkeypatch.setattr(production_model_module, "load_packaged_name_tuple_artifact", counted_load)
    output_dir = tmp_path / "production_model_v10.0"

    _write_pairwise_bundle_with_training_hashes(source_clusterer, output_dir, explicit_hashes, release_version="10.0")

    assert package_loads == 0
    with pytest.raises(ValueError, match="does not match"):
        _load_pairwise_staging_model(output_dir)
    assert package_loads == 1


def test_bundle_export_rejects_training_artifact_hash_mismatch(
    tmp_path: Path,
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    _, source_clusterer = synthetic_pairwise_bundle
    source_clusterer.feature_contract.update(_TEST_EXPLICIT_ARTIFACT_HASHES)
    expected_hashes = {**_TEST_EXPLICIT_ARTIFACT_HASHES, "name_tuples_data_sha256": "e" * 64}

    with pytest.raises(ValueError, match="explicit artifact authority"):
        _write_pairwise_bundle_with_training_hashes(
            source_clusterer, tmp_path / "production_model_v10.0", expected_hashes, release_version="10.0"
        )


def test_finalization_uses_explicit_artifact_authority_instead_of_package_defaults(
    tmp_path: Path,
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    _, source_clusterer = synthetic_pairwise_bundle
    explicit_hashes = {**_TEST_EXPLICIT_ARTIFACT_HASHES, "name_tuples_data_sha256": "e" * 64}
    source_clusterer.feature_contract.update(explicit_hashes)
    pairwise_bundle = tmp_path / "production_model_v10.0"
    _write_pairwise_bundle_with_training_hashes(
        source_clusterer, pairwise_bundle, explicit_hashes, release_version="10.0"
    )
    finalization_args = _prepare_finalization(
        pairwise_bundle, tmp_path / "default-authority", expected_artifact_hashes=explicit_hashes
    )

    with pytest.raises(ValueError, match="canonical artifacts installed with this package"):
        finalize_production_bundle(**finalization_args)

    output_bundle = tmp_path / "explicit-authority"
    finalization_args["output_bundle_dir"] = output_bundle
    finalize_production_bundle(**finalization_args, expected_artifact_hashes=explicit_hashes)

    loaded = load_production_model(
        output_bundle,
        expected_artifact_hashes=explicit_hashes,
    )
    assert loaded.incremental_linker_artifact is not None


@pytest.mark.parametrize("field", sorted(_TEST_CANONICAL_ARTIFACT_HASHES))
def test_canonical_artifact_hashes_feed_pairwise_bundle_binding(
    field: str,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    bundle_dir, _ = synthetic_pairwise_bundle
    original_binding = pairwise_bundle_binding(bundle_dir)
    assert set(original_binding) == {
        "main_booster_sha256",
        "nameless_booster_sha256",
        "ordered_feature_contract_digest",
    }
    config = _read_json(bundle_dir / "clusterer.json")
    if field == "name_tuples_data_sha256":
        changed_hash = "c" * 64
        artifact = replace(production_model_module.load_packaged_name_tuple_artifact(), data_sha256=changed_hash)
        monkeypatch.setattr(production_model_module, "load_packaged_name_tuple_artifact", lambda: artifact)
    else:
        changed_hash = _V132_ORCID_PREFIX_COUNTS_DATA_SHA256
    config["feature_contract"][field] = changed_hash
    _write_json_and_refresh_checksum(bundle_dir, "clusterer.json", config)
    changed_binding = pairwise_bundle_binding(bundle_dir)
    assert changed_binding["ordered_feature_contract_digest"] != original_binding["ordered_feature_contract_digest"]


def test_pairwise_manifest_enforces_identity_and_lifecycle(
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    bundle_dir, _ = synthetic_pairwise_bundle
    manifest_path = bundle_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    assert set(manifest) == {
        "eps_calibration",
        "feature_contract_version",
        "feature_names",
        "format_version",
        "kind",
        "release_version",
        "sha256",
    }
    assert manifest["kind"] == PRODUCTION_MODEL_KIND
    assert manifest["format_version"] == PRODUCTION_MODEL_FORMAT_VERSION
    assert manifest["feature_contract_version"] == PAIRWISE_FEATURE_CONTRACT_VERSION == 4
    assert manifest["release_version"] == "9.9"

    # Accept a retired field from an older release.
    manifest["generated_by_runtime"] = {"retired": True}
    _write_json(manifest_path, manifest)
    _load_pairwise_staging_model(bundle_dir)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda manifest: manifest.update(release_version=" "), "release_version"),
        (lambda manifest: manifest.update(kind="not-a-model"), "bundle kind"),
        (lambda manifest: manifest.update(eps_calibration=None), "Unsupported production bundle lifecycle state"),
        (lambda manifest: manifest.pop("feature_contract_version"), "manifest is missing fields"),
        (lambda manifest: manifest["sha256"].pop("pairwise/main.lgb"), "checksum inventory"),
    ],
    ids=["blank-release", "invalid-kind", "null-lifecycle", "missing-feature-contract", "missing-booster-checksum"],
)
def test_pairwise_manifest_rejects_invalid_fields(
    synthetic_pairwise_bundle: tuple[Path, Clusterer], mutate: Callable[[dict[str, Any]], None], message: str
) -> None:
    bundle_dir, _ = synthetic_pairwise_bundle
    manifest_path = bundle_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    mutate(manifest)
    _write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match=message):
        _load_pairwise_staging_model(bundle_dir)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("format_version", True),
        ("feature_contract_version", 3),
        ("feature_contract_version", PAIRWISE_FEATURE_CONTRACT_VERSION + 1),
    ],
    ids=["boolean-format-version", "old-feature-contract", "future-feature-contract"],
)
def test_pairwise_manifest_rejects_invalid_versions_before_opening_boosters(
    synthetic_pairwise_bundle: tuple[Path, Clusterer], field: str, value: bool | int
) -> None:
    bundle_dir, _ = synthetic_pairwise_bundle
    (bundle_dir / "pairwise" / "main.lgb").unlink()
    manifest_path = bundle_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    manifest[field] = value
    _write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match=field):
        _load_pairwise_staging_model(bundle_dir)


def test_pairwise_staging_model_rejects_a_stale_native_extension(
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir, _ = synthetic_pairwise_bundle
    extension = runtime.load_s2and_rust_extension()
    monkeypatch.delattr(extension, "PAIRWISE_FEATURE_CONTRACT_VERSION")
    runtime._load_installed_rust_extension.cache_clear()

    with pytest.raises(RuntimeError, match="pairwise feature contract mismatch.*rebuild"):
        _load_pairwise_staging_model(bundle_dir)


def test_pairwise_model_rejects_changed_column_order_with_equal_width(
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    bundle_dir, _ = synthetic_pairwise_bundle
    manifest_path = bundle_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    columns = manifest["feature_names"]["main"]
    columns[0], columns[1] = columns[1], columns[0]
    _write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match="feature_names must match the runtime ordered feature names"):
        _load_pairwise_staging_model(bundle_dir)
    with pytest.raises(ValueError, match="feature_names must match the runtime ordered feature names"):
        pairwise_bundle_binding(bundle_dir)


@pytest.mark.parametrize(
    ("section", "updates", "message"),
    [
        ("cluster_model", {"eps": float("nan")}, "must be finite"),
        ("cluster_model", {"eps": True}, "must be numeric"),
        (None, {"incremental_mean_min_hybrid_weight": False}, "must be numeric"),
        ("cluster_model", {"family": "Other"}, "exact FastCluster"),
        # The close-pair fields come as a pair, with the bonus on.
        ("cluster_model", {"close_pair_bonus": 8.0}, "exact FastCluster"),
        ("cluster_model", {"close_pair_bonus": 0.0, "close_pair_distance": 0.05}, "close-pair bonus needs"),
        ("cluster_model", {"close_pair_bonus": 8.0, "close_pair_distance": 0.0}, "close-pair bonus needs"),
        ("cluster_model", {"close_pair_bonus": 1e12, "close_pair_distance": 0.05}, "close-pair bonus needs"),
        (
            "cluster_model",
            {"linkage": "single", "close_pair_bonus": 8.0, "close_pair_distance": 0.05},
            "close-pair bonus needs",
        ),
        (None, {"unknown_runtime_field": 1}, "field mismatch"),
        (None, {"incremental_seed_score_mode": "unsupported"}, "incremental_seed_score_mode"),
        (None, {"incremental_mean_min_hybrid_weight": 2.0}, "hybrid_weight must be in"),
    ],
    ids=[
        "nonfinite-eps",
        "boolean-eps",
        "boolean-hybrid-weight",
        "unknown-cluster-family",
        "missing-close-pair-distance",
        "zero-close-pair-bonus",
        "zero-close-pair-distance",
        "oversized-close-pair-bonus",
        "single-linkage-with-close-pair-bonus",
        "unknown-runtime-field",
        "unknown-seed-score-mode",
        "out-of-range-hybrid-weight",
    ],
)
def test_clusterer_config_rejects_nonfinite_unknown_and_contradictory_values(
    synthetic_pairwise_bundle: tuple[Path, Clusterer], section: str | None, updates: dict[str, Any], message: str
) -> None:
    bundle_dir, _ = synthetic_pairwise_bundle
    config = _read_json(bundle_dir / "clusterer.json")
    (config if section is None else config[section]).update(updates)
    _write_json_and_refresh_checksum(bundle_dir, "clusterer.json", config)
    with pytest.raises(ValueError, match=message):
        _load_pairwise_staging_model(bundle_dir)


def test_pairwise_fixture_preserves_edge_values_and_enforces_tolerance(
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    bundle_dir, _ = synthetic_pairwise_bundle
    for model_name in ("main", "nameless"):
        fixture_path = bundle_dir / "pairwise" / f"{model_name}_prediction_fixture.json"
        fixture = json.loads(
            fixture_path.read_text(encoding="utf-8"),
            parse_constant=lambda value, name=model_name: pytest.fail(
                f"{name} fixture contains nonstandard JSON value {value}"
            ),
        )
        features = np.asarray(fixture["features"], dtype=np.float64)
        assert features.shape[0] == 10, model_name
        assert np.isfinite(features[:8]).all(), model_name
        assert fixture["features"][-2] == [None] * features.shape[1], model_name
        assert np.isnan(features[-2]).all(), model_name
        np.testing.assert_array_equal(features[-1], np.zeros(features.shape[1]), err_msg=model_name)
        assert fixture["feature_source"] == "numpy_default_rng_normal_with_all_missing_and_zero_rows", model_name

        classifier = NativeLightGBMBinaryClassifier(bundle_dir / "pairwise" / f"{model_name}.lgb", n_jobs=1)
        production_model_module._validate_pairwise_fixture(classifier, fixture_path)

    relpath = "pairwise/main_prediction_fixture.json"
    fixture = _read_json(bundle_dir / relpath)
    fixture["expected_probabilities"] = np.ones_like(fixture["expected_probabilities"]).tolist()
    fixture["rtol"] = 1e9
    _write_json_and_refresh_checksum(bundle_dir, relpath, fixture)

    with pytest.raises(ValueError, match="tolerances must both equal"):
        _load_pairwise_staging_model(bundle_dir)


def test_native_classifier_scores_in_bounded_float32_chunks(
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    bundle_dir, _ = synthetic_pairwise_bundle
    model_path = bundle_dir / "pairwise" / "main.lgb"
    classifier = NativeLightGBMBinaryClassifier(model_path, n_jobs=1)

    native_scorer = classifier._rust_scorer

    class CountingScorer:
        row_counts: list[int] = []

        def num_features(self):
            return native_scorer.num_features()

        def predict_proba_positive_f32(
            self,
            features: np.ndarray,
            *,
            num_threads: int | None = None,
        ) -> np.ndarray:
            self.row_counts.append(int(features.shape[0]))
            return native_scorer.predict_proba_positive_f32(features, num_threads=num_threads)

    scorer = CountingScorer()
    classifier._scorer = scorer  # noqa: SLF001
    matrix = np.ascontiguousarray(
        np.random.default_rng(20260709).normal(size=(5, scorer.num_features())),
        dtype=np.float32,
    )

    full = classifier.predict_proba_positive(matrix)
    chunked = classifier.predict_proba_positive(matrix, max_rows_per_chunk=2)

    np.testing.assert_array_equal(chunked, full)
    assert scorer.row_counts == [5, 2, 2, 1]
    with pytest.raises(ValueError, match="C-contiguous"):
        classifier.predict_proba_positive(matrix[:, ::-1], max_rows_per_chunk=2)


def test_pairwise_stage_publication_failure_leaves_target_absent_and_is_retry_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    _, source_clusterer = synthetic_pairwise_bundle
    output_bundle = tmp_path / "production_model_v9.8"
    real_replace = production_bundle_module.os.replace
    failed = False

    def fail_publish_once(source: str | Path, destination: str | Path) -> None:
        nonlocal failed
        if not failed and Path(destination) == output_bundle:
            failed = True
            raise OSError("injected pairwise publication failure")
        real_replace(source, destination)

    monkeypatch.setattr(production_bundle_module.os, "replace", fail_publish_once)
    with pytest.raises(OSError, match="injected pairwise publication failure"):
        write_pairwise_production_bundle(source_clusterer, output_bundle, release_version="9.8")
    assert not output_bundle.exists()
    assert not list(output_bundle.parent.glob(f".{output_bundle.name}.staging-*"))

    monkeypatch.setattr(production_bundle_module.os, "replace", real_replace)
    summary = write_pairwise_production_bundle(source_clusterer, output_bundle, release_version="9.8")
    assert summary.bundle_dir == output_bundle
    assert _load_pairwise_staging_model(output_bundle).production_model_release_version == "9.8"


def test_eps_finalization_failures_clean_stage_and_are_retry_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pending_pairwise_bundle: Path,
) -> None:
    source_bundle = pending_pairwise_bundle
    output_bundle = tmp_path / "eps" / "production_model_v9.9"
    source_manifest = source_bundle / "manifest.json"
    original_manifest = source_manifest.read_bytes()
    expected_manifest_sha256 = hashlib.sha256(original_manifest).hexdigest()
    new_eps = 0.37
    staging_pattern = f".{output_bundle.name}.staging-*"

    real_load = production_bundle_module._load_pairwise_staging_model

    def fail_staged_validation(bundle_dir: Path, **kwargs: Any) -> Any:
        if Path(bundle_dir) != source_bundle:
            raise ValueError("injected EPS validation failure")
        return real_load(bundle_dir, **kwargs)

    monkeypatch.setattr(production_bundle_module, "_load_pairwise_staging_model", fail_staged_validation)
    with pytest.raises(ValueError, match="injected EPS validation failure"):
        finalize_pairwise_eps(
            source_bundle_dir=source_bundle,
            output_bundle_dir=output_bundle,
            expected_manifest_sha256=expected_manifest_sha256,
            new_eps=new_eps,
        )
    assert not output_bundle.exists()
    assert not list(output_bundle.parent.glob(staging_pattern))
    assert source_manifest.read_bytes() == original_manifest

    monkeypatch.setattr(production_bundle_module, "_load_pairwise_staging_model", real_load)
    real_replace = production_bundle_module.os.replace

    def fail_publication(source: str | Path, destination: str | Path) -> None:
        if Path(destination) == output_bundle:
            raise OSError("injected EPS publication failure")
        real_replace(source, destination)

    monkeypatch.setattr(production_bundle_module.os, "replace", fail_publication)
    with pytest.raises(OSError, match="injected EPS publication failure"):
        finalize_pairwise_eps(
            source_bundle_dir=source_bundle,
            output_bundle_dir=output_bundle,
            expected_manifest_sha256=expected_manifest_sha256,
            new_eps=new_eps,
        )
    assert not output_bundle.exists()
    assert not list(output_bundle.parent.glob(staging_pattern))
    assert source_manifest.read_bytes() == original_manifest

    monkeypatch.setattr(production_bundle_module.os, "replace", real_replace)
    summary = finalize_pairwise_eps(
        source_bundle_dir=source_bundle,
        output_bundle_dir=output_bundle,
        expected_manifest_sha256=expected_manifest_sha256,
        new_eps=new_eps,
    )

    manifest = _read_json(summary.manifest_path)
    assert summary.bundle_dir == output_bundle
    assert summary.release_version == "9.9"
    assert summary.eps_calibration == CALIBRATED_EPS_CALIBRATION
    assert summary.manifest_path == output_bundle / "manifest.json"
    assert not list(output_bundle.parent.glob(staging_pattern))
    published_config = _read_json(output_bundle / "clusterer.json")
    assert published_config["cluster_model"]["eps"] == new_eps
    assert manifest["eps_calibration"] == CALIBRATED_EPS_CALIBRATION
    with pytest.raises(ValueError, match="lifecycle mismatch"):
        finalize_pairwise_eps(
            source_bundle_dir=output_bundle,
            output_bundle_dir=tmp_path / "double-calibrated" / "production_model_v9.9",
            expected_manifest_sha256=hashlib.sha256((output_bundle / "manifest.json").read_bytes()).hexdigest(),
            new_eps=0.41,
        )


def test_eps_finalization_writes_the_close_pair_bonus_and_the_loader_applies_it(
    tmp_path: Path,
    pending_pairwise_bundle: Path,
) -> None:
    source_bundle = pending_pairwise_bundle
    manifest_sha256 = hashlib.sha256((source_bundle / "manifest.json").read_bytes()).hexdigest()
    plain_bundle = tmp_path / "plain" / "production_model_v9.9"
    bonus_bundle = tmp_path / "bonus" / "production_model_v9.9"

    finalize_pairwise_eps(
        source_bundle_dir=source_bundle,
        output_bundle_dir=plain_bundle,
        expected_manifest_sha256=manifest_sha256,
        new_eps=0.41,
    )
    finalize_pairwise_eps(
        source_bundle_dir=source_bundle,
        output_bundle_dir=bonus_bundle,
        expected_manifest_sha256=manifest_sha256,
        new_eps=0.41,
        close_pair_bonus=8.0,
        close_pair_distance=0.05,
    )

    # Without the bonus the bundle keeps the two-field shape that older libraries read.
    plain_config = _read_json(plain_bundle / "clusterer.json")
    assert plain_config["cluster_model"] == {"eps": 0.41, "linkage": "average"}
    bonus_config = _read_json(bonus_bundle / "clusterer.json")
    assert bonus_config["cluster_model"] == {
        "close_pair_bonus": 8.0,
        "close_pair_distance": 0.05,
        "eps": 0.41,
        "linkage": "average",
    }
    plain, bonus = _load_pairwise_staging_model(plain_bundle), _load_pairwise_staging_model(bonus_bundle)
    assert (plain.cluster_model.close_pair_bonus, plain.cluster_model.close_pair_distance) == (0.0, 0.0)
    assert (bonus.cluster_model.close_pair_bonus, bonus.cluster_model.close_pair_distance) == (8.0, 0.05)
    assert bonus.best_params == bonus_config["cluster_model"]
    # Plain linkage replaces a bonus that the source bundle already carried.
    source_config = _read_json(source_bundle / "clusterer.json")
    source_config["cluster_model"] |= {"close_pair_bonus": 8.0, "close_pair_distance": 0.05}
    _write_json_and_refresh_checksum(source_bundle, "clusterer.json", source_config)
    cleared_bundle = tmp_path / "cleared" / "production_model_v9.9"
    finalize_pairwise_eps(
        source_bundle_dir=source_bundle,
        output_bundle_dir=cleared_bundle,
        expected_manifest_sha256=hashlib.sha256((source_bundle / "manifest.json").read_bytes()).hexdigest(),
        new_eps=0.41,
    )
    assert _read_json(cleared_bundle / "clusterer.json")["cluster_model"] == {
        "eps": 0.41,
        "linkage": "average",
    }
    assert _load_pairwise_staging_model(cleared_bundle).cluster_model.close_pair_bonus == 0.0
    # A bundle written from the loaded model carries the same linkage settings.
    rewritten = tmp_path / "rewritten" / "production_model_v9.9"
    write_pairwise_production_bundle(bonus, rewritten)
    assert _read_json(rewritten / "clusterer.json")["cluster_model"] == bonus_config["cluster_model"]


def test_bundle_export_rejects_unrecordable_correction_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    # A loaded model gets the class default back, so export refuses a setting it cannot record.
    _, source_clusterer = synthetic_pairwise_bundle

    # Reject settings that would silently revert after export.
    for setting, value in (
        ("name_conflict_repair_max_distance", None),
        ("orcid_name_waiver", None),
        ("orcid_join", False),
        ("name_conflict_repair_rounds", 1),
    ):
        message = "no longer exist" if setting == "name_conflict_repair_rounds" else f"cannot record {setting}"
        with monkeypatch.context() as changed:
            changed.setattr(source_clusterer, setting, value, raising=False)
            with pytest.raises(ValueError, match=message):
                write_pairwise_production_bundle(source_clusterer, tmp_path / "rejected" / "production_model_v9.9")

    source_clusterer.name_conflict_repair_max_distance = Clusterer.name_conflict_repair_max_distance
    source_clusterer.orcid_name_waiver = Clusterer.orcid_name_waiver
    monkeypatch.setattr(Clusterer, "year_gap_split", False)
    with pytest.raises(ValueError, match="cannot record year_gap_split"):
        write_pairwise_production_bundle(source_clusterer, tmp_path / "class" / "production_model_v9.9")


def test_pending_pairwise_loader_requires_placeholder_eps(pending_pairwise_bundle: Path) -> None:
    with pytest.raises(ValueError, match="No default production model is declared"):
        load_production_model()
    pending_bundle = pending_pairwise_bundle
    pending_clusterer = _load_pairwise_staging_model(
        pending_bundle,
        expected_eps_calibration=PENDING_EPS_CALIBRATION,
    )
    assert pending_clusterer.best_params is None
    with pytest.raises(ValueError, match="lifecycle mismatch"):
        _load_pairwise_staging_model(pending_bundle)
    with pytest.raises(ValueError, match="lifecycle mismatch"):
        pairwise_bundle_binding(pending_bundle)

    config = _read_json(pending_bundle / "clusterer.json")
    config["cluster_model"]["eps"] = 0.4
    _write_json_and_refresh_checksum(pending_bundle, "clusterer.json", config)

    with pytest.raises(ValueError, match="Pending pairwise bundle EPS must be 0.5"):
        _load_pairwise_staging_model(
            pending_bundle,
            expected_eps_calibration=PENDING_EPS_CALIBRATION,
        )


@pytest.mark.parametrize(
    "relative_path",
    ["reproducibility/pairwise_training_config.json", "reproducibility/pairwise_training_summary.json"],
    ids=["training-config", "training-summary"],
)
def test_pairwise_reproducibility_files_are_manifest_bound(
    tmp_path: Path,
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
    relative_path: str,
) -> None:
    _, source_clusterer = synthetic_pairwise_bundle
    source_clusterer.feature_contract.update(_TEST_EXPLICIT_ARTIFACT_HASHES)
    output_dir = tmp_path / "production_model_v9.8"
    write_pairwise_production_bundle(
        source_clusterer,
        output_dir,
        release_version="9.8",
        pairwise_training_config={
            "training_seed": 7,
            "input_artifact_hashes": dict(_TEST_EXPLICIT_ARTIFACT_HASHES),
        },
        pairwise_training_summary={"pair_count": 11, "optional_diagnostic": float("nan")},
    )
    loaded = _load_pairwise_staging_model(output_dir, expected_artifact_hashes=_TEST_EXPLICIT_ARTIFACT_HASHES)
    assert isinstance(loaded, Clusterer)
    summary = _read_json(output_dir / "reproducibility" / "pairwise_training_summary.json")
    assert np.isnan(summary["optional_diagnostic"])

    path = output_dir / relative_path
    original = path.read_bytes()
    path.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="checksum mismatch"):
        _load_pairwise_staging_model(output_dir)
    path.write_bytes(original)
    _load_pairwise_staging_model(output_dir)


def test_finalization_publishes_with_one_rename_and_is_retry_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    bundle_dir, source_clusterer = synthetic_pairwise_bundle
    output_bundle = tmp_path / "complete" / "production_model_v9.9"
    finalization_args = _prepare_finalization(bundle_dir, output_bundle)
    original_manifest = (bundle_dir / "manifest.json").read_bytes()
    stale_path = bundle_dir / "reproducibility" / "stale-sensitive.json"
    stale_path.parent.mkdir()
    stale_path.write_text('{"secret": true}', encoding="utf-8")
    real_replace = production_bundle_module.os.replace

    clusterer_config = _read_json(bundle_dir / "clusterer.json")
    assert "incremental_phase_a_pair_batch_target_multiple" not in clusterer_config
    with pytest.raises(ValueError, match="lifecycle mismatch"):
        load_production_model(bundle_dir)

    failed = False

    def fail_publication_once(source: str | Path, destination: str | Path) -> None:
        nonlocal failed
        if not failed and Path(destination) == output_bundle:
            failed = True
            raise OSError("injected publication failure")
        real_replace(source, destination)

    monkeypatch.setattr(production_bundle_module.os, "replace", fail_publication_once)
    with pytest.raises(OSError, match="injected publication failure"):
        finalize_production_bundle(**finalization_args)

    assert not output_bundle.exists()
    assert not list(output_bundle.parent.glob(".production_model_v9.9.staging-*"))
    assert (bundle_dir / "manifest.json").read_bytes() == original_manifest
    _load_pairwise_staging_model(bundle_dir)
    assert not (bundle_dir / "incremental_linker").exists()

    monkeypatch.setattr(production_bundle_module.os, "replace", real_replace)
    summary = finalize_production_bundle(**finalization_args)

    assert summary.bundle_dir == output_bundle
    assert not (output_bundle / "reproducibility" / stale_path.name).exists()
    loaded = load_production_model(output_bundle)
    assert loaded.production_model_release_version == "9.9"
    assert loaded.incremental_linker_artifact_dir is not None
    assert loaded.incremental_linker_artifact is not None
    assert loaded.nameless_featurizer_info is not None
    assert Path(loaded.incremental_linker_artifact_dir) == output_bundle / "incremental_linker"
    assert loaded.incremental_linker_artifact.artifact_dir == output_bundle / "incremental_linker"
    restored = pickle.loads(pickle.dumps(loaded))
    assert restored.incremental_linker_artifact.artifact_dir == output_bundle / "incremental_linker"
    assert copy.deepcopy(loaded).incremental_linker_artifact is loaded.incremental_linker_artifact
    manifest = _read_json(output_bundle / "manifest.json")
    assert manifest == {
        "eps_calibration": CALIBRATED_EPS_CALIBRATION,
        "feature_contract_version": PAIRWISE_FEATURE_CONTRACT_VERSION,
        "feature_names": {
            "main": loaded.featurizer_info.get_feature_names(),
            "nameless": loaded.nameless_featurizer_info.get_feature_names(),
        },
        "format_version": PRODUCTION_MODEL_FORMAT_VERSION,
        "kind": PRODUCTION_MODEL_KIND,
        "release_version": "9.9",
        "sha256": manifest["sha256"],
    }

    with pytest.raises(FileExistsError, match="requires a new directory"):
        finalize_production_bundle(**finalization_args)
    with pytest.raises(FileExistsError, match="already exists"):
        write_pairwise_production_bundle(source_clusterer, bundle_dir)


@pytest.mark.parametrize(
    ("published", "relpath", "field", "message"),
    [
        (False, "target.json", "variant", "target_spec_digest"),
        (False, "linker/metadata.json", "pairwise_bundle_binding_digest", "pairwise_bundle_binding_digest"),
        (False, "linker/metadata.json", "booster_sha256", "booster_sha256 mismatch"),
        (True, "reproducibility/incremental_linker_training_target.json", "variant", "target_spec_digest"),
        (True, "incremental_linker/metadata.json", "pairwise_bundle_binding_digest", "pairwise_bundle_binding_digest"),
    ],
    ids=["staging-target", "staging-binding", "staging-booster", "published-target", "published-binding"],
)
def test_linker_identity_rejected_before_publication_and_after_rehash(
    finalization: _FinalizationArgs, published: bool, relpath: str, field: str, message: str
) -> None:
    output = finalization["output_bundle_dir"]
    if published:
        finalize_production_bundle(**finalization)

    path = (output if published else finalization["target_json"].parent) / relpath
    original = path.read_bytes()
    payload = json.loads(original)
    payload[field] = "f" * 64
    _write_json(path, payload)
    if published:
        _refresh_manifest_checksum(output, relpath)
    with pytest.raises(ValueError, match=message):
        if published:
            load_production_model(output)
        else:
            finalize_production_bundle(**finalization)
    assert output.exists() is published
    path.write_bytes(original)
    if published:
        _refresh_manifest_checksum(output, relpath)
    _load_pairwise_staging_model(finalization["pairwise_bundle_dir"])


def test_normal_load_hashes_each_declared_file_exactly_once(
    finalization: _FinalizationArgs, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_bundle = finalization["output_bundle_dir"]
    finalize_production_bundle(**finalization)

    manifest_hashes: list[str] = []
    standalone_artifact_hashes: list[str] = []
    real_manifest_sha256 = production_model_module._sha256_file
    real_artifact_sha256 = incremental_artifact_module._sha256_file

    def counting_manifest_sha256(path: Path) -> str:
        manifest_hashes.append(Path(path).resolve().as_posix())
        return real_manifest_sha256(path)

    def counting_artifact_sha256(path: Path) -> str:
        standalone_artifact_hashes.append(Path(path).resolve().as_posix())
        return real_artifact_sha256(path)

    monkeypatch.setattr(production_model_module, "_sha256_file", counting_manifest_sha256)
    monkeypatch.setattr(incremental_artifact_module, "_sha256_file", counting_artifact_sha256)
    clusterer = load_production_model(output_bundle)

    manifest = _read_json(output_bundle / "manifest.json")
    for classifier, model_file in (
        (clusterer.classifier, "pairwise/main.lgb"),
        (clusterer.nameless_classifier, "pairwise/nameless.lgb"),
    ):
        assert classifier is not None
        expected_fingerprint = ("native_lightgbm", manifest["sha256"][model_file], classifier.n_features_in_)
        assert classifier.cache_fingerprint() == expected_fingerprint
        assert classifier.cache_fingerprint() == expected_fingerprint
    expected = sorted((output_bundle / relpath).resolve().as_posix() for relpath in manifest["sha256"])
    assert sorted(manifest_hashes) == expected
    assert standalone_artifact_hashes == []
    with monkeypatch.context() as restore:
        restore.setattr(production_model_module, "_sha256_file", real_manifest_sha256)
        restore.setattr(incremental_artifact_module, "_sha256_file", real_artifact_sha256)
        requested = load_production_model(output_bundle, n_jobs=3)
    assert clusterer.n_jobs == 1
    assert requested.nameless_classifier is not None
    assert (requested.n_jobs, requested.classifier.n_jobs, requested.nameless_classifier.n_jobs) == (3, 3, 3)
    with pytest.raises(ValueError, match="n_jobs must not be zero"):
        load_production_model(output_bundle, n_jobs=0)


@pytest.mark.parametrize("explicit_authority", [False, True], ids=["package-authority", "explicit-authority"])
def test_load_production_model_rejects_an_unknown_orcid_prefix_hash(
    finalization: _FinalizationArgs, explicit_authority: bool
) -> None:
    output_bundle = finalization["output_bundle_dir"]
    finalize_production_bundle(**finalization)
    config = _read_json(output_bundle / "clusterer.json")
    unknown_hash = "c" * 64
    hashes = {
        **config["feature_contract"],
        "orcid_prefix_counts_data_sha256": unknown_hash,
        "name_counts_manifest_sha256": "d" * 64,
    }
    config["feature_contract"] = hashes
    _write_json_and_refresh_checksum(output_bundle, "clusterer.json", config)

    with pytest.raises(ValueError, match=f"Unknown orcid_prefix_counts_data_sha256.*{unknown_hash}"):
        load_production_model(output_bundle, expected_artifact_hashes=hashes if explicit_authority else None)


@pytest.mark.parametrize(
    ("release_version", "bundle_kind", "eps_calibration", "message"),
    [
        ("   ", "pairwise_only", "calibrated", "release_version must be a nonempty trimmed string"),
        ("9.9", "complete", "pending", "Unsupported production bundle lifecycle state"),
        ("9.9", "pairwise_only", "unknown", "Unsupported production bundle lifecycle state"),
        ("9.9", "unknown", "calibrated", "Unsupported production bundle lifecycle state"),
    ],
    ids=["blank-release", "pending-complete-bundle", "unknown-calibration", "unknown-kind"],
)
def test_manifest_writer_rejects_invalid_contracts_without_publishing(
    tmp_path: Path, release_version: str, bundle_kind: str, eps_calibration: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        # Pass out-of-contract strings to exercise runtime validation.
        production_bundle_module.write_production_manifest(
            tmp_path,
            release_version=release_version,
            bundle_kind=bundle_kind,  # ty: ignore[invalid-argument-type]
            eps_calibration=eps_calibration,  # ty: ignore[invalid-argument-type]
        )
    assert not (tmp_path / "manifest.json").exists()


def test_manifest_writer_rejects_non_file_artifact_without_publishing(tmp_path: Path) -> None:
    files = production_bundle_module.production_manifest_files(
        bundle_kind=PAIRWISE_ONLY_BUNDLE_KIND,
        include_pairwise_reproducibility=False,
    )
    for relpath in files.values():
        path = tmp_path / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"payload")
    (tmp_path / "clusterer.json").unlink()
    (tmp_path / "clusterer.json").mkdir()

    with pytest.raises(FileNotFoundError, match="missing or not a regular file"):
        production_bundle_module.write_production_manifest(
            tmp_path,
            release_version="9.9",
            bundle_kind=PAIRWISE_ONLY_BUNDLE_KIND,
            eps_calibration=CALIBRATED_EPS_CALIBRATION,
        )
    assert not (tmp_path / "manifest.json").exists()


def test_rebinding_the_name_count_index_changes_only_the_bound_metadata(
    tmp_path: Path,
    explicit_pairwise_bundle: tuple[Path, Clusterer],
) -> None:
    """Bind a complete model to another index and keep every trained file."""
    from scripts.release.rebind_name_counts_index import rebind_name_counts_index
    from tests.helpers import tiny_name_counts_index_path

    bundle_dir, _ = explicit_pairwise_bundle
    source = tmp_path / "complete" / "production_model_v9.9"
    finalize_production_bundle(
        **_prepare_finalization(bundle_dir, source, expected_artifact_hashes=_TEST_EXPLICIT_ARTIFACT_HASHES),
        expected_artifact_hashes=_TEST_EXPLICIT_ARTIFACT_HASHES,
    )
    output = tmp_path / "rebound" / "production_model_v9.10"

    report = rebind_name_counts_index(
        source_model=source,
        name_counts_index=Path(tiny_name_counts_index_path()),
        output_model=output,
        release_version="9.10",
    )

    loaded = load_production_model(output)
    index_hash = tiny_name_counts_index().manifest_sha256
    assert loaded.production_model_release_version == "9.10"
    assert loaded.feature_contract["name_counts_manifest_sha256"] == index_hash
    assert report["output_name_counts_manifest_sha256"] == index_hash != report["source_name_counts_manifest_sha256"]
    changed = {
        path.relative_to(output).as_posix()
        for path in output.rglob("*")
        if path.is_file() and path.read_bytes() != (source / path.relative_to(output)).read_bytes()
    }
    assert changed == {"clusterer.json", "incremental_linker/metadata.json", "manifest.json"}
    # The source stays loadable, and a second run refuses to overwrite.
    load_production_model(source)
    with pytest.raises(FileExistsError, match="Output model already exists"):
        rebind_name_counts_index(
            source_model=source,
            name_counts_index=Path(tiny_name_counts_index_path()),
            output_model=output,
            release_version="9.10",
        )

    with pytest.raises(ValueError, match="inside the source"):
        rebind_name_counts_index(
            source_model=source,
            name_counts_index=Path(tiny_name_counts_index_path()),
            output_model=source / "rebound",
            release_version="9.10",
        )
    assert not (source / "rebound").exists()


def test_pairwise_eps_publication_preserves_contract(
    tmp_path: Path, synthetic_pairwise_bundle: tuple[Path, Clusterer]
) -> None:
    contract = PAIRWISE_FEATURE_CONTRACT_VERSION
    _, clusterer = synthetic_pairwise_bundle
    source, output = tmp_path / "pending", tmp_path / "calibrated"
    write_pairwise_production_bundle(clusterer, source, release_version="1.4", eps_calibration=PENDING_EPS_CALIBRATION)
    manifest = source / "manifest.json"
    assert _read_json(manifest)["feature_contract_version"] == contract
    finalize_pairwise_eps(
        source_bundle_dir=source,
        output_bundle_dir=output,
        expected_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        new_eps=0.37,
    )
    assert _read_json(output / "manifest.json")["feature_contract_version"] == contract
