from __future__ import annotations

import json
import re
import shlex
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from hyperopt import hp
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from s2and import production_training_contract
from s2and._sha256 import sha256_file
from s2and.consts import _PACKAGE_DATA_DIR
from s2and.model_pairwise import PairwiseModeler
from s2and.name_counts_index import NameCountsIndex
from s2and.name_tuple_artifact import NameTupleArtifact
from s2and.orcid_prefix_counts import ORCID_PREFIX_DATA_FILENAME, LoadedOrcidPrefixCounts
from scripts.pairwise import train_pairwise
from tests.fixture_templates import copy_template
from tests.helpers import pairwise_training_args as _args

pytestmark = pytest.mark.tooling


@pytest.mark.parametrize("document", ["docs/release.md", "docs/reproduce.md"])
def test_documented_pairwise_refit_uses_the_released_recipe(document: str) -> None:
    text = (Path(__file__).resolve().parents[1] / document).read_text(encoding="utf-8")
    text = text.replace("\\\n", " ").replace("`\n", " ")
    commands = re.findall(
        r"python (?:-m scripts\.pairwise\.train_pairwise|scripts/pairwise/train_pairwise\.py) (.+)", text
    )
    assert commands
    for command in commands:
        flags = ["1" if part == "$N" else part for part in shlex.split(command)]
        args = train_pairwise.build_parser().parse_args(flags)
        assert args.block_inputs is None
        assert args.incumbent_parameters == Path("incumbents.json")
        assert (args.random_seed, args.n_iter, args.train_pairs_size, args.validation_pairs_size) == (
            1111,
            50,
            100000,
            10000,
        )


def _artifact_authority(*, tuple_hash: str = "a" * 64) -> train_pairwise.ProductionArtifactAuthority:
    return train_pairwise.ProductionArtifactAuthority(
        name_counts_index=NameCountsIndex(native=SimpleNamespace(name_counts_manifest_sha256="d" * 64), path="counts"),
        name_tuples=NameTupleArtifact(data_sha256="a" * 64, pairs=frozenset()),
        orcid_prefix_counts=LoadedOrcidPrefixCounts(counts={}, name_tuples_sha256=tuple_hash, data_sha256="b" * 64),
    )


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture(scope="module")
def _plan_template(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Write an Arrow model plan whose files only need stable digests for preflight."""

    root = tmp_path_factory.mktemp("pairwise-model-plan")
    datasets = {}
    names = (*train_pairwise.DEFAULT_SOURCE_DATASET_NAMES, "inventors_s2and", "patents", "augmented")
    for name in names:
        dataset_dir = root / "planned_inputs" / name
        dataset_dir.mkdir(parents=True)
        roles = {
            "arrow": "manifest.json",
            "heldout_pairs": "test_pairs.json",
            **(
                {"train_pairs": "train_pairs.csv", "val_pairs": "val_pairs.csv"}
                if name == "augmented"
                else {"clusters": f"{name}_clusters.json", "heldout_blocks": "test_blocks.json"}
            ),
        }
        files = {}
        for role, filename in roles.items():
            path = dataset_dir / filename
            text = (
                "signature_id_1,signature_id_2,label\nmedline___a,medline___b,1\n"
                if role in {"train_pairs", "val_pairs"}
                else f"{name}:{role}\n"
            )
            path.write_text(text, encoding="utf-8")
            files[role] = {"path": str(path), "sha256": sha256_file(path)}
        datasets[name] = files
    _write_json(
        root / "model_plan.json",
        {
            "release_version": "9.9",
            "datasets": datasets,
            "eps": {"grid": [0.3, 0.5, 0.7], "minimum_dataset_f1": 0.0, "minimum_signature_weighted_f1": 0.0},
        },
    )

    def snapshot() -> dict[Path, str]:
        return {path.relative_to(root): sha256_file(path) for path in root.rglob("*") if path.is_file()}

    original = snapshot()
    yield root
    assert snapshot() == original


@pytest.fixture
def model_plan(_plan_template: Path, tmp_path: Path) -> Path:
    copy_template(_plan_template, tmp_path)
    return tmp_path / "model_plan.json"


def _select_datasets(path: Path, *names: str) -> Path:
    payload = json.loads(path.read_bytes())
    payload["datasets"] = {name: payload["datasets"][name] for name in names}
    _write_json(path, payload)
    return path


def test_preflight_loads_only_declared_arrow_datasets(tmp_path: Path, model_plan: Path) -> None:
    dataset_names = ("inventors_s2and", "patents", "augmented")
    args = _args(tmp_path, model_plan=_select_datasets(model_plan, *dataset_names))

    plan = train_pairwise._preflight_pairwise(args)
    config = train_pairwise._training_config(args, plan, artifact_hashes={})

    assert plan.dataset_names == tuple(plan.arrow_dirs) == dataset_names
    assert config["source_dataset_names"] == list(dataset_names)
    assert plan.release_version == "9.9"
    assert plan.datasets["inventors_s2and"].split_mode == "random_blocks"
    assert plan.datasets["augmented"].split_mode == "fixed_pairs"
    assert config["model_plan_content_sha256"] == plan.model_plan_content_sha256
    assert "release_version" not in config
    assert all(
        isinstance(path, str) for dataset in config["dataset_inputs"].values() for path in dataset["files"].values()
    )
    assert config["featurization_backend"] == "rust_from_model_plan_arrow"
    assert "chunk_size" not in config
    for name, spec in config["dataset_inputs"].items():
        assert (plan.release_root / spec["arrow_dir"]).resolve() == tmp_path / "planned_inputs" / name
        assert not Path(spec["arrow_dir"]).is_absolute()
        assert set(spec) == {"arrow_dir", "files", "split_mode"}
    assert list(plan.matrix_work_dir.iterdir()) == []


def test_preflight_requires_fixed_pairs_for_the_augmented_dataset(tmp_path: Path, model_plan: Path) -> None:
    payload = json.loads(model_plan.read_bytes())
    payload["datasets"] = dict.fromkeys(("patents", "augmented"), payload["datasets"]["patents"])
    _write_json(model_plan, payload)
    with pytest.raises(SystemExit, match="model plan augmented dataset requires fixed train and validation pairs"):
        train_pairwise._preflight_pairwise(_args(tmp_path, model_plan=model_plan))


def test_training_rejects_source_mutation_before_loading_artifacts_or_data(
    tmp_path: Path,
    model_plan: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed_file = tmp_path / "planned_inputs/aminer/aminer_clusters.json"
    changed_file.write_text("mutated after preflight\n", encoding="utf-8")
    args = _args(tmp_path, model_plan=model_plan)
    monkeypatch.setattr(
        train_pairwise,
        "load_packaged_artifact_authority",
        lambda **_kwargs: pytest.fail("artifact loading must not run"),
    )
    monkeypatch.setattr(
        train_pairwise, "load_development_dataset", lambda *_args, **_kwargs: pytest.fail("data must not load")
    )

    with pytest.raises(ValueError, match="model file digest mismatch"):
        train_pairwise.train_pairwise_bundle(args)


def test_augmented_dataset_contract_is_checked_before_featurization(
    tmp_path: Path,
    model_plan: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = _args(tmp_path, model_plan=model_plan)
    full_plan = train_pairwise._preflight_pairwise(args)
    augmented_plan = replace(
        full_plan,
        dataset_names=("augmented",),
        datasets={"augmented": full_plan.datasets["augmented"]},
        arrow_dirs={"augmented": full_plan.arrow_dirs["augmented"]},
    )
    authority = _artifact_authority()
    fake_arrow = object()
    fake_dataset = SimpleNamespace(name_tuples=frozenset({("not", "canonical")}))
    loads: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    @contextmanager
    def open_arrow(dataset: Any) -> Iterator[object]:
        assert dataset is augmented_plan.datasets["augmented"]
        yield fake_arrow

    monkeypatch.setattr(train_pairwise, "_preflight_pairwise", lambda _args: augmented_plan)
    monkeypatch.setattr(train_pairwise, "load_packaged_artifact_authority", lambda **_kwargs: authority)
    monkeypatch.setattr(train_pairwise, "open_plan_arrow", open_arrow)
    monkeypatch.setattr(
        train_pairwise,
        "load_development_dataset",
        lambda *call_args, **kwargs: loads.append((call_args, kwargs)) or fake_dataset,
    )
    monkeypatch.setattr(
        train_pairwise,
        "_featurize_selection",
        lambda *_args, **_kwargs: pytest.fail("featurization ran before dataset contract validation"),
    )

    with pytest.raises(ValueError, match="dataset 'augmented' does not use the canonical name tuples"):
        train_pairwise.train_pairwise_bundle(args)
    # The same open Arrow dataset selects the pairs that it later featurizes.
    [(call_args, kwargs)] = loads
    assert call_args == ("augmented", augmented_plan.datasets["augmented"], fake_arrow)
    assert kwargs["random_seed"] == args.random_seed
    assert kwargs["train_pairs_size"] == args.train_pairs_size
    assert kwargs["val_pairs_size"] == args.validation_pairs_size


@pytest.mark.parametrize(
    ("run_full", "message"),
    [
        (False, "^production training requires --run-full$"),
        (True, "^--output-dir must name a new directory: "),
    ],
    ids=["missing-run-full", "existing-output"],
)
def test_preflight_rejects_unsafe_launch(tmp_path: Path, model_plan: Path, run_full: bool, message: str) -> None:
    args = _args(tmp_path, model_plan=model_plan, run_full=run_full)
    if run_full:
        args.output_dir.mkdir()
    with pytest.raises(SystemExit, match=message):
        train_pairwise._preflight_pairwise(args)


def test_artifact_authority_uses_packaged_runtime_data(monkeypatch: pytest.MonkeyPatch) -> None:
    def open_name_counts(path: Path) -> SimpleNamespace:
        assert path == Path("name-counts")
        return SimpleNamespace(
            manifest_sha256="d" * 64,
        )

    monkeypatch.setattr(
        production_training_contract.NameCountsIndex,
        "open",
        staticmethod(open_name_counts),
    )
    authority = production_training_contract.load_packaged_artifact_authority(
        name_counts_index_root=Path("name-counts"),
    )

    refreshed = Path(_PACKAGE_DATA_DIR) / "orcid_prefix_counts_v1_4" / ORCID_PREFIX_DATA_FILENAME
    assert train_pairwise._canonical_training_artifact_hashes(authority) == {
        "name_counts_manifest_sha256": "d" * 64,
        "name_tuples_data_sha256": authority.name_tuples.data_sha256,
        "orcid_prefix_counts_data_sha256": sha256_file(refreshed),
    }
    with pytest.raises(RuntimeError, match="ORCID prefix counts were generated from a different canonical name-tuple"):
        train_pairwise._canonical_training_artifact_hashes(_artifact_authority(tuple_hash="x" * 64))


def test_staging_keeps_only_train_validation_and_checks_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split = (
        np.asarray([[1.0, 2.0]], dtype=np.float32),
        np.asarray([1], dtype=np.int8),
        np.asarray([[2.0, 3.0]], dtype=np.float32),
    )
    paths = train_pairwise._stage_dataset_features(
        tmp_path,
        "toy",
        train=split,
        val=split,
    )
    union_path = train_pairwise._concatenate_staged_arrays(
        tmp_path / "union.npy",
        [paths["X_train"], paths["X_val"]],
    )
    np.testing.assert_array_equal(
        train_pairwise._load_staged_array(union_path),
        np.vstack([split[0], split[0]]),
    )

    monkeypatch.setattr(train_pairwise.shutil, "disk_usage", lambda _path: SimpleNamespace(free=1))
    with pytest.raises(OSError, match=r"Insufficient disk for matrix write .*too_large\.npy: .* free_bytes=1$"):
        train_pairwise._stage_array(tmp_path / "too_large.npy", np.ones(10))


def test_selected_validation_roc_auc_must_be_finite() -> None:
    with pytest.raises(RuntimeError, match="^selected validation ROC AUC must be finite$"):
        train_pairwise._finite_validation_roc_auc(np.nan)


@pytest.mark.parametrize(
    ("best_mean", "overrides", "selected"),
    [
        ("tie", {}, "incumbent"),
        ("search", {}, "search"),
        ("incumbent", {"monotone_constraints_method": "basic"}, "incumbent"),
    ],
    ids=["tie-keeps-incumbent", "search-better", "incumbent-better"],
)
def test_incumbent_parameters_compete_with_the_search_winner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    best_mean: str,
    overrides: dict[str, str],
    selected: str,
) -> None:
    high_pooled = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.6, 0.4])
    high_mean = np.array([0.1, 0.9, 0.2, 0.8, 0.65, 0.4, 0.05, 0.15])
    groups = np.repeat(["large", "small"], [6, 2])
    labels = np.tile([0, 1], 4)
    features = np.column_stack((labels, np.arange(labels.size)))
    arrays: dict[str, Path] = {}
    for split in ("train", "val"):
        for key, values in ((f"X_{split}", features), (f"y_{split}", labels)):
            arrays[key] = tmp_path / f"{key}.npy"
            np.save(arrays[key], values)
    searched = {"num_leaves": 7, "n_estimators": 5, "monotone_penalty": 1, "min_child_samples": 5}

    def one_trial(**kwargs: Any) -> PairwiseModeler:
        assert kwargs["max_leaves"] == train_pairwise.DEFAULT_SEARCH_MAX_LEAVES
        modeler = PairwiseModeler(**kwargs)
        modeler.search_space = {**searched, "num_leaves": hp.choice("num_leaves", [searched["num_leaves"]])}
        return modeler

    fits: list[tuple[LGBMClassifier, dict[str, Any], dict[str, Any]]] = []
    fit = LGBMClassifier.fit

    def record_fit(estimator: LGBMClassifier, *args: Any, **kwargs: Any) -> LGBMClassifier:
        fits.append((estimator, estimator.get_params(), kwargs))
        return fit(estimator, *args, **kwargs)

    incumbent_file = tmp_path / "incumbent.json"
    incumbent = {**searched, **overrides, "n_jobs": 20, "random_state": 7, "monotone_constraints": "0,0"}
    incumbent_file.write_text(json.dumps({"main": incumbent}), encoding="utf-8", newline="\n")
    search_scores = high_pooled if best_mean == "incumbent" else high_mean
    incumbent_scores = high_pooled if best_mean == "search" else high_mean

    def predict(estimator: LGBMClassifier, *_args: Any) -> np.ndarray:
        scores = incumbent_scores if len(fits) == 3 and estimator is fits[2][0] else search_scores
        return np.column_stack((1 - scores, scores))

    monkeypatch.setattr(train_pairwise, "PairwiseModeler", one_trial)
    monkeypatch.setattr(LGBMClassifier, "predict_proba", predict)
    monkeypatch.setattr(LGBMClassifier, "fit", record_fit)
    args = _args(tmp_path, n_iter=1, n_jobs=1, confirm_seeds=(42,))

    model, auc, selection = train_pairwise._fit_pairwise_model(
        args,
        arrays,
        feature_prefix="",
        monotone_constraints="1,0",
        feature_names=["left", "right"],
        validation_groups=groups,
        incumbent=train_pairwise._load_incumbent_parameters(incumbent_file)["main"],
    )

    (_, trial_params, trial_fit), (refit, refit_params, refit_fit), (candidate, incumbent_params, incumbent_fit) = fits
    assert trial_params == refit_params
    # Only an explicit monotone_constraints_method can differ in this fixture.
    assert incumbent_params == {**trial_params, **overrides}
    assert (incumbent_params["n_jobs"], incumbent_params["random_state"], incumbent_params["monotone_constraints"]) == (
        1,
        42,
        "1,0",
    )
    method = overrides.get("monotone_constraints_method", "advanced")
    assert f"[monotone_constraints_method: {method}]" in candidate.booster_.model_to_string()
    assert trial_fit == {}
    assert refit_fit == incumbent_fit == {"feature_name": ["left", "right"]}
    assert selection["selected_source"] == selected
    scores_by_source = {"search": search_scores, "incumbent": incumbent_scores}
    for source, scores in scores_by_source.items():
        by_dataset = {
            name: roc_auc_score(labels[groups == name], scores[groups == name]) for name in ("large", "small")
        }
        expected_mean = sum(by_dataset.values()) / len(by_dataset)
        assert selection[f"{source}_validation_dataset_mean_roc_auc"] == expected_mean
        if source == selected:
            assert selection["validation_roc_auc_by_dataset"] == by_dataset
            assert selection["validation_dataset_mean_roc_auc"] == expected_mean
            assert auc == roc_auc_score(labels, scores)
    if best_mean != "tie":
        other = "incumbent" if selected == "search" else "search"
        assert auc < roc_auc_score(labels, scores_by_source[other])
    if selected == "incumbent":
        assert model.classifier is candidate
        assert model.best_params == {**searched, **overrides, "random_state": 42}
    else:
        assert model.classifier is refit
        assert model.best_params == {**searched, "random_state": 42}


def test_incumbent_parameters_require_named_heads(tmp_path: Path) -> None:
    path = tmp_path / "incumbent.json"
    _write_json(path, {"other": {"num_leaves": 1}})
    with pytest.raises(
        SystemExit, match="^--incumbent-parameters must map 'main' and/or 'nameless' to LightGBM parameters$"
    ):
        train_pairwise._load_incumbent_parameters(path)


def test_incumbent_parameters_accept_shipped_and_absent_inputs() -> None:
    shipped = Path(train_pairwise.__file__).with_name("pairwise_incumbent_h13.json")
    assert set(train_pairwise._load_incumbent_parameters(shipped)) == {"main", "nameless"}
    assert train_pairwise._load_incumbent_parameters(None) == {}


def test_pairwise_trainer_max_leaves_flag_and_preflight(tmp_path: Path, model_plan: Path) -> None:
    parser = train_pairwise.build_parser()
    base_argv = [
        "--output-dir",
        "output",
        "--name-counts-index-root",
        "name-counts",
        "--matrix-work-dir",
        "matrix-work",
        "--model-plan",
        "model-plan.json",
        "--n-jobs",
        "2",
        "--run-full",
    ]
    default_args = parser.parse_args(base_argv)
    assert default_args.max_leaves == 64
    assert default_args.confirm_top_k == 8
    override_args = parser.parse_args([*base_argv, "--max-leaves", "32"])
    assert override_args.max_leaves == 32

    plan_path = _select_datasets(model_plan, "qian")
    for bad_leaves in (1, 257):
        args = _args(tmp_path, model_plan=plan_path, max_leaves=bad_leaves)
        with pytest.raises(SystemExit, match="--max-leaves"):
            train_pairwise._preflight_pairwise(args)


def test_train_pairwise_bundle_end_to_end_selects_each_head_by_auc(
    tmp_path: Path, model_plan: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path = _select_datasets(model_plan, "qian")
    incumbent_file = tmp_path / "incumbents.json"
    incumbent_recipe = {"num_leaves": 8, "n_estimators": 6, "learning_rate": 0.1, "min_child_samples": 10}
    incumbent_file.write_text(
        json.dumps({"main": incumbent_recipe, "nameless": incumbent_recipe}), encoding="utf-8", newline="\n"
    )
    args = _args(
        tmp_path,
        model_plan=plan_path,
        incumbent_parameters=incumbent_file,
        n_iter=1,
        n_jobs=1,
        max_trees=6,
        confirm_seeds=(101, 202),
        confirm_top_k=1,
    )
    rng = np.random.default_rng(21)
    n_main = len(
        train_pairwise.FeaturizationInfo(
            features_to_use=list(train_pairwise.DEFAULT_FEATURE_GROUPS)
        ).get_feature_names()
    )
    n_nameless = len(
        train_pairwise.FeaturizationInfo(
            features_to_use=list(train_pairwise.DEFAULT_NAMELESS_FEATURE_GROUPS)
        ).get_feature_names()
    )
    X_tr_m = rng.normal(size=(160, n_main)).astype(np.float32)
    X_tr_n = rng.normal(size=(160, n_nameless)).astype(np.float32)
    y_tr = (X_tr_m[:, 0] + 0.2 * rng.normal(size=160) > 0).astype(np.int8)
    X_va_m = rng.normal(size=(60, n_main)).astype(np.float32)
    X_va_n = rng.normal(size=(60, n_nameless)).astype(np.float32)
    y_va = (X_va_m[:, 0] + 0.2 * rng.normal(size=60) > 0).astype(np.int8)

    authority = _artifact_authority()
    fake_dataset = SimpleNamespace(
        name="qian",
        name_tuples=authority.name_tuples.pairs,
        split_cluster_signatures=lambda: ({"b1": ["s1"]}, {"b2": ["s2"]}, ["b3"]),
        get_blocks=lambda: {"b1": ["s1"], "b2": ["s2"], "b3": ["s3"]},
    )

    @contextmanager
    def fake_open_arrow(_dataset: Any) -> Iterator[object]:
        yield object()

    published: dict[str, Any] = {}

    def fake_publish(plan: Any, clusterer: Any, config: Any, summary: Any) -> dict[str, Any]:
        published["clusterer"] = clusterer
        published["config"] = config
        published["summary"] = summary
        return {"bundle_dir": str(plan.output_dir), "training_summary": summary}

    monkeypatch.setattr(train_pairwise, "load_packaged_artifact_authority", lambda **_kw: authority)
    monkeypatch.setattr(train_pairwise, "open_plan_arrow", fake_open_arrow)
    monkeypatch.setattr(train_pairwise, "load_development_dataset", lambda *_a, **_kw: fake_dataset)
    monkeypatch.setattr(
        train_pairwise,
        "_featurize_selection",
        lambda *_a, **_kw: ((X_tr_m, y_tr, X_tr_n), (X_va_m, y_va, X_va_n)),
    )
    monkeypatch.setattr(train_pairwise, "_publish_result", fake_publish)

    result = train_pairwise.train_pairwise_bundle(args)
    summary = result["training_summary"]
    # Each head keeps its own AUC-confirmed winner; no joint blend gate overrides it.
    assert "joint_blend_selection" not in summary
    for head in ("main", "nameless"):
        confirmation = summary[f"{head}_confirmation_summary"]
        assert confirmation["selected_candidate"] in confirmation["candidates"]
        assert "incumbent" in confirmation["candidates"]
    assert published["summary"] is summary
