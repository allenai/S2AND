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

from s2and import production_training_contract
from s2and._sha256 import sha256_file
from s2and.consts import _PACKAGE_DATA_DIR
from s2and.model_pairwise import lightgbm_booster
from s2and.name_counts_index import NameCountsIndex
from s2and.name_tuple_artifact import NameTupleArtifact
from s2and.orcid_prefix_counts import ORCID_PREFIX_DATA_FILENAME, LoadedOrcidPrefixCounts
from scripts.pairwise import production_supervision, release_pairwise, train_pairwise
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
    supervision = []
    variables = {
        "$N": "1",
        "$MODEL_SEED": "101",
        "$FIT_POOL_EPS": "0.44",
        "$MODEL_EPS": "0.51",
        "$EXTRA_REPEAT": "6",
        "$SUPERVISION_SEED": "20261214",
    }
    for command in commands:
        flags = [variables.get(part, part) for part in shlex.split(command)]
        args = train_pairwise.build_parser().parse_args(flags)
        assert (args.random_seed, args.train_pairs_size, args.validation_pairs_size) == (1111, 100000, 10000)
        assert args.model_seed == (101 if document == "docs/release.md" else None)
        supervision.append((args.extra_main_train is not None, args.extra_main_train_repeat))
    # The 1.5 baseline adds B + L to the main head at repeat 6, and the public refit replays it.
    assert (True, 6) in supervision
    if document == "docs/reproduce.md":
        assert set(supervision) == {(True, 6)}
    if document == "docs/release.md":
        sup_commands = re.findall(r"python -m scripts\.pairwise\.production_supervision (.+)", text)
        assert sup_commands
        for command in sup_commands:
            flags = [variables.get(part, part) for part in shlex.split(command)]
            sup_args = production_supervision.build_parser().parse_args(flags)
            assert sup_args.cases_parquet and sup_args.case_links_parquet
            assert sup_args.block_roles_json and sup_args.identity_evidence
            assert sup_args.allowed_sources
    calibrations = re.findall(r"python -m scripts\.pairwise\.release_pairwise (calibrate-eps .+)", text)
    assert calibrations
    for command in calibrations:
        flags = [variables.get(part, part) for part in shlex.split(command)]
        args = release_pairwise.build_parser().parse_args(flags)
        assert args.pin_eps == (0.44 if document == "docs/release.md" else 0.51)
        assert args.pin_close_pair == [8.0, 0.05]
        assert args.pin_large_merge == ["0.32", "20"]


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
    names = (
        "aminer",
        "arnetminer",
        "inspire",
        "kisti",
        "pubmed",
        "qian",
        "zbmath",
        "inventors_s2and",
        "patents",
        "augmented",
    )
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
    fixed = train_pairwise._load_fixed_parameters(args.fixed_parameters)
    config = train_pairwise._training_config(args, plan, artifact_hashes={}, fixed_parameters=fixed)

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


@pytest.fixture
def synthetic_fit(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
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
    return published


def test_fresh_search_replays_the_same_validation_scores(
    tmp_path: Path, model_plan: Path, synthetic_fit: dict[str, Any]
) -> None:
    plan_path = _select_datasets(model_plan, "qian")
    matrix = tmp_path / "matrix"
    matrix.mkdir()
    out = tmp_path / "search"
    options = [
        "--model-plan",
        str(plan_path),
        "--matrix-work-dir",
        str(matrix),
        "--name-counts-index-root",
        str(tmp_path / "counts"),
        "--n-jobs=1",
        "--run-full",
        "--output-dir",
        str(tmp_path / "pending"),
        "--search-dir",
        str(out),
        "--trials-per-head=5",
        "--trees=8",
        "--model-seed=42",
        "--top-k-candidates=2",
    ]
    with pytest.raises(SystemExit):
        train_pairwise.main([*options, "--max-leaves=7"])
    train_pairwise.main([*options, "--max-leaves=8"])
    base = train_pairwise._load_fixed_parameters(out / "base.json")
    assert train_pairwise._load_fixed_parameters(out / "cand_0.json") == base
    assert train_pairwise._load_fixed_parameters(out / "cand_1.json") != base
    assert synthetic_fit["config"]["fixed_parameters"] == base
    winners = synthetic_fit["clusterer"]
    args = _args(tmp_path, model_plan=plan_path, fixed_parameters=out / "base.json")
    summary = train_pairwise.train_pairwise_bundle(args)["training_summary"]
    for head, attr in (("main", "classifier"), ("nameless", "nameless_classifier")):
        assert (
            lightgbm_booster(getattr(winners, attr)).model_to_string()
            == lightgbm_booster(getattr(synthetic_fit["clusterer"], attr)).model_to_string()
        )
        trials = json.loads((out / f"{head}_trials.json").read_bytes())
        best = max(trial["macro_auc"] for trial in trials)
        assert summary[f"{head}_validation_dataset_mean_roc_auc"] == pytest.approx(best)
        assert synthetic_fit["config"]["model_random_seeds_by_head"][head] == 42


def test_train_pairwise_bundle_replays_its_recorded_parameters(
    tmp_path: Path, model_plan: Path, synthetic_fit: dict[str, Any]
) -> None:
    plan_path = _select_datasets(model_plan, "qian")
    # Bagging makes the fit depend on the seed.
    recipe = {"num_leaves": 8, "n_estimators": 6, "min_child_samples": 10, "subsample": 0.5, "subsample_freq": 1}
    recipe_file = tmp_path / "recipe.json"
    recipe_file.write_text(json.dumps({"main": recipe, "nameless": recipe}), encoding="utf-8")
    args = _args(tmp_path, model_plan=plan_path, fixed_parameters=recipe_file, model_seed=101, n_jobs=1)
    published = synthetic_fit

    def boosters() -> list[str]:
        clusterer = published["clusterer"]
        return [
            lightgbm_booster(model).model_to_string() for model in (clusterer.classifier, clusterer.nameless_classifier)
        ]

    summary = train_pairwise.train_pairwise_bundle(args)["training_summary"]
    assert published["config"]["model_random_seeds_by_head"] == {"main": 101, "nameless": 101}
    first = boosters()
    # Replaying the recorded parameters verbatim, seeds included, repeats both fits.
    replay_file = tmp_path / "replay.json"
    replay_file.write_text(
        json.dumps({head: summary[f"{head}_pairwise_best_params"] for head in ("main", "nameless")}), encoding="utf-8"
    )
    args.fixed_parameters, args.model_seed, args.output_dir = replay_file, None, tmp_path / "replay"
    replayed = train_pairwise.train_pairwise_bundle(args)["training_summary"]
    assert boosters() == first
    for head in ("main", "nameless"):
        assert replayed[f"{head}_selected_source"] == "fixed"
        assert replayed[f"{head}_pairwise_best_params"] == summary[f"{head}_pairwise_best_params"]


def test_extra_main_train_appends_only_to_main_leaving_nameless_untouched(
    tmp_path: Path, model_plan: Path, synthetic_fit: dict[str, Any]
) -> None:
    from scripts.pairwise.production_supervision import write_extra_main_train_bundle

    plan_path = _select_datasets(model_plan, "qian")
    recipe = {"num_leaves": 8, "n_estimators": 6, "min_child_samples": 10}
    recipe_file = tmp_path / "recipe.json"
    recipe_file.write_text(json.dumps({"main": recipe, "nameless": recipe}), encoding="utf-8")

    base_args = _args(
        tmp_path,
        output_dir=tmp_path / "base_out",
        model_plan=plan_path,
        fixed_parameters=recipe_file,
        model_seed=42,
        n_jobs=1,
    )
    base_summary = train_pairwise.train_pairwise_bundle(base_args)["training_summary"]
    base_nameless_model = lightgbm_booster(synthetic_fit["clusterer"].nameless_classifier).model_to_string()
    base_main_model = lightgbm_booster(synthetic_fit["clusterer"].classifier).model_to_string()

    n_main = len(
        train_pairwise.FeaturizationInfo(
            features_to_use=list(train_pairwise.DEFAULT_FEATURE_GROUPS)
        ).get_feature_names()
    )
    rng = np.random.default_rng(7)
    extra_x = rng.normal(size=(24, n_main)).astype(np.float32)
    extra_y = np.asarray([1, 0] * 12, dtype=np.int8)
    extra_manifest = write_extra_main_train_bundle(
        tmp_path / "extra_main",
        extra_x,
        extra_y,
        name_counts_manifest_sha256="d" * 64,
        sources={"B_sparse_gold": {"rows": 24}},
    )

    extra_args = _args(
        tmp_path,
        output_dir=tmp_path / "extra_out",
        model_plan=plan_path,
        fixed_parameters=recipe_file,
        model_seed=42,
        n_jobs=1,
        extra_main_train=extra_manifest,
    )
    extra_summary = train_pairwise.train_pairwise_bundle(extra_args)["training_summary"]
    assert extra_summary["main_train_rows"] == base_summary["main_train_rows"] + 24
    assert extra_summary["nameless_train_rows"] == base_summary["nameless_train_rows"]
    assert extra_summary["validation_group_counts"] == base_summary["validation_group_counts"]
    assert synthetic_fit["config"]["extra_main_train"]["rows"] == 24
    assert synthetic_fit["config"]["extra_main_train"]["nameless_untouched"] is True
    assert lightgbm_booster(synthetic_fit["clusterer"].nameless_classifier).model_to_string() == base_nameless_model
    assert lightgbm_booster(synthetic_fit["clusterer"].classifier).model_to_string() != base_main_model

    # Row replication matches a manually tiled extra_main_train bundle byte-for-byte.
    tiled_manifest = write_extra_main_train_bundle(
        tmp_path / "extra_tiled",
        np.tile(extra_x, (3, 1)),
        np.tile(extra_y, 3),
        name_counts_manifest_sha256="d" * 64,
        sources={"B_sparse_gold": {"rows": 72}},
    )
    tiled_args = _args(
        tmp_path,
        output_dir=tmp_path / "tiled_out",
        model_plan=plan_path,
        fixed_parameters=recipe_file,
        model_seed=42,
        n_jobs=1,
        extra_main_train=tiled_manifest,
    )
    train_pairwise.train_pairwise_bundle(tiled_args)
    tiled_main_model = lightgbm_booster(synthetic_fit["clusterer"].classifier).model_to_string()

    repeat_args = _args(
        tmp_path,
        output_dir=tmp_path / "repeat_out",
        model_plan=plan_path,
        fixed_parameters=recipe_file,
        model_seed=42,
        n_jobs=1,
        extra_main_train=extra_manifest,
        extra_main_train_repeat=3,
    )
    repeat_summary = train_pairwise.train_pairwise_bundle(repeat_args)["training_summary"]
    assert repeat_summary["main_train_rows"] == base_summary["main_train_rows"] + 72
    assert repeat_summary["nameless_train_rows"] == base_summary["nameless_train_rows"]
    assert lightgbm_booster(synthetic_fit["clusterer"].nameless_classifier).model_to_string() == base_nameless_model
    assert lightgbm_booster(synthetic_fit["clusterer"].classifier).model_to_string() == tiled_main_model

    with pytest.raises(SystemExit):
        train_pairwise._preflight_pairwise(
            _args(tmp_path, output_dir=tmp_path / "bad_rep0", model_plan=plan_path, extra_main_train_repeat=0)
        )
    with pytest.raises(SystemExit):
        train_pairwise._preflight_pairwise(
            _args(tmp_path, output_dir=tmp_path / "bad_rep3", model_plan=plan_path, extra_main_train_repeat=3)
        )

    # Mismatched name_counts_manifest_sha256 must be rejected before featurization.
    bad_manifest = write_extra_main_train_bundle(
        tmp_path / "extra_wrong_index",
        extra_x,
        extra_y,
        name_counts_manifest_sha256="f" * 64,
        sources={},
    )
    bad_args = _args(
        tmp_path,
        output_dir=tmp_path / "bad_out",
        model_plan=plan_path,
        fixed_parameters=recipe_file,
        model_seed=42,
        n_jobs=1,
        extra_main_train=bad_manifest,
    )
    with pytest.raises(ValueError, match="different name_counts_index"):
        train_pairwise.train_pairwise_bundle(bad_args)
