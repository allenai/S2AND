from __future__ import annotations

import argparse
import json
import pickle
import re
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pandas as pd
import pyarrow as pa
import pytest

import s2and.subblocking as subblocking
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.consts import LARGE_DISTANCE
from s2and.featurizer import FeaturizationInfo
from s2and.model import Clusterer, FastCluster
from s2and.production_model import canonical_artifact_hashes
from scripts.eps import orcid_b3, sweep_curves
from scripts.eps import sweep_eps_on_linking_gold as sweep
from scripts.eps.sweep_curves import write_json
from scripts.intake.assign_block_roles import BlockSpec, assign_block_roles
from tests.helpers import write_arrow_tables_bundle, write_test_arrow_artifact_manifest
from tests.incremental_test_helpers import _dataset, prepare_seed_arrow_bundle
from tests.model_helpers import constant_distance_classifier
from tests.promoted_linking_helpers import write_synthetic_pairwise_bundle
from tests.raw_arrow_helpers import base_arrow_paths

pytestmark = pytest.mark.tooling


def _cli(*extra: str, include_batching_threshold: bool = True) -> list[str]:
    threshold = ["--batching-threshold=15000"] if include_batching_threshold else []
    return ["--dataset=dummy", "--arrow-root=arrow", "--model-path=model", *threshold, *extra]


def _validate_cli(*extra: str) -> argparse.Namespace:
    args = sweep.parse_args(_cli(*extra))
    sweep._validate_args(args)
    return args


@pytest.mark.parametrize(
    ("options", "include_threshold", "error"),
    [
        ((), False, "the following arguments are required: --batching-threshold"),
        (("--score-mode", "safe-action-proxy"), True, "argument --score-mode: invalid choice: 'safe-action-proxy'"),
    ],
    ids=["missing-threshold", "unsupported-proxy"],
)
def test_cli_rejects_missing_or_unsupported_arguments(
    capsys: pytest.CaptureFixture[str], options: tuple[str, ...], include_threshold: bool, error: str
) -> None:
    with pytest.raises(SystemExit) as exc:
        sweep.parse_args(_cli(*options, include_batching_threshold=include_threshold))
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_eps_sweep_records_the_subblock_limit() -> None:
    args = sweep.parse_args(_cli())
    gold = pd.DataFrame({"query_signature_id": ["q"], "member_signature_id": ["m"], "label": [1]})
    _, plan, _ = sweep._plan_subblocks(args, object(), {"block": ["q", "m"]}, gold, cast(ArrowDataset, None))
    assert plan["batching_threshold"] == 15000


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (("--compute-missing-dists",), "--compute-missing-dists requires --max-subblocks or explicit --allow-full-run"),
        (("--max-subblocks", "1"), "--route production clusters whole blocks; use --route bulk with --max-subblocks"),
    ],
    ids=["unbounded-compute", "limited-production-route"],
)
def test_cli_rejects_incompatible_route_and_compute_options(options: tuple[str, ...], error: str) -> None:
    with pytest.raises(ValueError, match=f"^{error}$"):
        _validate_cli(*options)


def test_cli_enforces_production_route_and_compute_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    _validate_cli("--compute-missing-dists", "--max-subblocks", "1", "--route", "bulk")
    assert _validate_cli("--compute-missing-dists", "--allow-full-run").suppress_orcid_constraints is True
    args = _validate_cli("--n-jobs", "2")
    assert args.score_mode == "orcid-b3"
    assert not args.use_orcid_subblocking
    for name in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    sweep._configure_runtime_environment(args)
    assert sweep.os.environ["OMP_NUM_THREADS"] == sweep.os.environ["RAYON_NUM_THREADS"] == "2"


def _cache_args(tmp_path: Path, model_path: Path, *, hide_orcid: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        arrow_root=tmp_path / "arrow",
        batching_threshold=10,
        dataset="dummy",
        model_path=model_path,
        pair_chunk_size=3,
        suppress_orcid_constraints=hide_orcid,
        use_orcid_subblocking=False,
        compute_missing_dists=False,
        overwrite_dists=False,
    )


def _write_cache(path: Path, metadata: dict[str, Any], distance: float = 0.25) -> None:
    path.write_bytes(pickle.dumps({"metadata": metadata, "dist": [distance]}))


def test_ensure_distance_caches_skips_singleton_without_compute_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_featurizer(*args: object, **kwargs: object) -> None:
        pytest.fail("Singleton block should not build a featurizer")

    monkeypatch.setattr(sweep, "_build_arrow_featurizer", unexpected_featurizer)
    args = _cache_args(tmp_path, tmp_path / "model.pkl")
    clusterer = SimpleNamespace(batch_size=99)
    (row,) = sweep._ensure_distance_caches(
        args,
        clusterer,
        {"singleton": ["s1"]},
        tmp_path / "cache",
        cast(ArrowDataset, SimpleNamespace(generation_id="test-generation")),
    )
    assert row["block_key"] == "singleton"
    assert row["pair_count"] == 0
    assert row["computed"] is False
    assert clusterer.batch_size == 99


@pytest.mark.parametrize("key", ["arrow_generation_id", "s2and_version", "orcid_name_waiver", "pairwise_model_sha256"])
def test_distance_cache_metadata_rejects_changed_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    model = tmp_path / "model.pkl"
    model.write_bytes(b"model")
    args = _cache_args(tmp_path, model)
    generation = "first-generation"
    metadata = sweep._cache_metadata(args, "block", ["s1", "s2"], generation)
    if key == "arrow_generation_id":
        generation = "second-generation"
    elif key == "s2and_version":
        del metadata[key]
    elif key == "orcid_name_waiver":
        monkeypatch.setattr(Clusterer, key, None)
    else:
        model.write_bytes(b"second model with different contents")
    cache = tmp_path / "cache.pkl"
    _write_cache(cache, metadata)

    expected = sweep._cache_metadata(args, "block", ["s1", "s2"], generation)
    with pytest.raises(ValueError, match=f"^Distance cache metadata mismatch .*: key={key}$"):
        sweep._load_cached_distance(cache, expected)


@pytest.fixture(scope="module")
def name_policy_arrow(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("eps-name-policy") / "arrow"
    dataset = _dataset([("孝", "", "鈴木"), ("孝徳", "", "鈴木")], {})
    prepare_seed_arrow_bundle(dataset, root)
    return root


@pytest.mark.parametrize("missing_policy", [True, False], ids=["missing-policy", "old-policy"])
def test_distance_cache_recomputes_for_the_new_name_policy(
    tmp_path: Path, name_policy_arrow: Path, missing_policy: bool
) -> None:
    model = tmp_path / "model"
    model.write_bytes(b"constant pairwise distance")
    args = sweep.parse_args(
        _cli(f"--arrow-root={name_policy_arrow}", f"--model-path={model}", "--compute-missing-dists", "--n-jobs=1")
    )
    scorer = Clusterer(
        FeaturizationInfo(["year_diff"]),
        constant_distance_classifier(0.1, features=1),
        cluster_model=FastCluster(eps=0.5),
        n_jobs=1,
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    block = {"block": ["0", "1"]}
    cache = sweep._distance_cache_path(cache_dir, args.dataset, 0, "block")
    with ArrowDataset.open(name_policy_arrow) as arrow:
        metadata = sweep._cache_metadata(args, "block", block["block"], arrow.generation_id)
        stale = metadata.copy()
        if missing_policy:
            del stale["distance_policy_version"]
        else:
            stale["distance_policy_version"] -= 1
        _write_cache(cache, stale, 0.1)
        with pytest.raises(ValueError, match="^Distance cache metadata mismatch .*: key=distance_policy_version$"):
            sweep._ensure_distance_caches(args, scorer, block, cache_dir, arrow)

        args.overwrite_dists = True
        (row,) = sweep._ensure_distance_caches(args, scorer, block, cache_dir, arrow)
        assert row["computed"]
        assert list(sweep._load_cached_distance(cache, metadata)) == [LARGE_DISTANCE]

        args.overwrite_dists = False
        (reused,) = sweep._ensure_distance_caches(args, scorer, block, cache_dir, arrow)
        assert not reused["computed"]


def test_eps_sweep_resolves_bound_model_and_arrow_inputs(tmp_path: Path) -> None:
    model = tmp_path / "production_model_v9.9"
    (model / "pairwise").mkdir(parents=True)
    (model / "manifest.json").write_bytes(b"{}")
    (model / "pairwise" / "main.lgb").write_bytes(b"model")
    fingerprint = sweep._model_fingerprint(argparse.Namespace(model_path=model))
    assert fingerprint["model_path"] == str(model.resolve())
    assert fingerprint["model_size"] == 7
    assert isinstance(fingerprint["model_sha256"], str)
    assert len(fingerprint["model_sha256"]) == 64

    arrow = tmp_path / "arrow"
    manifest = arrow / "dummy" / "manifest.json"
    write_json(manifest, {})
    write_json(
        arrow / "manifest.json",
        {
            "kind": "s2and_arrow_collection",
            "format_version": 1,
            "dataset_manifests": {"dummy": {"path": "dummy/manifest.json", "sha256": sha256_file(manifest)}},
        },
    )
    assert sweep_curves.arrow_dataset_dir(arrow, "dummy") == manifest.parent.resolve()
    with pytest.raises(ValueError, match="^Arrow root does not declare one unambiguous dataset='other'$"):
        sweep_curves.arrow_dataset_dir(arrow, "other")

    undeclared = tmp_path / "undeclared"
    write_json(undeclared / "dummy" / "manifest.json", {})
    with pytest.raises(FileNotFoundError) as exc:
        sweep_curves.arrow_dataset_dir(undeclared, "dummy")
    assert Path(exc.value.filename or "") == undeclared / "manifest.json"


@pytest.mark.parametrize(
    ("raw_config", "neighbors", "orcid"),
    [(None, 16, False), ({"neighbors": 7}, 7, True), (subblocking.GraphSubblockingConfig(neighbors=5), 5, False)],
    ids=["default", "mapping", "typed-config"],
)
def test_eps_sweep_uses_production_native_planner(
    monkeypatch: pytest.MonkeyPatch, raw_config: Any, neighbors: int, orcid: bool
) -> None:
    calls = []
    dataset = cast(ArrowDataset, object())
    counts = {"ch": {"cy": 16}}

    def native(arrow_dataset, signature_ids, **kwargs):
        assert arrow_dataset is dataset
        calls.append((signature_ids, kwargs))
        return {"a": ["1", "2"], "b": ["3"]}, {"graph_fallback_native": True}, {}

    monkeypatch.setattr(subblocking, "_make_subblocks_with_telemetry_arrow_rust", native)
    blocks, telemetry = sweep._build_arrow_subblocked_block_dict(
        args=argparse.Namespace(batching_threshold=2, use_orcid_subblocking=orcid),
        clusterer=SimpleNamespace(
            subblocking_graph_config=raw_config, random_state=7, _subblocking_prefix_counts=lambda: counts
        ),
        block_dict={"large": ["1", "2", "3"], "small": ["4"], "irrelevant": ["5", "6", "7"]},
        target_signature_ids={"1", "4"},
        arrow_dataset=dataset,
    )
    assert blocks == {"large|subblock=a": ["1", "2"], "large|subblock=b": ["3"], "small": ["4"]}
    assert len(calls) == 1
    assert calls[0][0] == ["1", "2", "3"]
    assert calls[0][1]["graph_subblocking_config"].neighbors == neighbors
    assert calls[0][1]["graph_subblocking_random_seed"] == 7
    assert calls[0][1]["first_k_letter_counts_sorted"] is counts
    assert calls[0][1]["use_orcid_subblocking"] is orcid
    assert telemetry[0]["subblocking_telemetry"]["graph_fallback_native"] is True


def test_eps_sweep_keeps_real_block_named_like_a_generated_subblock(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real block named like a generated subblock keeps every member, as in production."""
    monkeypatch.setattr(
        subblocking, "_make_subblocks_with_telemetry_arrow_rust", lambda *a, **k: ({"x": ["s1"], "y": ["s2"]}, {}, {})
    )
    blocks, _ = sweep._build_arrow_subblocked_block_dict(
        args=argparse.Namespace(batching_threshold=1, use_orcid_subblocking=False),
        clusterer=SimpleNamespace(_subblocking_prefix_counts=dict),
        block_dict={"a": ["s1", "s2"], "a|subblock=x": ["other"]},
        target_signature_ids={"s1", "other"},
        arrow_dataset=cast(ArrowDataset, object()),
    )
    assert blocks == {
        "a|subblock=x|collision=0001": ["s1"],
        "a|subblock=y": ["s2"],
        "a|subblock=x": ["other"],
    }


@pytest.mark.parametrize(
    ("result", "config", "error"),
    [
        (
            {"a": ["1", "2"], "b": ["2", "3"]},
            None,
            "Native subblocking must return every input signature exactly once: block",
        ),
        ({"a": ["1", "2", "3"]}, None, "Arrow subblocking produced oversized subblock block|subblock=a: 3 > 2"),
        ({}, "invalid", "subblocking_graph_config must be a GraphSubblockingConfig, mapping, or None; got str"),
    ],
    ids=["duplicate-member", "oversized-subblock", "invalid-graph-config"],
)
def test_eps_sweep_rejects_invalid_native_plans(
    monkeypatch: pytest.MonkeyPatch, result: dict[str, list[str]], config: str | None, error: str
) -> None:
    monkeypatch.setattr(subblocking, "_make_subblocks_with_telemetry_arrow_rust", lambda *a, **k: (result, {}, {}))
    with pytest.raises(ValueError, match=f"^{re.escape(error)}$"):
        sweep._build_arrow_subblocked_block_dict(
            args=argparse.Namespace(batching_threshold=2, use_orcid_subblocking=False),
            clusterer=SimpleNamespace(subblocking_graph_config=config, _subblocking_prefix_counts=dict),
            block_dict={"block": ["1", "2", "3"]},
            target_signature_ids={"1"},
            arrow_dataset=cast(ArrowDataset, object()),
        )


def test_cache_order_appends_non_target_subblocks_after_target_subblocks() -> None:
    selected = {"b|subblock=z": ["3"], "b|subblock=a": ["1"]}
    every = {**selected, "b|subblock=m": ["2"], "b|subblock=0": ["4"]}

    # Bulk runs and production runs give target subblocks the same cache indexes.
    assert list(sweep._cache_order(selected, None)) == ["b|subblock=a", "b|subblock=z"]  # noqa: SLF001
    assert list(sweep._cache_order(selected, every)) == [  # noqa: SLF001
        "b|subblock=a",
        "b|subblock=z",
        "b|subblock=0",
        "b|subblock=m",
    ]


@pytest.mark.parametrize(
    ("members", "threshold", "cached", "expected"),
    [
        (
            ["1", "2", "3", "4", "5"],
            3,
            True,
            {
                "1": "b|subblock=full_1",
                "2": "b|subblock=full_1",
                "3": "b|subblock=full_2",
                "4": "b|subblock=solo_0",
                "5": "b|subblock=full_1",
            },
        ),
        (["1", "2", "3"], 2, True, None),
        (["1", "2", "3"], 3, False, {"1": "b_4", "2": "b_4", "3": "b_7"}),
    ],
    ids=["production-attachment", "reordered-cache-members", "unsubblocked"],
)
def test_production_assignments_use_cached_clusters(
    members: list[str], threshold: int, cached: bool, expected: dict[str, str] | None
) -> None:
    full, solo = "b|subblock=full", "b|subblock=solo"
    cache = sweep.CachedBlockClusters
    cluster_blocks = (
        {
            full: cache(full, ["1", "2", "3"], {0.5: [1, 1, 2], 0.95: [1, 1, 1]}),
            solo: cache(solo, ["4"], {0.5: [0], 0.95: [0]}),
        }
        if cached
        else {"b": cache("b", ["1", "2", "3"], {0.5: [4, 4, 7], 0.95: [4, 4, 4]})}
    )
    calls: list[dict[str, Any]] = []

    class Model:
        cluster_model = SimpleNamespace(set_params=lambda **params: calls.append(params))

        def _predict_from_arrow_request(self, block_dict, arrow_dataset, **options):
            assert cached, "A block at or below the threshold must skip production subblocking"
            calls.append({"blocks": block_dict, "threshold": options["batching_threshold"]})
            if expected is None:
                return options["bulk_clusters"]({full: ["2", "1", "3"]}), None
            bulk = options["bulk_clusters"]({full: ["1", "2", "3"], solo: ["4"]})
            # Simulate a later production step attaching "5" to the cluster that holds "1".
            return {**bulk, f"{full}_1": [*bulk[f"{full}_1"], "5"]}, None

    def assignments() -> dict[str, str]:
        return sweep._production_assignments_for_eps(
            eps=0.5,
            clusterer=Model(),
            block_dict={"b": members},
            cluster_blocks=cluster_blocks,
            arrow_dataset=cast(ArrowDataset, None),
            args=argparse.Namespace(batching_threshold=threshold, total_ram_bytes=1),
        )

    if expected is None:
        with pytest.raises(ValueError, match=r"^No cached clusters match production subblock 'b\|subblock=full'$"):
            assignments()
    else:
        assert assignments() == expected
        if cached:
            assert calls[0] == {"eps": 0.5}
            assert calls[1]["threshold"] == threshold


def _write_bundle(root: Path, *, pairwise: bytes, linker: bytes, eps: float) -> Path:
    for name, payload in (("pairwise/main.lgb", pairwise), ("incremental_linker/linker.lgb", linker)):
        path = root / name
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)
    linker_details = {"linker_len": len(linker)}
    write_json(root / "reproducibility" / "incremental_linker_training_target.json", linker_details)
    write_json(
        root / "clusterer.json",
        {
            "feature_contract": {"version": 1},
            "best_params": {"eps": eps},
            "cluster_model": {"params": {"eps": eps}},
            "incremental_linker": {"gate_version": len(linker)},
            "production_model_release_version": f"1.5-eps-{eps}",
        },
    )
    write_json(root / "manifest.json", linker_details)
    return root


def test_distance_cache_key_reuses_pairwise_across_linker_and_eps_variants(tmp_path: Path) -> None:
    a = _write_bundle(tmp_path / "model_a", pairwise=b"pw-v1", linker=b"lnk-v1", eps=0.38)
    b = _write_bundle(tmp_path / "model_b", pairwise=b"pw-v1", linker=b"lnk-v2-different", eps=0.46)
    c = _write_bundle(tmp_path / "model_c", pairwise=b"pw-v2", linker=b"lnk-v1", eps=0.38)

    def metadata(model: Path) -> dict[str, Any]:
        return sweep._cache_metadata(_cache_args(tmp_path, model, hide_orcid=True), "block", ["s1", "s2"], "gen1")

    meta_a, meta_b, meta_c = metadata(a), metadata(b), metadata(c)
    assert meta_a["pairwise_model_sha256"] == meta_b["pairwise_model_sha256"]
    assert meta_a["model_sha256"] != meta_b["model_sha256"]
    assert meta_a["pairwise_model_sha256"] != meta_c["pairwise_model_sha256"]

    cache = tmp_path / "cache.pkl"
    _write_cache(cache, meta_a)
    assert sweep._load_cached_distance(cache, meta_b) == [0.25]
    with pytest.raises(ValueError, match="^Distance cache metadata mismatch .*: key=pairwise_model_sha256$"):
        sweep._load_cached_distance(cache, meta_c)


@pytest.fixture(scope="module")
def external_orcid_reference(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str], str]:
    root = tmp_path_factory.mktemp("eps-external-orcids")
    paths = base_arrow_paths(root / "raw")
    with pa.OSFile(paths["signatures"], "rb") as source:
        table = pa.ipc.open_file(source).read_all()
    valid = "0000-0002-1694-233X"
    table = table.set_column(table.schema.get_field_index("author_orcid"), "author_orcid", pa.array([valid] * 3))
    changed = write_arrow_tables_bundle(root / "raw", {"signatures": table})
    write_test_arrow_artifact_manifest(root / "raw", paths | changed)
    gold = root / "gold_orcid.parquet"
    pd.DataFrame(
        {"signature_id": ["q1", "s1"], "orcid": [f"https://orcid.org/{valid}", valid], "dataset": "unit"}
    ).to_parquet(gold, index=False)
    return root, orcid_b3.load_external_reference_labels(gold, dataset="unit"), valid


@pytest.mark.parametrize(
    ("final_test", "allow_all", "error"),
    [
        # A final-test record omitted from external labels still excludes its ORCID group.
        (["s2"], False, "No repeated ORCID references for dataset=unit"),
        ([], True, None),
        (["q1"], True, "allow_all_identities cannot be set when test_identities is non-empty"),
    ],
    ids=["excluded-unlabeled-final-test-orcid", "all-identities", "all-identities-with-final-test"],
)
def test_orcid_b3_external_labels_and_allow_all_identities(
    external_orcid_reference: tuple[Path, dict[str, str], str],
    final_test: list[str],
    allow_all: bool,
    error: str | None,
) -> None:
    root, labels, orcid = external_orcid_reference
    with ArrowDataset.open(root / "raw") as dataset:

        def reference():
            return orcid_b3.read_reference(
                dataset,
                root,
                "unit",
                test_identities=frozenset(final_test),
                error_records=frozenset(),
                external_labels=labels.copy(),
                allow_all_identities=allow_all,
            )

        if error is not None:
            with pytest.raises(ValueError, match=f"^{error}$"):
                reference()
        else:
            result = reference()
            assert result.repeated == {"q1": orcid, "s1": orcid}
            assert result.stats["reference_policy"] == orcid_b3.REFERENCE_POLICY_ALL_IDENTITIES
            assert result.stats["reference_source"] == "external_labels"
            assert result.stats["external_labels_matched"] == 2


def test_distance_cache_rejects_a_different_pairwise_contract(tmp_path: Path) -> None:
    bundle = tmp_path / "model"
    write_synthetic_pairwise_bundle(bundle, artifact_hashes=canonical_artifact_hashes(), release_version="1.4")
    args = _cache_args(tmp_path, bundle, hide_orcid=True)
    cache = tmp_path / "cache.pkl"
    _write_cache(cache, sweep._cache_metadata(args, "block", ["1", "2"], "generation"))

    path = bundle / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["feature_contract_version"] += 1
    write_json(path, manifest)
    current = sweep._cache_metadata(args, "block", ["1", "2"], "generation")
    with pytest.raises(ValueError, match="^Distance cache metadata mismatch .*: key=pairwise_model_sha256$"):
        sweep._load_cached_distance(cache, current)


def test_eps_sweep_rejects_sealed_dataset_before_reference_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = tmp_path / "roles.json"
    write_json(roles, assign_block_roles([BlockSpec("dummy", 2)], {"final_test": 1}))
    args = sweep.parse_args(
        _cli(
            "--allow-all-reference-identities",
            f"--block-role-assignments={roles}",
            f"--output-dir={tmp_path / 'out'}",
            f"--arrow-root={tmp_path}",
            "--n-jobs=1",
        )
    )
    sources = SimpleNamespace(validate_arrow_dataset=lambda *_: None)
    monkeypatch.setattr(sweep, "load_initial_query_sources", lambda *a, **kw: sources)
    monkeypatch.setattr(sweep, "arrow_dataset_dir", lambda *_: tmp_path)
    monkeypatch.setattr(ArrowDataset, "open", lambda *a, **kw: nullcontext(object()))
    monkeypatch.setattr("s2and.production_model.load_production_model", lambda _: SimpleNamespace())

    def reject_read(*args, **kwargs):
        pytest.fail("sealed identities reached reference collection")

    monkeypatch.setattr(orcid_b3, "read_reference", reject_read)
    with pytest.raises(ValueError, match="^Dataset 'dummy' is not in the frozen eps_cal pool$"):
        sweep.run(args)
