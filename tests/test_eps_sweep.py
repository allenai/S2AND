from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any, cast

import pytest

from s2and._atomic_io import replace_json
from s2and.arrow_inputs import ArrowDataset
from s2and.consts import LARGE_DISTANCE
from s2and.featurizer import FeaturizationInfo
from s2and.model import Clusterer, FastCluster
from s2and.production_bundle import write_pairwise_production_bundle
from s2and.production_bundle_contract import CALIBRATED_EPS_CALIBRATION
from s2and.production_model import canonical_artifact_hashes
from scripts.eps import sweep_eps_on_linking_gold as sweep
from scripts.intake.assign_block_roles import BlockSpec, assign_block_roles
from tests.incremental_test_helpers import _dataset, prepare_seed_arrow_bundle
from tests.model_helpers import constant_distance_classifier
from tests.promoted_linking_helpers import tiny_binary_booster, write_synthetic_pairwise_bundle

pytestmark = pytest.mark.tooling


def _cli(*extra: str) -> list[str]:
    return [
        "--dataset=dummy",
        "--output-dir=out",
        "--identity-evidence=evidence.json",
        "--eps-values=0.38",
        "--arrow-root=arrow",
        "--block-role-assignments=roles.json",
        "--model-path=model",
        "--batching-threshold=15000",
        *extra,
    ]


def test_cli_rejects_unbounded_distance_computation() -> None:
    args = sweep.parse_args(_cli("--compute-missing-dists"))
    with pytest.raises(ValueError):
        sweep._validate_args(args)


def test_dry_run_cannot_overwrite_a_completed_sweep(tmp_path: Path) -> None:
    replace_json(tmp_path / "summary.json", {})
    with pytest.raises(FileExistsError):
        sweep.main(_cli("--dry-run", f"--output-dir={tmp_path}", "--n-jobs=1"))


def _cache_args(tmp_path: Path, *extra: str) -> argparse.Namespace:
    args = sweep.parse_args(_cli(f"--arrow-root={tmp_path}", "--n-jobs=1", *extra))
    args.pairwise_model_sha256 = "1" * 64
    return args


def _write_cache(path: Path, metadata: dict[str, Any], distance: float = 0.25) -> None:
    path.write_bytes(pickle.dumps({"metadata": metadata, "dist": [distance]}))


def test_singleton_sweep_needs_no_distance_cache(tmp_path: Path) -> None:
    blocks = sweep._cluster_cached_blocks(
        args=_cache_args(tmp_path),
        clusterer=None,
        selected_subblocks={"singleton": ["s1"]},
        cache_dir=tmp_path / "cache",
        arrow_dataset=cast(ArrowDataset, None),
        eps_values=[0.35, 0.45],
    )
    assert blocks["singleton"].labels_by_eps == {0.35: [0], 0.45: [0]}


def test_distance_cache_rejects_a_changed_arrow_generation(tmp_path: Path) -> None:
    args = _cache_args(tmp_path)
    cache = tmp_path / "cache.pkl"
    _write_cache(cache, sweep._cache_metadata(args, "block", ["s1", "s2"], "first-generation"))

    expected = sweep._cache_metadata(args, "block", ["s1", "s2"], "second-generation")
    with pytest.raises(ValueError):
        sweep._load_cached_distance(cache, expected)


@pytest.fixture(scope="module")
def name_policy_arrow(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("eps-name-policy") / "arrow"
    dataset = _dataset([("孝", "", "鈴木"), ("孝徳", "", "鈴木")], {})
    prepare_seed_arrow_bundle(dataset, root)
    return root


def _sweep_pair(args: argparse.Namespace, arrow: ArrowDataset, cache_dir: Path) -> dict[float, list[int]]:
    scorer = Clusterer(
        FeaturizationInfo(["year_diff"]),
        constant_distance_classifier(0.1, features=1),
        cluster_model=FastCluster(eps=0.5),
        n_jobs=1,
    )
    blocks = sweep._cluster_cached_blocks(
        args=args,
        clusterer=scorer,
        selected_subblocks={"block": ["0", "1"]},
        cache_dir=cache_dir,
        arrow_dataset=arrow,
        eps_values=[0.35, 0.45],
    )
    return blocks["block"].labels_by_eps


def test_distance_cache_recomputes_for_the_new_name_policy(tmp_path: Path, name_policy_arrow: Path) -> None:
    args = _cache_args(name_policy_arrow, "--compute-missing-dists")
    cache = sweep._distance_cache_path(tmp_path, args.dataset, 0, "block")
    with ArrowDataset.open(name_policy_arrow) as arrow:
        metadata = sweep._cache_metadata(args, "block", ["0", "1"], arrow.generation_id)
        stale = metadata.copy()
        stale["distance_policy_version"] -= 1
        _write_cache(cache, stale, 0.1)
        with pytest.raises(ValueError):
            _sweep_pair(args, arrow, tmp_path)

        args.overwrite_dists = True
        computed = _sweep_pair(args, arrow, tmp_path)
        assert list(sweep._load_cached_distance(cache, metadata)) == [LARGE_DISTANCE]

        args.overwrite_dists = args.compute_missing_dists = False
        assert _sweep_pair(args, arrow, tmp_path) == computed


def test_interrupted_distance_write_leaves_block_resumable(
    tmp_path: Path, name_policy_arrow: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _cache_args(name_policy_arrow, "--compute-missing-dists")

    def out_of_space(payload, stream, **kwargs):
        stream.write(b"partial")
        raise OSError("out of space")

    with ArrowDataset.open(name_policy_arrow) as arrow:
        with monkeypatch.context() as patch:
            patch.setattr(pickle, "dump", out_of_space)
            with pytest.raises(OSError):
                _sweep_pair(args, arrow, tmp_path)
        assert not list(tmp_path.glob("*.pkl"))
        assert _sweep_pair(args, arrow, tmp_path)


@pytest.mark.parametrize("reordered", [False, True], ids=["production-attachment", "reordered-cache-members"])
def test_attachment_reuses_only_matching_clusters_at_the_current_eps(reordered: bool) -> None:
    full, solo = "b|subblock=full", "b|subblock=solo"
    cluster_blocks = {
        full: sweep.CachedBlockClusters(["1", "2", "3"], {0.5: [1, 1, 2], 0.95: [1, 1, 1]}),
        solo: sweep.CachedBlockClusters(["4"], {0.5: [0], 0.95: [0]}),
    }

    class Model:
        cluster_model = FastCluster(eps=0.1)

        def _predict_from_arrow_request(self, block_dict, arrow_dataset, **options):
            members = ["2", "1", "3"] if reordered else ["1", "2", "3"]
            bulk = options["bulk_clusters"]({full: members, solo: ["4"]})
            # Residual attachment must see the same EPS as the cached bulk cut.
            anchor = f"{full}_1" if self.cluster_model.eps > 0.7 else f"{solo}_0"
            return {**bulk, anchor: [*bulk[anchor], "5"]}, None

    model = Model()

    def assignments(eps: float) -> dict[str, str]:
        return sweep._attach_for_eps(
            eps=eps,
            clusterer=model,
            block_dict={"b": ["1", "2", "3", "4", "5"]},
            cluster_blocks=cluster_blocks,
            arrow_dataset=cast(ArrowDataset, None),
            args=argparse.Namespace(batching_threshold=3, total_ram_bytes=1),
        )

    if reordered:
        with pytest.raises(ValueError):
            assignments(0.5)
    else:
        low = assignments(0.5)
        high = assignments(0.95)
        assert low["1"] == low["2"] != low["3"]
        assert low["5"] == low["4"] != low["1"]
        assert high["1"] == high["2"] == high["3"] == high["5"] != high["4"]


def test_distance_cache_separates_heads_feature_contract_and_constraints(tmp_path: Path) -> None:
    source = tmp_path / "source"
    clusterer = write_synthetic_pairwise_bundle(
        source, artifact_hashes=canonical_artifact_hashes(), release_version="1.5"
    )
    original = sweep._distance_model_digest(source, clusterer)

    def digest(name: str) -> str:
        path = tmp_path / name
        write_pairwise_production_bundle(
            clusterer, path, release_version="1.5", eps_calibration=CALIBRATED_EPS_CALIBRATION
        )
        return sweep._distance_model_digest(path, clusterer)

    clusterer.use_default_constraints_as_supervision = False
    assert digest("unconstrained") != original
    clusterer.use_default_constraints_as_supervision = True
    clusterer.feature_contract["name_counts_manifest_sha256"] = "a" * 64
    assert digest("other-index") != original
    clusterer.feature_contract = canonical_artifact_hashes()
    clusterer.nameless_classifier = tiny_binary_booster(clusterer.nameless_classifier.n_features_in_, seed=24)
    other = digest("other-head")
    args = _cache_args(tmp_path)
    args.pairwise_model_sha256 = original
    cache = tmp_path / "cache.pkl"
    _write_cache(cache, sweep._cache_metadata(args, "block", ["1", "2"], "generation"))
    args.pairwise_model_sha256 = other
    with pytest.raises(ValueError):
        sweep._load_cached_distance(cache, sweep._cache_metadata(args, "block", ["1", "2"], "generation"))


def test_eps_sweep_rejects_sealed_dataset_before_reference_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = tmp_path / "roles.json"
    replace_json(roles, assign_block_roles([BlockSpec("dummy", 2)], {"final_test": 1}))
    args = sweep.parse_args(
        _cli(
            f"--block-role-assignments={roles}",
            f"--output-dir={tmp_path / 'out'}",
            f"--arrow-root={tmp_path}",
            "--n-jobs=1",
        )
    )

    def reject_read(*args, **kwargs):
        pytest.fail("sealed identities reached reference collection")

    monkeypatch.setattr(sweep, "load_identity_ledger", reject_read)
    with pytest.raises(ValueError):
        sweep.run(args)


def test_single_dataset_diagnostics_cannot_open_sealed_role() -> None:
    with pytest.raises(SystemExit):
        sweep.parse_args(_cli("--role=final_test"))


def test_sweep_role_rejects_fit_pool_and_blocks_from_another_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit):
        sweep.parse_args(_cli("--role=fit_pool"))
    roles = tmp_path / "roles.json"
    replace_json(roles, assign_block_roles([BlockSpec("dummy", 2)], {"final_test": 1}))
    args = sweep.parse_args(
        _cli(f"--block-role-assignments={roles}", f"--output-dir={tmp_path / 'out'}", "--role=dev_test")
    )
    monkeypatch.setattr(sweep, "load_identity_ledger", lambda *a, **k: pytest.fail("reached reference collection"))
    with pytest.raises(ValueError, match="not in the frozen dev_test pool"):
        sweep.run(args)


@pytest.mark.parametrize("max_subblocks", [None, 1], ids=["full-block", "smoke-limit"])
def test_plan_keeps_unlabeled_subblocks_outside_limited_smokes(max_subblocks: int | None) -> None:
    args = argparse.Namespace(
        dataset="unit", batching_threshold=2, max_subblocks=max_subblocks, subblock_selection="gold-heavy"
    )
    blocks = {"a": ["s1", "s2"], "b": ["s3", "s4"]}
    model = Clusterer(FeaturizationInfo(["year_diff"]), None, n_jobs=1)
    selected, plan = sweep._plan_subblocks(args, model, blocks, {"s1": "A"}, cast(ArrowDataset, object()))
    assert set(selected) == ({"a"} if max_subblocks else {"a", "b"})
    assert plan["executed_pair_count"] == len(selected)
