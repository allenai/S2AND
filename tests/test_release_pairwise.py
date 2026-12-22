from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pytest

from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.arrow_training import load_signatures_from_arrow
from s2and.feature_port import read_arrow_signature_ids
from s2and.name_counts_index import NameCountsIndex
from s2and.name_tuple_artifact import NameTupleArtifact
from s2and.orcid_prefix_counts import LoadedOrcidPrefixCounts
from s2and.production_training_contract import block_membership_sha256, load_model_plan
from scripts.common.plan_datasets import plan_unknown_signatures
from scripts.pairwise import release_pairwise
from tests.fixture_templates import copy_template
from tests.helpers import write_minimal_arrow_prediction_bundle

pytestmark = pytest.mark.tooling


@pytest.mark.parametrize(
    ("values", "error"),
    [
        (["s1", "s2"], None),
        (["s1", None], "Arrow signature_id must be a nonempty string, got None$"),
        (["s1", "s1"], "duplicate signature_id='s1'"),
    ],
    ids=["valid", "null", "duplicate"],
)
def test_read_arrow_signature_ids_projects_and_validates(tmp_path: Path, values: list[Any], error: str | None) -> None:
    # Use raw IPC to exercise validation independently of the native lookup index.
    path = tmp_path / "signatures.arrow"
    table = pa.table({"unrelated": [0, 0], "signature_id": values})
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table, max_chunksize=1)
    lease = SimpleNamespace(open_file=lambda _key: path.open("rb"))
    arrow = cast(ArrowDataset, SimpleNamespace(use=lambda: nullcontext(lease)))
    if error is None:
        assert read_arrow_signature_ids(arrow) == {"s1", "s2"}
    else:
        with pytest.raises(ValueError, match=error):
            read_arrow_signature_ids(arrow)


def test_plan_populations_match_training_reader(
    calibration_args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = load_model_plan(calibration_args.model_plan)
    tmp_path = calibration_args.model_plan.parent
    root = tmp_path / "arrow"
    paths = write_minimal_arrow_prediction_bundle(root)
    complete = set(load_signatures_from_arrow(paths["signatures"]))
    monkeypatch.setattr(release_pairwise, "open_plan_arrow", lambda _dataset: ArrowDataset.open(root))
    monkeypatch.setattr(release_pairwise, "heldout_signature_ids", lambda _dataset: {"q1", "q2"})
    monkeypatch.setattr(release_pairwise, "excluded_signature_ids", lambda _dataset: {"seed1"})
    _write_json(plan.datasets["random"].files["heldout_pairs"], [{"signature_id_1": "q1", "signature_id_2": "q2"}])
    populations = release_pairwise._plan_populations(plan)
    release_pairwise._check_plan_leakage(plan, populations)
    assert populations["random"]["development"] == complete - {"q1", "q2", "seed1"}
    assert populations["random"]["heldout"] == {"q1", "q2"}


# Stubbed datasets expose these development blocks; candidates record their digest.
_FAKE_BLOCKS = {"b1": ["s1", "s2"], "b2": ["s3"]}
_RECORDED_POPULATIONS = {
    "random": {"block_membership_sha256": block_membership_sha256(_FAKE_BLOCKS), "test_block_ids": ["b2"]}
}
_TRAINING_CONFIG = Path("reproducibility/pairwise_training_config.json")
_TRAINING_SUMMARY = Path("reproducibility/pairwise_training_summary.json")


def _write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    return path


class _StubCalibrationClusterer:
    def __init__(self) -> None:
        self.cluster_model = argparse.Namespace(eps=0.5, close_pair_bonus=0.0, close_pair_distance=0.0)

    @staticmethod
    def filter_blocks(blocks: dict[str, list[str]]) -> dict[str, list[str]]:
        return {key: values for key, values in blocks.items() if len(values) > 1}


class _FakeRustFeaturizer:
    """Stand-in featurizer that records the cluster seeds overlaid on it."""

    def __init__(self, dataset_name: str) -> None:
        self.dataset_name = dataset_name
        self.seeds: list[tuple[Any, Any]] = []

    def with_cluster_seeds(self, require: Any, disallow: Any) -> _FakeRustFeaturizer:
        self.seeds.append((require, disallow))
        return self


def _artifact_authority() -> release_pairwise.ProductionArtifactAuthority:
    tuples = NameTupleArtifact(pairs=frozenset({("a", "b")}), data_sha256="d" * 64)
    return release_pairwise.ProductionArtifactAuthority(
        name_counts_index=NameCountsIndex(
            native=argparse.Namespace(name_counts_manifest_sha256="c" * 64), path="counts"
        ),
        name_tuples=tuples,
        orcid_prefix_counts=LoadedOrcidPrefixCounts(
            counts={}, data_sha256="e" * 64, name_tuples_sha256=tuples.data_sha256
        ),
    )


@pytest.fixture(scope="module")
def _calibration_template(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("pairwise-calibration")
    files = {
        "arrow": _write_json(root / "dataset/random/manifest.json", {}),
        "clusters": _write_json(root / "dataset/random/random_clusters.json", {"c": {"signature_ids": ["s1", "s2"]}}),
        "heldout_blocks": _write_json(root / "dataset/heldout/test_blocks.json", {"b9": ["t1"]}),
        "heldout_pairs": _write_json(root / "dataset/heldout/test_pairs.json", []),
    }
    _write_json(
        root / "model_plan.json",
        {
            "release_version": "1.3",
            "datasets": {"random": {role: _file_spec(path) for role, path in files.items()}},
            "eps": {"grid": [0.3, 0.6], "minimum_dataset_f1": 0.0, "minimum_signature_weighted_f1": 0.0},
        },
    )
    bundle = root / "source_bundle"
    _write_json(bundle / _TRAINING_CONFIG, {"training_scope": "production_full", "data_random_seed": 1111})
    _write_json(bundle / _TRAINING_SUMMARY, {"cluster_test_splits": _RECORDED_POPULATIONS})
    _write_json(bundle / "manifest.json", {})

    def snapshot() -> dict[Path, str]:
        return {path.relative_to(root): sha256_file(path) for path in root.rglob("*") if path.is_file()}

    original = snapshot()
    yield root
    assert snapshot() == original


def _file_spec(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256_file(path)}


def _bind_plan(args: argparse.Namespace, **bindings: object) -> None:
    path = args.source_bundle / _TRAINING_CONFIG
    config = json.loads(path.read_bytes())
    config["model_plan_content_sha256"] = load_model_plan(args.model_plan).content_sha256
    _write_json(path, {**config, **bindings})


def _patch_calibration(
    monkeypatch: pytest.MonkeyPatch,
    clusterer: _StubCalibrationClusterer,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    finalizations: list[dict[str, Any]] = []
    featurizer_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(release_pairwise, "_load_release_artifacts", lambda _args: _artifact_authority())

    def load_pending(*_args: Any, **kwargs: Any) -> _StubCalibrationClusterer:
        assert kwargs["expected_eps_calibration"] == "pending"
        return clusterer

    class _FakeArrow(str):
        name_counts_index: Any

    @contextmanager
    def open_arrow(dataset: Any):
        arrow = _FakeArrow(f"arrow:{dataset.files['arrow'].parent.name}")
        arrow.name_counts_index = _artifact_authority().name_counts_index
        yield arrow

    def build_featurizer(dataset: Any, arrow_dataset: Any, **kwargs: Any) -> _FakeRustFeaturizer:
        featurizer_calls.append({"name": dataset.name, "arrow": arrow_dataset, **kwargs})
        return _FakeRustFeaturizer(dataset.name)

    monkeypatch.setattr(release_pairwise, "_load_pairwise_staging_model", load_pending)
    monkeypatch.setattr(release_pairwise, "open_plan_arrow", open_arrow)
    monkeypatch.setattr(
        release_pairwise,
        "load_development_dataset",
        lambda name, *_args, **_kwargs: argparse.Namespace(
            name=name,
            get_blocks=lambda: _FAKE_BLOCKS,
            split_cluster_signatures=lambda: ({}, {"b1": ["s1", "s2"], "b2": ["s3"]}, {}),
            construct_cluster_to_signatures=lambda _blocks: {"c": ["s1", "s2"]},
            cluster_seeds_require={},
            cluster_seeds_disallow=set(),
        ),
    )
    monkeypatch.setattr(release_pairwise, "build_verified_rust_featurizer", build_featurizer)

    def finalize(**kwargs: Any) -> None:
        finalizations.append(kwargs)
        shutil.copytree(kwargs["source_bundle_dir"], kwargs["output_bundle_dir"])

    monkeypatch.setattr(release_pairwise, "finalize_pairwise_eps", finalize)
    return finalizations, featurizer_calls


@pytest.fixture
def calibration_args(_calibration_template: Path, tmp_path: Path) -> argparse.Namespace:
    copy_template(_calibration_template, tmp_path)
    args = argparse.Namespace(
        source_bundle=tmp_path / "source_bundle",
        model_plan=tmp_path / "model_plan.json",
        output_bundle=tmp_path / "calibrated",
        output_report=tmp_path / "calibration.json",
        name_counts_index_root=tmp_path / "counts",
        n_jobs=1,
        pin_eps=0.38,
        pin_close_pair=[8.0, 0.05],
    )
    _bind_plan(args)
    return args


def _set_unknowns(args: argparse.Namespace, ids: list[str]) -> dict[str, Any]:
    plan = json.loads(args.model_plan.read_bytes())
    sidecar = args.model_plan.parent / "dataset/random/restored_unknown_signature_ids_20261009.json"
    plan["datasets"]["random"]["unknown_signatures"] = _file_spec(_write_json(sidecar, ids))
    _write_json(args.model_plan, plan)
    _bind_plan(args)
    return plan_unknown_signatures(load_model_plan(args.model_plan).datasets["random"]).binding()


def test_calibrate_eps_accepts_a_relocated_unknown_sidecar(
    calibration_args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = calibration_args
    binding = _set_unknowns(args, ["s2"])
    # The training machine recorded another location for the same sidecar bytes.
    binding["path"] = str(args.model_plan.parent / "elsewhere" / Path(binding["path"]).name)
    _bind_plan(args, unknown_signature_inputs={"random": binding})
    finalizations, _ = _patch_calibration(monkeypatch, _StubCalibrationClusterer())
    report = release_pairwise.calibrate_eps(args)
    assert report["validation_identities"]["random"]["signature_count"] == 2
    assert len(finalizations) == 1


def test_b3_report_scores_known_signatures_at_full_precision() -> None:
    # One of three signatures sits alone: precision 1, recall (1 + 1/2 + 1/2) / 3, kept at full precision.
    exact = release_pairwise._b3_report({"t": ["a", "b"], "u": ["c"]}, {"p": ["a"], "q": ["b"], "r": ["c"]})
    assert exact["precision"] == 1.0
    assert exact["recall"] == pytest.approx(2 / 3, abs=1e-12)
    assert exact["f1"] == pytest.approx(0.8, abs=1e-12)
    # Unknown signatures leave the score after the coverage check.
    known = release_pairwise._b3_report({"t": ["a", "b", "c"]}, {"p": ["a", "b"], "q": ["c"]}, frozenset({"c"}))
    assert (known["f1"], known["signature_count"]) == (1.0, 2)
    with pytest.raises(ValueError, match="at least one known signature"):
        release_pairwise._b3_report({"t": ["a"]}, {"p": ["a"]}, frozenset({"a"}))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("blocks", "differ from the model's training population for 'random'"),
        ("eps-grid", "^Calibration model plan differs from the training plan$"),
        ("sidecar-changed", "^Unknown-signature sidecar changed after training for 'random'$"),
    ],
    ids=["changed-blocks", "changed-eps-grid", "changed-sidecar"],
)
def test_calibrate_eps_rejects_invalid_training_inputs(
    calibration_args: argparse.Namespace,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
    message: str,
) -> None:
    args = calibration_args
    if change == "blocks":
        _write_json(
            args.source_bundle / _TRAINING_SUMMARY,
            {"cluster_test_splits": {"random": {"block_membership_sha256": "0" * 64, "test_block_ids": ["b2"]}}},
        )
    elif change == "eps-grid":
        plan = json.loads(args.model_plan.read_bytes())
        plan["eps"]["grid"] = [0.4]
        _write_json(args.model_plan, plan)
    else:
        binding = _set_unknowns(args, ["s2"])
        # Rebind the plan so the separate training sidecar check sees the drift.
        _set_unknowns(args, [])
        _bind_plan(args, unknown_signature_inputs={"random": binding})

    finalizations, featurizer_calls = _patch_calibration(monkeypatch, _StubCalibrationClusterer())
    with pytest.raises(ValueError, match=message):
        release_pairwise.calibrate_eps(args)

    assert not featurizer_calls
    assert not finalizations
    assert not args.output_bundle.exists()


def test_pairwise_predictions_forward_the_ram_budget_to_rust_featurization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: list[dict[str, Any]] = []

    def featurize(rust_featurizer: Any, pairs: list[Any], featurizer_info: Any, **kwargs: Any) -> tuple[Any, ...]:
        received.append({"featurizer": rust_featurizer, "pairs": pairs, "info": featurizer_info, **kwargs})
        rows = len(pairs)
        return np.zeros((rows, 2)), np.asarray([pair[2] for pair in pairs], dtype=float), np.zeros((rows, 1))

    monkeypatch.setattr(release_pairwise, "featurize_pairs_with_rust", featurize)
    classifier = argparse.Namespace(predict_proba=lambda rows: np.tile([0.2, 0.8], (len(rows), 1)))
    clusterer = argparse.Namespace(
        featurizer_info="main-info",
        nameless_featurizer_info="nameless-info",
        classifier=classifier,
        nameless_classifier=classifier,
    )
    featurizer = _FakeRustFeaturizer("pairs")

    release_pairwise._pairwise_predictions(
        [("a", "b", 1), ("c", "d", 0)],
        featurizer,
        clusterer,
        argparse.Namespace(n_jobs=3, total_ram_bytes=4096),
    )

    assert len(received) == 1
    assert received[0]["featurizer"] is featurizer
    assert received[0]["info"] == "main-info"
    assert received[0]["nameless_featurizer_info"] == "nameless-info"
    assert received[0]["n_jobs"] == 3
    assert received[0]["total_ram_bytes"] == 4096


@pytest.mark.parametrize(
    "change",
    [None, "blocks", "wrong-index", "bad-close-pair"],
    ids=["pinned", "changed-blocks", "wrong-index", "bad-cp"],
)
def test_calibrate_eps_stamps_pinned_linkage_after_input_checks(
    calibration_args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch, change: str | None
) -> None:
    args = calibration_args
    if change == "blocks":
        _write_json(
            args.source_bundle / _TRAINING_SUMMARY,
            {"cluster_test_splits": {"random": {"block_membership_sha256": "0" * 64, "test_block_ids": ["b2"]}}},
        )
    finalizations, featurizer_calls = _patch_calibration(monkeypatch, _StubCalibrationClusterer())
    if change == "wrong-index":

        @contextmanager
        def bad_arrow(_dataset: Any):
            yield SimpleNamespace(name_counts_index=SimpleNamespace(manifest_sha256="f" * 64))

        monkeypatch.setattr(release_pairwise, "open_plan_arrow", bad_arrow)
    cp_args = ("8", "0") if change == "bad-close-pair" else ("8", "0.05")
    cli = ["calibrate-eps", "--pin-eps", "0.38", "--pin-close-pair", *cp_args]
    for name in ("source_bundle", "model_plan", "output_bundle", "output_report", "name_counts_index_root"):
        cli.extend((f"--{name.replace('_', '-')}", str(getattr(args, name))))
    parsed = release_pairwise.build_parser().parse_args(cli)

    if change in {"blocks", "wrong-index", "bad-close-pair"}:
        with pytest.raises(ValueError):
            release_pairwise.calibrate_eps(parsed)
        assert not finalizations
        return
    report = release_pairwise.calibrate_eps(parsed)

    assert not featurizer_calls
    (finalized,) = finalizations
    assert (finalized["new_eps"], finalized["close_pair_bonus"], finalized["close_pair_distance"]) == (0.38, 8.0, 0.05)
    assert report["selection_mode"] == "pinned"
    assert report["validation_identities"]["random"]["signature_count"] == 2
    assert json.loads(args.output_report.read_bytes()) == report


def test_calibrate_eps_pins_and_validates_large_merge_cut(
    calibration_args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = calibration_args
    finalizations, _ = _patch_calibration(monkeypatch, _StubCalibrationClusterer())
    base_cli = ["calibrate-eps", "--pin-eps", "0.38", "--pin-close-pair", "8", "0.05"]
    for name in ("source_bundle", "model_plan", "output_bundle", "output_report", "name_counts_index_root"):
        base_cli.extend((f"--{name.replace('_', '-')}", str(getattr(args, name))))

    bad = release_pairwise.build_parser().parse_args([*base_cli, "--pin-large-merge", "0.38", "20"])
    with pytest.raises(ValueError, match="--pin-large-merge"):
        release_pairwise.calibrate_eps(bad)
    assert not finalizations

    good = release_pairwise.build_parser().parse_args([*base_cli, "--pin-large-merge", "0.32", "20"])
    report = release_pairwise.calibrate_eps(good)
    (finalized,) = finalizations
    assert (finalized["large_merge_eps"], finalized["large_merge_min_size"]) == (0.32, 20)
    assert (report["selected_large_merge_eps"], report["selected_large_merge_min_size"]) == (0.32, 20)
