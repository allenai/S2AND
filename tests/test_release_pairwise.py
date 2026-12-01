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

_CalibrationScores = dict[float | tuple[bool, float], float | tuple[float, float, float]]


@pytest.mark.parametrize(
    ("values", "error"),
    [
        (["s1", "s2"], None),
        (["s1", None], "Arrow signature_id must be a nonempty string, got None$"),
        (["s1", ""], "Arrow signature_id must be a nonempty string, got ''$"),
        ([1, 2], "Arrow signature_id must be a nonempty string, got 1$"),
        (["s1", "s1"], "duplicate signature_id='s1'"),
    ],
    ids=["valid", "null", "empty", "integer", "duplicate"],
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
_UNSPLIT_SCORES: _CalibrationScores = {0.3: 1.0, 0.6: 1.0}


def _write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    return path


class _StubCalibrationClusterer:
    def __init__(self) -> None:
        self.cluster_model = argparse.Namespace(eps=0.5, close_pair_bonus=0.0, close_pair_distance=0.0)
        self.n_jobs = 1
        self.events: list[tuple[Any, ...]] = []
        self.close_pairs: list[tuple[float, float]] = []
        self.distance_ram: list[int | None] = []

    @staticmethod
    def filter_blocks(blocks: dict[str, list[str]]) -> dict[str, list[str]]:
        return {key: values for key, values in blocks.items() if len(values) > 1}

    def make_distance_matrices_from_rust_featurizer(
        self,
        blocks: dict[str, list[str]],
        rust_featurizer: Any,
        total_ram_bytes: int | None = None,
    ) -> dict[str, object]:
        self.events.append(("build", rust_featurizer.dataset_name))
        self.distance_ram.append(total_ram_bytes)
        return {key: object() for key in blocks}

    def predict_eps_grid_from_rust_featurizer(
        self,
        blocks: dict[str, list[str]],
        rust_featurizer: Any,
        dists: dict[str, object],
        eps_grid: list[float],
    ) -> tuple[list[str], dict[float, np.ndarray]]:
        assert dists is not None
        bonus = float(self.cluster_model.close_pair_bonus)
        self.events.append(("predict_eps_grid", rust_featurizer.dataset_name, tuple(float(eps) for eps in eps_grid)))
        self.close_pairs.append((bonus, float(self.cluster_model.close_pair_distance)))
        # One cluster holds both signatures; its id encodes the EPS and the bonus for the stub scorer.
        offset = 10_000 if bonus > 0 else 0
        return ["s1", "s2"], {float(eps): np.full(2, offset + round(eps * 1000), dtype=np.int64) for eps in eps_grid}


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


def _set_eps(args: argparse.Namespace, **eps: object) -> None:
    plan = json.loads(args.model_plan.read_bytes())
    plan["eps"].update(eps)
    _write_json(args.model_plan, plan)
    _bind_plan(args)


def _patch_calibration(
    monkeypatch: pytest.MonkeyPatch,
    clusterer: _StubCalibrationClusterer,
    scores: _CalibrationScores,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    finalizations: list[dict[str, Any]] = []
    featurizer_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(release_pairwise, "_load_release_artifacts", lambda _args: _artifact_authority())

    def load_pending(*_args: Any, **kwargs: Any) -> _StubCalibrationClusterer:
        assert kwargs["expected_eps_calibration"] == "pending"
        return clusterer

    @contextmanager
    def open_arrow(dataset: Any):
        yield f"arrow:{dataset.files['arrow'].parent.name}"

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

    class StubScorer:
        def __init__(self, *_args: Any) -> None:
            pass

        @staticmethod
        def report(ids: np.ndarray) -> dict[str, Any]:
            bonus_on, eps = int(ids[0]) >= 10_000, (int(ids[0]) % 10_000) / 1000
            # Scores keyed by EPS apply to both linkage settings; a (bonus_on, EPS) key overrides.
            score = scores.get((bonus_on, eps), scores.get(eps))
            assert score is not None
            # A bare number is F1 at full precision and recall; a triple gives all three.
            precision, recall, f1 = score if isinstance(score, tuple) else (1.0, 1.0, score)
            return {"precision": precision, "recall": recall, "f1": f1, "signature_count": 2}

    monkeypatch.setattr(release_pairwise, "_B3Scorer", StubScorer)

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
        total_ram_bytes=2048,
    )
    _bind_plan(args)
    return args


def test_calibrate_eps_binds_plan_reuses_matrices_applies_floors_and_smallest_tie_break(
    calibration_args: argparse.Namespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = calibration_args
    _set_eps(args, grid=[0.6, 0.4, 0.2], minimum_dataset_f1=0.75, minimum_signature_weighted_f1=0.75)
    args.n_jobs = 5
    clusterer = _StubCalibrationClusterer()
    finalizations, featurizer_calls = _patch_calibration(monkeypatch, clusterer, {0.2: 0.8, 0.4: 0.8, 0.6: 0.7})

    report = release_pairwise.calibrate_eps(args)

    # The plan's own Arrow dataset builds features for the filtered validation blocks only.
    assert [(call["name"], call["arrow"], call["num_threads"]) for call in featurizer_calls] == [
        ("random", "arrow:random", 5)
    ]
    assert featurizer_calls[0]["name_counts_manifest_sha256"] == "c" * 64
    # "b2" has one signature and is dropped.
    assert featurizer_calls[0]["signature_ids"] == {"s1", "s2"}
    assert [event for event in clusterer.events if event[0] == "build"] == [("build", "random")]
    # One call per close-pair setting cuts the shared matrices at every EPS.
    assert [event for event in clusterer.events if event[0] == "predict_eps_grid"] == [
        ("predict_eps_grid", "random", (0.2, 0.4, 0.6))
    ] * len(release_pairwise.CLOSE_PAIR_CANDIDATES)
    assert clusterer.close_pairs == list(release_pairwise.CLOSE_PAIR_CANDIDATES)
    assert clusterer.distance_ram == [2048]
    assert clusterer.cluster_model.eps == pytest.approx(0.5)
    # The source model's linkage settings are restored, and a tie keeps plain linkage.
    assert (clusterer.cluster_model.close_pair_bonus, clusterer.cluster_model.close_pair_distance) == (0.0, 0.0)
    assert report["selected_close_pair_bonus"] == 0.0
    assert finalizations[0]["close_pair_bonus"] == 0.0
    assert clusterer.n_jobs == 5
    assert report["selected_eps"] == pytest.approx(0.2)
    assert finalizations[0]["new_eps"] == pytest.approx(0.2)
    assert "expected_old_eps" not in finalizations[0]
    assert args.output_bundle.is_dir() and args.output_report.is_file()
    report_bytes = args.output_report.read_bytes()
    assert b"\r" not in report_bytes
    assert report_bytes == (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")


@pytest.mark.parametrize(
    "mode",
    ["direct", "resume", "retry", "changed-plan"],
    ids=["opt-in-upfront", "opt-in-after-rejection", "retry-without-opt-in", "changed-plan"],
)
def test_calibrate_eps_requires_an_opt_in_to_select_a_bonus_at_zero_tolerance(
    calibration_args: argparse.Namespace,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    args = calibration_args
    _set_eps(args, grid=[0.6, 0.4, 0.2])
    scores: _CalibrationScores = {0.2: 0.7, 0.4: 0.8, 0.6: 0.75, (True, 0.4): 0.9}
    finalizations, featurizer_calls = _patch_calibration(monkeypatch, _StubCalibrationClusterer(), scores)
    cli_args = ["calibrate-eps"]
    for name in ("source_bundle", "model_plan", "output_bundle", "output_report", "name_counts_index_root"):
        cli_args.extend((f"--{name.replace('_', '-')}", str(getattr(args, name))))
    parser = release_pairwise.build_parser()
    approved = parser.parse_args([*cli_args, "--allow-zero-precision-f1-tolerance"])
    unapproved = parser.parse_args(cli_args)
    pending_path = args.output_report.with_name(f"{args.output_report.name}.pending.json")
    approval_message = (
        r"EPS calibration selected a close-pair bonus with zero precision_f1_tolerance\. Trials are saved"
    )
    if mode != "direct":
        with pytest.raises(ValueError, match=approval_message):
            release_pairwise.calibrate_eps(unapproved)
        assert not finalizations
        assert not args.output_bundle.exists()
        assert not args.output_report.exists()
        pending = json.loads(pending_path.read_text(encoding="utf-8"))
        assert pending["report"]["selected_close_pair_bonus"] == 8.0
        assert len(pending["report"]["trials"]) == 3 * len(release_pairwise.CLOSE_PAIR_CANDIDATES)
        assert len(featurizer_calls) == 1
    if mode == "retry":
        with pytest.raises(ValueError, match=approval_message):
            release_pairwise.calibrate_eps(unapproved)
        assert len(featurizer_calls) == 1
        assert not finalizations
        assert pending_path.exists()
        return
    if mode == "changed-plan":
        original_plan = args.model_plan.read_bytes()
        original_pending = pending_path.read_bytes()
        args.model_plan.write_bytes(original_plan + b"\n")
        with pytest.raises(ValueError, match="Pending calibration trials do not match the inputs"):
            release_pairwise.calibrate_eps(approved)
        assert len(featurizer_calls) == 1
        assert not finalizations
        assert pending_path.read_bytes() == original_pending
        args.model_plan.write_bytes(original_plan)
    report = release_pairwise.calibrate_eps(approved)
    assert len(featurizer_calls) == 1
    assert not pending_path.exists()
    assert json.loads(args.output_report.read_text(encoding="utf-8")) == report
    bonus, distance = release_pairwise.CLOSE_PAIR_CANDIDATES[1]
    assert (report["selected_eps"], report["selected_close_pair_bonus"], report["selected_close_pair_distance"]) == (
        pytest.approx(0.4),
        bonus,
        distance,
    )
    assert (finalizations[0]["close_pair_bonus"], finalizations[0]["close_pair_distance"]) == (bonus, distance)
    assert len(report["trials"]) == 3 * len(release_pairwise.CLOSE_PAIR_CANDIDATES)
    assert {(trial["close_pair_bonus"], trial["eps"]) for trial in report["trials"]} == {
        (candidate[0], eps) for candidate in release_pairwise.CLOSE_PAIR_CANDIDATES for eps in (0.2, 0.4, 0.6)
    }


_FLOOR_SCORES: _CalibrationScores = {
    # Plain linkage.
    0.2: (0.99, 0.50, 0.66),
    0.4: (0.93, 0.70, 0.80),
    0.6: (0.90, 0.80, 0.85),
    # With the bonus: precision falls and F1 rises as EPS rises.
    (True, 0.2): (0.97, 0.78, 0.86),
    (True, 0.4): (0.95, 0.81, 0.875),
    (True, 0.6): (0.92, 0.85, 0.884),
}


@pytest.mark.parametrize(
    ("tolerance", "expected_eps"),
    # Bonus F1 is 0.86, 0.875 and 0.884 at EPS 0.2, 0.4 and 0.6, with precision falling as EPS rises.
    [(None, 0.6), (0.01, 0.4)],
    ids=["highest-f1", "highest-precision"],
)
def test_precision_f1_tolerance_selects_the_most_precise_setting_near_the_best_f1(
    calibration_args: argparse.Namespace,
    monkeypatch: pytest.MonkeyPatch,
    tolerance: float | None,
    expected_eps: float,
) -> None:
    args = calibration_args
    eps: dict[str, object] = {"grid": [0.6, 0.4, 0.2]}
    if tolerance is not None:
        eps["precision_f1_tolerance"] = tolerance
    _set_eps(args, **eps)
    finalizations, _ = _patch_calibration(monkeypatch, _StubCalibrationClusterer(), _FLOOR_SCORES)

    args.allow_zero_precision_f1_tolerance = not tolerance
    report = release_pairwise.calibrate_eps(args)

    assert (report["selected_eps"], report["selected_close_pair_bonus"]) == (pytest.approx(expected_eps), 8.0)
    assert finalizations[0]["new_eps"] == pytest.approx(expected_eps)
    assert finalizations[0]["close_pair_bonus"] == 8.0
    assert finalizations[0]["close_pair_distance"] == release_pairwise.CLOSE_PAIR_CANDIDATES[1][1]
    assert report["precision_f1_tolerance"] == (tolerance or 0.0)
    assert report["selection_rule"].startswith(
        "highest precision within" if tolerance else "highest signature-weighted F1"
    )


def _set_unknowns(args: argparse.Namespace, ids: list[str]) -> dict[str, Any]:
    plan = json.loads(args.model_plan.read_bytes())
    sidecar = args.model_plan.parent / "dataset/random/restored_unknown_signature_ids_20261009.json"
    plan["datasets"]["random"]["unknown_signatures"] = _file_spec(_write_json(sidecar, ids))
    _write_json(args.model_plan, plan)
    _bind_plan(args)
    return plan_unknown_signatures(load_model_plan(args.model_plan).datasets["random"]).binding()


def test_eps_scores_knowns_with_a_relocated_unknown_sidecar(
    calibration_args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = calibration_args
    binding = _set_unknowns(args, ["s2"])
    # The training machine recorded another location for the same sidecar bytes.
    binding["path"] = str(args.model_plan.parent / "elsewhere" / Path(binding["path"]).name)
    _bind_plan(args, unknown_signature_inputs={"random": binding})
    actual_scorer = release_pairwise._B3Scorer
    clusterer = _StubCalibrationClusterer()
    _, featurizer_calls = _patch_calibration(monkeypatch, clusterer, _UNSPLIT_SCORES)
    monkeypatch.setattr(release_pairwise, "_B3Scorer", actual_scorer)
    report = release_pairwise.calibrate_eps(args)
    assert featurizer_calls[0]["signature_ids"] == {"s1", "s2"}
    assert report["validation_identities"]["random"]["signature_count"] == 2
    for trial in report["trials"]:
        assert trial["datasets"]["random"]["signature_count"] == 1
        assert trial["signature_count"] == 1
        assert trial["signature_weighted"]["f1"] == 1.0
    assert [event[2] for event in clusterer.events if event[0] == "predict_eps_grid"] == [(0.3, 0.6)] * len(
        release_pairwise.CLOSE_PAIR_CANDIDATES
    )


@pytest.mark.parametrize("unknown", [frozenset(), frozenset({"s3", "s7", "s20"})], ids=["all-known", "unknowns"])
def test_b3_scorer_matches_b3_report(unknown: frozenset[str]) -> None:
    """Calibration scores each EPS with the scorer; it reports exactly what _b3_report reports."""

    rng = np.random.default_rng(11)
    signatures = [f"s{index}" for index in range(40)]

    def partition(ids: np.ndarray, prefix: str) -> dict[str, list[str]]:
        clusters: dict[str, list[str]] = {}
        for signature, cluster in zip(signatures, ids.tolist(), strict=True):
            clusters.setdefault(f"{prefix}{cluster}", []).append(signature)
        return clusters

    true_clusters = partition(rng.integers(0, 9, len(signatures)), "t")
    scorer = release_pairwise._B3Scorer(true_clusters, signatures, unknown)
    for cluster_count in (1, 9):
        predicted_ids = rng.integers(0, cluster_count, len(signatures))
        expected = release_pairwise._b3_report(true_clusters, partition(predicted_ids, "p"), unknown)
        assert scorer.report(predicted_ids) == expected
    # One of three signatures sits alone: precision 1, recall (1 + 1/2 + 1/2) / 3, kept at full precision.
    exact = release_pairwise._B3Scorer({"t": ["a", "b"], "u": ["c"]}, ["a", "b", "c"]).report(np.array([0, 1, 2]))
    assert exact["precision"] == 1.0
    assert exact["recall"] == pytest.approx(2 / 3, abs=1e-12)
    assert exact["f1"] == pytest.approx(0.8, abs=1e-12)
    everyone = frozenset(signatures)
    with pytest.raises(ValueError, match="at least one known signature"):
        release_pairwise._B3Scorer(true_clusters, signatures, everyone).report(np.zeros(len(signatures)))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("blocks", "differ from the model's training population for 'random'"),
        ("eps-grid", "^Calibration model plan differs from the training plan$"),
        ("sidecar-changed", "^Unknown-signature sidecar changed after training for 'random'$"),
        ("sidecar-unbound", "^EPS calibration requires a bundle trained with unknown-signature exclusions$"),
        ("json-only", r"must name published Arrow data: \['random'\]"),
    ],
    ids=["changed-blocks", "changed-eps-grid", "changed-sidecar", "unbound-sidecar", "missing-arrow"],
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
    elif change == "json-only":
        plan = json.loads(args.model_plan.read_bytes())
        spec = _file_spec(_write_json(args.model_plan.parent / "random_signatures.json", {}))
        plan["datasets"]["random"] = dict.fromkeys(("signatures", "papers", "specter_embeddings", "clusters"), spec)
        _write_json(args.model_plan, plan)
        _bind_plan(args)
    else:
        binding = _set_unknowns(args, ["s2"])
        if change == "sidecar-changed":
            # Rebind the plan so the separate training sidecar check sees the drift.
            _set_unknowns(args, [])
            _bind_plan(args, unknown_signature_inputs={"random": binding})

    finalizations, featurizer_calls = _patch_calibration(monkeypatch, _StubCalibrationClusterer(), _UNSPLIT_SCORES)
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
