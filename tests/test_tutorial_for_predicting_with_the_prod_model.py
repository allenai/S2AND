"""Run the tutorial's Arrow CLI through native clustering."""

import json
from pathlib import Path

import pytest

from s2and import production_model
from s2and.featurizer import FeaturizationInfo
from s2and.incremental_linking.feature_block_arrow import write_name_counts_index, write_raw_arrow_batch_lookup_indexes
from s2and.model import Clusterer, FastCluster
from scripts import tutorial_for_predicting_with_the_prod_model as tutorial
from scripts.common.arrow_conversion_helpers import write_raw_planner_arrow_from_anddata
from tests.helpers import write_test_arrow_artifact_manifest
from tests.incremental_test_helpers import _dataset
from tests.model_helpers import constant_distance_classifier

pytestmark = pytest.mark.tooling


def test_arrow_tutorial_writes_clusters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = _dataset([("Ada", "", "Lovelace"), ("Ada", "", "Lovelace"), ("Alan", "", "Turing")], {})
    arrow_dir = tmp_path / "arrow"
    paths = write_raw_planner_arrow_from_anddata(dataset, arrow_dir, include_specter=True)
    paths, _ = write_raw_arrow_batch_lookup_indexes(paths, arrow_dir)
    paths["name_counts_index"], _ = write_name_counts_index(arrow_dir, ({}, {}, {}, {}))
    write_test_arrow_artifact_manifest(arrow_dir, paths)

    info = FeaturizationInfo(["year_diff"])
    clusterer = Clusterer(
        info,
        constant_distance_classifier(0.1, features=info),
        cluster_model=FastCluster(linkage="average", eps=0.5),
        n_jobs=1,
    )
    model_path = tmp_path / "model"

    def load_model(path: Path, *, n_jobs: int) -> Clusterer:
        assert path == model_path
        assert n_jobs == 1
        return clusterer

    monkeypatch.setattr(production_model, "load_production_model", load_model)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    output = tmp_path / "clusters.json"
    tutorial.main(
        [
            "--model-path",
            str(model_path),
            "--arrow-dataset",
            str(arrow_dir),
            "--n-jobs",
            "1",
            "--output-json",
            str(output),
        ]
    )

    clusters = json.loads(output.read_text(encoding="utf-8"))
    assert sorted(clusters.values()) == [["0", "1"], ["2"]]
