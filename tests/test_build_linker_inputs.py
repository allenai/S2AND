from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

from s2and import __version__
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.model import Clusterer
from s2and.production_bundle_contract import PAIRWISE_FEATURE_CONTRACT_VERSION
from s2and.production_model import pairwise_bundle_binding
from scripts.common.bundle_hashes import hash_directory
from scripts.common.distance_policy import DISTANCE_POLICY_VERSION
from scripts.linker import build_linker_inputs
from scripts.pairwise.mine_pairwise_pairs import mine_pairs, read_fit_pool_inputs
from tests.stage0_world import build_stage0_world
from tests.test_giant_eps_release import _complete_model
from tests.test_production_model import _write_json_and_refresh_checksum

# These publish datasets, which needs the release email key.
pytestmark = pytest.mark.tooling


def test_directory_hash_preserves_existing_fingerprint(tmp_path: Path) -> None:
    nested = tmp_path / "b"
    nested.mkdir()
    first, second = tmp_path / "a", nested / "c"
    first.write_bytes(b"ab")
    second.write_bytes(b"d")
    size, modified, digest = hash_directory(tmp_path)
    assert size == 3
    assert modified == max(path.stat().st_mtime_ns for path in (tmp_path, first, second))
    assert digest == "9ec7c351239bf4edb776592d810563cc3b35fff2e2454acb38f174b16431b005"
    second.rename(nested / "renamed")
    assert hash_directory(tmp_path)[2] != digest


def test_fit_pool_predicts_only_non_queries_and_rejects_stale_assignments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = build_stage0_world(tmp_path)
    block = "a ross"
    output = tmp_path / "output"
    calls: dict[str, list[str]] = {}
    model = _complete_model(tmp_path, name_counts_index_root=world.name_counts)
    clusterer_config = json.loads((model / "clusterer.json").read_text(encoding="utf-8"))
    close_pair = {"close_pair_bonus": 8.0, "close_pair_distance": 0.05}
    clusterer_config["cluster_model"].update(eps=0.6, **close_pair)
    _write_json_and_refresh_checksum(model, "clusterer.json", clusterer_config)

    def predict(self: Clusterer, blocks: dict[str, list[str]], hidden: ArrowDataset, *, batching_threshold: int):
        assert self.incremental_linker_artifact is not None
        assert batching_threshold == 2
        calls.update(blocks)
        with hidden.use() as lease, lease.open_file("signatures") as source:
            table = pa.ipc.open_file(pa.PythonFile(source)).read_all()
            if "author_orcid" in table.column_names:
                assert table["author_orcid"].null_count == len(table)
        return {"fixture": next(iter(blocks.values()))}, None

    monkeypatch.setattr(Clusterer, "predict_from_arrow", predict)
    args = (world.ledger, world.inputs.keys(), output, model)
    settings = {"queries_per_block": 1, "batching_threshold": 2}
    counts = build_linker_inputs.build_linker_inputs(*args, **settings)
    binding = json.loads((output / "inputs_binding.json").read_text(encoding="utf-8"))
    assert binding["pairwise_bundle_binding_digest"] == canonical_json_digest(pairwise_bundle_binding(model))
    assert binding["name_counts_index_sha256"] == world.ledger.evidence.name_counts_index_sha256
    assert binding["distance_policy_version"] == DISTANCE_POLICY_VERSION
    assert binding["feature_contract_version"] == PAIRWISE_FEATURE_CONTRACT_VERSION
    assert binding["seeding_eps"] == 0.6
    assert binding["seeding_close_pair"] == close_pair
    assert binding["seeding_batching_threshold"] == 2
    assert (
        binding["use_default_constraints_as_supervision"] == clusterer_config["use_default_constraints_as_supervision"]
    )
    assert binding["s2and_version"] == __version__
    inputs = output / "inputs.json"
    entry = json.loads(inputs.read_text(encoding="utf-8"))[block]
    queries = set(json.loads((output / entry["queries"]).read_text(encoding="utf-8")))
    assert len(queries) == 1
    assert calls == {
        key: sorted(
            set(world.ledger.for_block(key).rows)
            - set(json.loads((output / key.replace(" ", "_") / "queries.json").read_text()))
        )
        for key in world.inputs
    }
    partition = output / entry["seeds"]
    rows = pd.read_parquet(partition)
    assert list(partition.parent.glob("*.parquet")) == [partition]
    calls.clear()
    assert build_linker_inputs.build_linker_inputs(*args, **settings) == counts
    assert not calls

    output_pairs = tmp_path / "pairs.csv"
    mine_pairs(
        world.roles_path,
        read_fit_pool_inputs(world.ledger, inputs),
        output_pairs,
        identity_evidence=world.evidence_path,
    )
    pairs = pd.read_csv(output_pairs)
    assert not pairs.empty
    assert queries.isdisjoint(set(pairs["signature_id_1"]) | set(pairs["signature_id_2"]))

    pd.concat([rows, pd.DataFrame({"signature_id": sorted(queries), "component_key": "fixture"})]).to_parquet(partition)
    receipt_path = partition.with_name("manifest.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["files"][partition.name] = sha256_file(partition)
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="Query signatures in assignments.*Rebuild linker inputs"):
        build_linker_inputs.build_linker_inputs(*args, **settings)
