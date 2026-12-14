# S2AND code map

## Production Arrow requests

| Step | Start here |
| --- | --- |
| Open and validate the Arrow inputs | [`arrow_inputs.py`](../s2and/arrow_inputs.py) |
| Load and validate the model bundle | [`production_model.py`](../s2and/production_model.py) |
| Check the request's name-count index against the bundle | [`incremental_linking/policy.py`](../s2and/incremental_linking/policy.py) (`require_arrow_name_counts_index_for_clusterer`) |
| Bulk · Split oversized blocks | [`subblocking.py`](../s2and/subblocking.py) |
| Bulk · Score pairs and cluster by average linkage | [`model/distances.py`](../s2and/model/distances.py) |
| Classic · Predict from Arrow-backed `ANDData` | [`model/classic.py`](../s2and/model/classic.py) hands generated-distance requests to [`model/bulk.py`](../s2and/model/bulk.py), which returns singleton clusters in input block order. See [classic prediction behavior](production_inference.md#explicit-execution-routes). |
| Bulk · Apply enabled cluster corrections inside each block | [`corrections/block_corrections.py`](../s2and/corrections/block_corrections.py) |
| Bulk · Reunite no-middle-name pieces across subblocks | [`model/bulk.py`](../s2and/model/bulk.py) (`_reunite_no_middle_dead_ends`) |
| Bulk · Attach initial-only groups | [`model/bulk.py`](../s2and/model/bulk.py) |
| Bulk · Join clusters across subblocks by ORCID | [`corrections/orcid_join.py`](../s2and/corrections/orcid_join.py) |
| Incremental · Set up required seed memberships and disallows | [`model/incremental.py`](../s2and/model/incremental.py) (`Clusterer.predict_incremental_from_arrow`), [`corrections/seed_merging.py`](../s2and/corrections/seed_merging.py), then [`incremental_linking/production.py`](../s2and/incremental_linking/production.py) |
| Incremental · Retrieve candidate seed profiles | [`raw_candidate_planner.rs`](../s2and_rust/src/raw_candidate_planner.rs) |
| Incremental · Score candidates and validate constraints | [`incremental_linking/runtime.py`](../s2and/incremental_linking/runtime.py) |
| Incremental · Rank candidates and decide link or abstain | [`linker_decision.rs`](../s2and_rust/src/linker_decision.rs), with gate features in [`incremental_linking/logistic_gate.py`](../s2and/incremental_linking/logistic_gate.py) |
| Incremental · Complete the result, including residual clustering | [`incremental_linking/completion.py`](../s2and/incremental_linking/completion.py) |

Offline evaluation and judging share the production ranking. See the ranking, exclusion, and
gate arithmetic rules in [Production inference](production_inference.md).

## Training pipeline

| Stage | Scripts | Output |
| --- | --- | --- |
| Intake | [`gate_prepared_benchmarks.py`](../scripts/intake/gate_prepared_benchmarks.py), [`convert_to_arrow.py`](../scripts/intake/convert_to_arrow.py), [`build_identity_evidence.py`](../scripts/intake/build_identity_evidence.py), [`assign_block_roles.py`](../scripts/intake/assign_block_roles.py) | Arrow datasets, verified identity evidence, and frozen block roles |
| Pairwise | [`prepare_pairwise_inputs.py`](../scripts/pairwise/prepare_pairwise_inputs.py), [`train_pairwise.py`](../scripts/pairwise/train_pairwise.py), [`release_pairwise.py`](../scripts/pairwise/release_pairwise.py) | Gated model plan, independently selected boosters and linkage settings for training. `evaluate-heldout` scores the frozen outer test after review. |
| Linker | [`build_linker_inputs.py`](../scripts/linker/build_linker_inputs.py), [`build_linker_task_tables.py`](../scripts/linker/build_linker_task_tables.py), [`train_linker_and_finalize.py`](../scripts/linker/train_linker_and_finalize.py) | Frozen fitting windows and a complete model with provisional gates |
| Calibration | [`evaluate_clustering.py`](../scripts/eps/evaluate_clustering.py), [`sweep_eps_on_linking_gold.py`](../scripts/eps/sweep_eps_on_linking_gold.py), [`apply_reviewed_eps.py`](../scripts/eps/apply_reviewed_eps.py) | Production sweeps, pooled author unhappiness and selected EPS after cutoff review |
| Production replay | [`replay.py`](../scripts/linker/replay.py), [`decision_capture.py`](../scripts/judging/decision_capture.py) | Identical masked requests for both arms, full assignments and linker decisions |
| Blind judgments | [`draw.py`](../scripts/judging/draw.py), [`study.py`](../scripts/judging/study.py), [`scoring.py`](../scripts/judging/scoring.py) | Cutoff calibration, development diagnostics and sealed linker comparison |
| Release review | [`compare_assignments.py`](../scripts/eps/compare_assignments.py), [`changes.py`](../scripts/eps/changes.py), [`archive.py`](../scripts/judging/archive.py), [`decision.py`](../scripts/release/decision.py) | Acceptance card, join and split audits, historical cases on development and one private decision per role |
| Publication | [`write_release_bundles.py`](../scripts/release/write_release_bundles.py) | Verified `inference` and `dataset` bundles |

## Where is it?

| Looking for | Start here |
| --- | --- |
| Training data and local assets | [`s2and/data.py`](../s2and/data.py) holds `ANDData`. [`s2and/data/`](../s2and/data/) holds assets and downloaded bundles. |
| Arrow table schema | [`arrow_schema_contract.json`](../s2and/arrow_schema_contract.json) |
| Batch index readers and writers | [`arrow_tables.py`](../s2and/arrow_tables.py) |
| Bundle manifest writing | [`production_bundle.py`](../s2and/production_bundle.py) |
| Bundle manifest validation on load | [`production_model.py`](../s2and/production_model.py) (`_validate_manifest`) |
| Ordered pairwise feature columns | [`feature_schema.py`](../s2and/feature_schema.py) |
| Native pairwise feature calculations | [`features.rs`](../s2and_rust/src/features.rs) |
| Native LightGBM scoring | [`lightgbm_booster.rs`](../s2and_rust/src/lightgbm_booster.rs) |
| Pair constraints | [`constraints.rs`](../s2and_rust/src/constraints.rs) |
| Canonical name and surname rules | [`text_compat.rs`](../s2and_rust/src/text_compat.rs) and [`constraints.rs`](../s2and_rust/src/constraints.rs), exposed as `s2and.text` |
| Name-count index and producers | [`name_counts_index.py`](../s2and/name_counts_index.py), [intake count commands](../scripts/intake/counts/README.md) |
| Name-conflict repair | [`corrections/name_conflict_repair.py`](../s2and/corrections/name_conflict_repair.py) |
| Retained seed memberships | [`corrections/seed_merging.py`](../s2and/corrections/seed_merging.py) |
| Linker ranker fitting and cutoff gate | [`fit.py`](../s2and/incremental_linking_training/fit.py) runs it, using [`ranker.py`](../s2and/incremental_linking_training/ranker.py), [`gate.py`](../s2and/incremental_linking_training/gate.py) (`cutoff_gate_config`) and [`evaluate.py`](../s2and/incremental_linking_training/evaluate.py) |
| Thread and memory budgets | [`thread_config.py`](../s2and/thread_config.py), [`memory_budget.py`](../s2and/memory_budget.py) |
| Local and hosted CI policy | [`run_ci_locally.py`](../scripts/dev/run_ci_locally.py) |

## Public entry points

The service imports `ArrowDataset` from `s2and.arrow_inputs`, `validate_arrow_schema` and `validate_arrow_file_schema` from `s2and.arrow_schema`, `read_cluster_seeds_arrow`, `read_cluster_seed_disallows_arrow`, and `write_raw_arrow_batch_lookup_indexes` from `s2and.incremental_linking.feature_block`, `load_production_model` from `s2and.production_model`, and `Clusterer` from `s2and.model`.
Use `ArrowDataset.open` for published inputs, `ArrowDataset.open_trusted` for trusted caller-owned inputs, and `Clusterer.predict_from_arrow` or `Clusterer.predict_incremental_from_arrow` to predict.
The [inference guide](production_inference.md) and [training guide](training.md) describe the public Python API.
The [Arrow specification](rust/arrow_dataset_spec.md) defines the wire formats, and the [script catalog](../scripts/README.md) maps published commands to their current paths.
