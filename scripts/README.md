# Scripts

Find runnable entry points under `scripts/`.
Follow the [release process](../docs/release.md) for production runs.

## Quick reference

### Production artifacts

| Script | What it does |
|---|---|
| `pairwise/train_pairwise.py` | [Search each head by validation AUC](../docs/release.md#fresh-15-search) or refit fixed parameters and write the pairwise bundle |
| `pairwise/prepare_pairwise_inputs.py` | Prepare corrected benchmark splits (`benchmarks`), generate omission variants (`augmentation`), attach vectors and verify populations (`finalize`), and bind gated Arrow inputs and splits (`plan`) |
| `release/write_release_bundles.py` | Verify the final decision for 1.5 and stage the public `inference` and `dataset` bundles |
| `linker/train_linker_and_finalize.py` | Fit the ranker from frozen tasks, finalize a complete bundle, and record its provenance |
| `pairwise/release_pairwise.py` | Validate and stamp specified linkage settings (`calibrate-eps`) and run outer-test evaluation (`evaluate-heldout`) |
| `release/rebind_name_counts_index.py` | Bind a copy of a complete model to a rebuilt `name_counts_index/` without refitting |
| `intake/build_identity_evidence.py` | Join and audit Gold ORCID labels against a frozen Arrow snapshot |
| `intake/assign_block_roles.py` | Deterministically partition production blocks into 1.5 training, tuning, and test pools, and count the identities that span roles (the ledger excludes them from fitting and scoring) |
| `intake/gate_public_snapshot.py` | Filter one dataset by S2AG paper availability and abstract rights, and scrub emails |
| `intake/gate_prepared_benchmarks.py` | Gate prepared benchmark splits and augmentation, and write `population_corrections.json` for changed development populations |
| `judging/draw.py` | Draw cutoff questions or paired linker decisions from frozen replays |
| `judging/study.py` | [Build blind packets, freeze votes, check controls and score each release study](../docs/judged_bank.md) |
| `judging/archive.py` | After the development draw, check historical bank and Pilot-100 cases for recurring failures |
| `intake/generate_canonical_name_tuples.py` | Deterministically generate the canonical tuple text file from the reviewed source artifact |
| `intake/counts/generate_author_counts_from_athena.py` | Export author-table name counts from Athena and build an immutable native `name_counts_index/` (AI2 staff only); see [count producers](intake/counts/README.md) |
| `intake/counts/generate_name_counts_from_parquet.py` | Build a canonical binary `name_counts_index/` from reviewed weighted raw-name Parquet files. Invoke with `python -m`. |
| `intake/counts/generate_orcid_name_prefix_counts.py` | Convert one reviewed, guardrailed CSV export into canonical ORCID prefix-count JSON bound to the packaged tuple artifact; invoke with `python -m` |

### 1.5 training data

The [release runbook](../docs/release.md) gives the order and commands.

| Script | What it does |
|---|---|
| `intake/refresh_data.py` | [Refresh or verify the private data home](intake/README.md#refresh-the-private-data-home) using one production export and one S2AG permission check |
| `intake/prepare_release_export.py` | [Build the paper ID list and receipt](intake/README.md#prepare-a-private-export) for an owner-confirmed local export |
| `intake/requests_to_datasets.py` | Convert production Arrow request bundles into a training snapshot |
| `intake/build_freeze_input.py` | Build the role allocator input from exported signature evidence and source strata |
| `intake/attach_manual_labels.py` | Re-attach corpus-keyed manual labels to a verified request snapshot |
| `intake/build_v14_training_inventory.py` | Build the 1.4 training inventory from private, corpus-keyed ORCID labels |
| `intake/check_v14_training_overlap.py` | Check the sealed test role against the 1.4 training signature inventory |
| `linker/build_linker_inputs.py` | Build fitting queries and seed memberships for `fit_pool` |
| `linker/build_linker_task_tables.py` | Freeze top-25 fitting windows and ordered seeds |

Linker fitting can load the calibrated pairwise heads from either a pairwise-only
or a complete model bundle. The linker task manifest records the pairwise binding
digest, feature contract and distance policy versions, and name-counts index
digest. The seeding package version, EPS, close-pair settings when enabled,
batching threshold, and supervision setting record how the seeds were produced.

The task directory contains only fitting data. The private linker input directory
keeps each block's input receipt. A public `fit_pool` projection omits
the query lists. Keep each block's seed Parquet path and digest in the projected
manifest, and preserve its row order when copying it.

### Tutorials

| Script | What it does |
|---|---|
| `tutorial_for_predicting_with_the_prod_model.py` | Predict clusters for every block of one Arrow or JSON dataset with a complete production model, or link one block's newer signatures to profiles seeded from its older labeled signatures; prints a summary and can write the clusters to JSON |

The script needs the `inference` bundle and an Arrow dataset, such as a benchmark from the `dataset` bundle.
Use [the data guide](../docs/data.md) to download them.

### Dataset creation & preprocessing

| Script | What it does |
|---|---|
| `intake/convert_to_arrow.py` | Convert service JSON, benchmarks, and linker replay inputs into bounded Arrow runtime artifacts with current raw-planner batch indexes; validate name counts/datasets and write checksum-bound collection manifests |
| `release/verification/analyze_giant_block_subblocking.py` | Sweep subblocking thresholds on a giant Arrow block and write preservation metrics, plots, and tables. Runs the native subblocker that `Clusterer.predict_from_arrow` uses, with the packaged ORCID prefix counts. |

### Evaluation and verification

| Script | What it does |
|---|---|
| `eps/evaluate_clustering.py` | [Recover the control recipe and compare paired refits](../docs/eps_calibration.md#compare-frozen-fits). [Select EPS by pooled author unhappiness](../docs/eps_calibration.md#select-one-global-eps). |
| `eps/sweep_eps_on_linking_gold.py` | Run a single calibration block or bounded smoke with hidden ORCIDs and reusable native distances |
| `eps/apply_reviewed_eps.py` | Apply a cutoff study provisionally, then stamp the calibrated EPS after the frame stabilizes |
| `linker/replay.py` | [Capture production decisions and assignments](../docs/release.md#replay-both-arms) for cutoff calibration or paired evaluation |
| `eps/compare_assignments.py` | Compare partitions, flag joins and splits, draw the development sample and check [upgrade inference time](../docs/v15_training_design.md#measure-upgrade-inference-time) |
| `release/decision.py` | Combine the [acceptance card](../docs/release.md#acceptance-card), studies, case reviews and any [owner decision](../docs/release.md#accept-a-tradeoff) into a private decision |
| `release/verification/validate_local_arrow_release.py` | Verify a merged release locally, including dataset checksums, Arrow datasets, the shared index, and model and linker bindings |
| `release/verification/verify_production_model_distributions.py` | Require the canonical tuple/ORCID assets and license notices in each wheel/sdist, and reject packaged default/model paths and undeclared `s2and/data` files |
| `release/verification/smoke_installed_incremental_arrow.py` | Run the installed-wheel synthetic smoke or check the accepted 1.5 bundle before upload |
| `release/verification/profile_promoted_incremental_arrow.py` | Produce the release performance report from a bounded promoted incremental Arrow workload |
| `release/verification/smoke_installed_rust_api.py` | Check that the installed `s2and._s2and_rust` extension exposes the expected API |

### CI & release

| Script | What it does |
|---|---|
| `dev/run_ci_locally.py` | Shared hosted/local CI policy. With no argument it runs both jobs; pass `lint` or `typecheck-and-test` to run one job. |
| `dev/sync_version.py` | Sync `VERSION` into Python/Rust manifests and lockfiles |
| `dev/run_bounded.py` | Run one long model job with RAM, deadline, `--threads`, `--min-free-gib`, and expected-output limits and durable run records; see [bounded model runs](../docs/development.md#bounded-model-runs) |
| `dev/sync_feature_schema.py` | Regenerate the Rust feature-column constants from `s2and/feature_schema.py`; CI runs it with `--check` |

### Shared helpers (`common/`)

Code that several stages import. Put new shared helpers here rather than importing another stage's private helpers.

| Module | What it holds |
|---|---|
| `common/arrow_conversion_helpers.py` | Convert `ANDData`-like inputs directly to Arrow |
| `common/arrow_roots.py` | Read Arrow collection roots, resolve their manifest paths, and write root manifests |
| `common/block_roles.py` | Read frozen block roles and their identity coverage |
| `common/bundle_hashes.py` | Bind fitting inputs and identify the shipped 1.4 reference |
| `common/distance_policy.py` | `DISTANCE_POLICY_VERSION`, which EPS curves and linker task tables record |
| `common/email_redaction.py` | Hash and scrub emails, and scan trees for plaintext emails |
| `common/identity_ledger.py` | Apply the eligibility and scoring rules to verified signature evidence |
| `common/orcid_free_arrow.py` | Mask ORCIDs and preserve request order for production replays |
| `common/linker_seeds.py` | Read frozen pre-attachment seed membership |
| `common/stage0_invariants.py` | Check invariants shared by stage-0 producers and consumers |
| `common/orcid_references.py` | The reviewed ORCID exclusion list and its digest |
| `common/release_evidence.py` | Check that replays share the frozen requests and prior decisions cover the same model and roles |
| `common/release_root_checks.py` | `validate_release_root`, the local Arrow release-root check; `release/verification/validate_local_arrow_release.py` is its command line |
| `common/plan_datasets.py` | Load model-plan datasets from the published Arrow data |
| `common/unknown_signatures.py` | Read and validate unknown-signature lists beside source labels |
