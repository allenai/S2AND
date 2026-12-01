# Corrected research snapshot

This page covers the release snapshot (`scripts/release/`) and pairwise input commands (`scripts/pairwise/`).
The intake scripts are listed in the [script catalog](../README.md).

Use the final output of all accepted additions and corrections as the master dataset.
The next correction cycle starts from that output.
Old review archives and pre-correction records are not required inputs.
Keep full paper text, current labels, uncertainty masks, vectors, and exact identities in the master.
Keep model outputs outside the immutable dataset root.

## Package the current inputs

Write the pairwise model plan directly in the work root after gating and converting the benchmark records.
The plan uses relative paths to the Arrow data and split sidecars. Every Arrow dataset references
the shared `name_counts_index/` in the work root. See [the preparation commands](#prepare-the-next-data-update).

## Prepare the next data update

Copy the previous `corrected_sources` into a fresh work directory.
Apply new record and label corrections there.
Preserve raw name parts; the runtime owns canonical normalization.
A second normalization pass can change compound first names.
Preserve record order and exact split identities unless the new release deliberately replaces them.

Check every benchmark against this release's S2AG and abstract-sharing lists, even when its records did
not change, because papers leave S2AG between releases. Use the lists that request intake uses.
Prepare from the ungated corrected records. The split is a seeded draw over blocks, and filtering before the draw
moves surviving blocks between splits. Withholding 2% of `qian` papers before preparation moved 253 of 600 blocks
and kept 7 of 60 external test blocks.

```powershell
$benchmarks = @('aminer', 'arnetminer', 'inspire', 'kisti', 'pubmed', 'qian', 'zbmath')
uv run --no-sync --with ijson --with orjson python scripts/pairwise/prepare_pairwise_inputs.py benchmarks `
  --source-root <corrected-source-root> `
  --fixed-pair-root <current-fixed-pair-root> `
  --output <prepared-root> `
  --datasets $benchmarks `
  --seed 1111 --pair-seed 12455678 --n-jobs 1
```

The optional correction receipt and correction root apply only when a separate new correction overlay exists.
The producer does not require `<dataset>_added_signatures.json`.
It preserves that sidecar when supplied.
Current cluster labels and uncertainty masks remain authoritative.
Unknown signatures remain available for inference but do not supply supervised labels.

Seed 1111 reserves the declared outer test blocks.
Benchmark preparation also assigns the remaining development blocks to train, validation, and unused test folds.
Seed 12455678 controls pair samples.
Preserve exact populations and pair lists because source order also affects selection.
A block split does not guarantee whole-paper independence.

Add `--model-exclusions <reserved-scope.json>` for fresh incremental dev and test populations.
The producer reserves declared blocks, authors, and query papers from model development inputs.
It preserves the exact outer test population.

Place accepted or freshly finalized augmentation at `<prepared-root>/augmented`. Gate the prepared records into
a fresh root. The gate keeps each surviving signature in its original block and fold. It checks augmented variants
against their original paper IDs and records the paper and abstract allowlist digests in `permissions.json`.
The gate writes `population_corrections.json` when development membership changes.

```powershell
uv run --no-sync python -m scripts.intake.gate_prepared_benchmarks `
  --prepared-root <prepared-root> `
  --allowed-papers <s2ag-paper-list> `
  --abstract-allowed-papers <abstract-sharing-list> `
  --output-root <gated-root>
```

Stage the shared index at `<gated-root>/name_counts_index`. Convert each gated benchmark once and convert
augmentation if present. The plan binds those Arrow datasets and the `dev_splits/`, `heldout/`, and `excluded/`
sidecars used by training, validation, and outer-test evaluation.

```powershell
$gated = '<gated-root>'
$index = "$gated/name_counts_index"
uv run --no-sync python -m scripts.intake.convert_to_arrow benchmark `
  --source-root "$gated/benchmark_source" --output-root "$gated/benchmarks" `
  --datasets $benchmarks --name-counts-index-root $index --n-jobs 1
if (Test-Path "$gated/augmented") {
  uv run --no-sync python -m scripts.intake.convert_to_arrow benchmark `
    --source-root $gated --output-root "$gated/pairwise" `
    --datasets augmented --name-counts-index-root $index --n-jobs 1
}
uv run --no-sync python -m scripts.pairwise.prepare_pairwise_inputs plan `
  --work-root $gated --release-version <release-version>
```

The `plan` command writes `pairwise/model_plan.json` and copies permission and population metadata beside it.
By default the clustering threshold (`EPS`) grid spans `0.00` to `1.00` in steps of `0.01`.
Both minimum F1 floors default to zero. The precision F1 tolerance defaults to `0.001`.
Set `--eps-grid`, `--minimum-dataset-f1`, `--minimum-signature-weighted-f1`, or `--precision-f1-tolerance`
to declare a different policy.

## Regenerate augmentation only when required

Use the accepted augmented records unchanged when their inputs and policy remain valid.
A source correction or new augmentation policy can require new derived records and pair labels.
Generate omission variants from the current corrected records:

```powershell
uv run --no-sync --with ijson --with orjson python scripts/pairwise/prepare_pairwise_inputs.py augmentation `
  --prepared-root <prepared-root> --output <prepared-root>/augmented `
  --datasets <declared-dataset-names> `
  --seed 1111 --pair-seed 12455678 --n-jobs 1
```

`--legacy-root` is optional and supplies existing translation caches.
It is not a required historical source dataset.
Reuse a translation only when its original source title equals the current source title.
Do not request new translations as part of this process.

The bounded defaults use 100,000 train candidates and 10,000 evaluation candidates per dataset.
The six omission probabilities equal `0.5`.
The source identities use `<dataset>___<signature_id>`.
Training pairs must satisfy the actual source training membership rules.
Evaluation pairs must remain outside the declared development population.

## Embedding updates

Reuse SPECTER2 vectors when their input text remains unchanged.
Encode changed informative text and informative text without a source vector.
Keep absent vectors for blank text.
Use the declared local encoder model, adapter, tokenizer, pooling, and truncation configuration.

```powershell
uv run --no-sync --with ijson --with orjson python scripts/pairwise/prepare_pairwise_inputs.py finalize `
  --root <prepared-root>/augmented --prepared-root <prepared-root> `
  --datasets <declared-dataset-names> `
  --encode --models-root <local-pinned-model-root> --device cuda --batch-size 16 --n-jobs 1
```

The encoder dependencies load only with `--encode`.
Use the environment that contains Torch and the required adapters.
Set `TOKENIZERS_PARALLELISM=false` before that process starts.
Do not describe runtime Arrow tables as a replacement for the full corrected paper text.
The seven current giant replay sources contain abstract presence instead of full abstracts.
Preserve their available records and cached vectors.
A new abstract-based encoding for those giants requires another source of full abstract text.

## Incremental data updates

Create initial-only rows from query and paper copies. Keep full names in original master records and profiles.
Follow the [incremental task guide](../../docs/data.md#incremental-tasks) for labels and the [data update rules](../../docs/data.md#update-rules) for rebuilds.
Follow [Stage 5](../../docs/release.md#stage-5-fit-evaluate-and-approve) for linker splits and evaluation.

## Arrow projections and publication

Use `scripts/intake/convert_to_arrow.py` for changed record/vector projections.
It stores raw source text and obfuscates only emails.
Build tables and batch indexes together.
Carry current cluster labels and uncertainty masks into the prepared projections.
`prepare_pairwise_inputs.py plan` binds the exact fit and evaluation populations to the converted benchmarks.
Use `build_linker_inputs.py` and `build_linker_task_tables.py` to freeze seed memberships and
candidate windows against the calibrated pairwise model and block-role assignments.

The snapshot uses Arrow IPC, Parquet, JSON, and CSV according to the current contracts.
It is not an all-IPC dataset.
Precomputed features are derived caches and do not replace the corrected master.

Publish the `inference`, `dataset`, and `source` bundles that `write_release_bundles.py` writes.
Do not publish the snapshot itself.
Verify one local root that combines `inference` and `dataset`.

See [the production commands](../release/README.md) for the model fit and EPS calibration.
See [the release process](../../docs/release.md) for acceptance and publication.

## Re-attach corpus manual labels

```bash
uv run --offline --no-sync python -m scripts.intake.attach_manual_labels \
  --mention-anchors reusable/mention_anchors.parquet \
  --pair-labels reusable/pair_labels_corpus.parquet \
  --cluster-changes reusable/cluster_changes_corpus.parquet \
  --snapshot stage-zero/snapshot --identity-evidence stage-zero/evidence/manifest.json \
  --output-dir stage-zero/manual-labels
```

The importer checks the snapshot against the identity evidence. It checks the same paper and author position first,
then looks for a unique compatible author on that paper. Compatibility uses the canonical surname and given-name
initial in either name order. An author listed without a snapshot signature can prevent a shift.

Both output Parquet files keep the corpus fields and record a `status` for every input row. Use `attached` to select
usable rows whose full set of mentions resolved without collisions. Only these rows have `snapshot_signature_id_a`
and `snapshot_signature_id_b`, or `snapshot_member_signature_ids` for a cluster change. A row is `shifted` if any
resolved mention moved. Ambiguity takes precedence when a row has both ambiguous and missing mentions.
`report.json` counts match statuses and attachments by source. `manifest.json` binds the outputs to their inputs.
Apply frozen role eligibility and the intended use's judge agreement rules before using the attachments.
