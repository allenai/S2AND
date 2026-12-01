# Corrected research snapshot

This page covers the release snapshot (`scripts/release/`) and pairwise input commands (`scripts/pairwise/`).
The intake scripts are listed in the [script catalog](../README.md).

Use the final output of all accepted additions and corrections as the master dataset.
The next correction cycle starts from that output.
Old review archives and pre-correction records are not required inputs.
Keep full paper text, current labels, uncertainty masks, vectors, and exact identities in the master.
Keep model outputs outside the immutable dataset root.

## Package the current inputs

Reuse accepted augmentation when source identities and omission policy remain valid.
Release `1.3` excludes patent data.
Pairwise inputs contain eight sources: seven non-patent benchmarks and the existing non-patent augmented dataset.
Incremental inputs contain the 13 inherited non-patent datasets.
Release 1.3 used the maintainers' `s2and_ca_mainline_20261017` snapshot.
The snapshot passes relocation checks.

```powershell
uv run --no-sync python scripts/release/package_corrected_datasets.py `
  --corrected-source-root <final-corrected-master> `
  --pairwise-inputs-root <prepared-pairwise-package> `
  --public-data-root <prepared-public-root> `
  --linker-source-bundle <accepted-incremental-root> `
  --corrected-replay-root <current-replay-raw-root> `
  --corrected-replay-embeddings-root <current-replay-vector-root> `
  --name-counts-index <common-name-counts-index> `
  --precision-f1-tolerance 0.001 `
  --output-root <new-combined-snapshot>
```

The producer copies complete corrected sources and exact fit/evaluation inputs.
Supply both replay options to preserve accepted raw replay records and vectors in a complete snapshot.
It writes `pairwise/inputs.json` and an internal `pairwise/model_plan.json` with relative paths.
Publish and train from the bundles that `write_release_bundles.py` writes from this snapshot.
See [release bundles](../release/README.md#release-bundles).
It includes fit/evaluation Arrow projections, benchmark projections, and the complete incremental source dataset.
All projections reference one physical count index at the snapshot root.
It validates hashes, boundaries, source identities, and native loaders.
A changed package requires a new output path.

The default grid for the clustering threshold (`EPS`) spans `0.00` to `1.00` in steps of `0.01`.
Both default minimum F1 floors equal zero.
Set `--eps-grid`, `--minimum-dataset-f1`, and `--minimum-signature-weighted-f1` for a different declared policy.
These options do not authorize a model fit.

Move a small real package to another directory before the full publication package.
Verify the model plan and native Arrow datasets from the new directory.
Verify incremental labels, membership tables, and split assignments there.
The package does not use directory junctions or external support paths.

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
The production trainer splits the remaining development blocks again.
Seed 12455678 controls pair samples.
Preserve exact populations and pair lists because source order also affects selection.
A block split does not guarantee whole-paper independence.

Add `--model-exclusions <reserved-scope.json>` for fresh incremental dev and test populations.
The producer reserves declared blocks, authors, and query papers from model development inputs.
It preserves the exact outer test population.

Place accepted or freshly finalized augmentation at `<prepared-root>/augmented`. Gate the prepared records into
a fresh root. The gate keeps each surviving signature in its original block and split. It checks augmented variants
against their original paper IDs and writes `population_corrections.json` when development membership changes.

```powershell
uv run --no-sync python -m scripts.intake.gate_prepared_benchmarks `
  --prepared-root <prepared-root> `
  --allowed-papers <s2ag-paper-list> `
  --abstract-allowed-papers <abstract-sharing-list> `
  --output-root <gated-root>
```

Stage the shared index at `<gated-root>/name_counts_global/name_counts_index`, then convert the gated populations
and benchmark projection. Use the same index for every conversion.

```powershell
$gated = '<gated-root>'
$index = "$gated/name_counts_global/name_counts_index"
$projections = @{
  release = 'populations/model_source'
  evaluation = 'populations/evaluation_source'
  benchmarks = 'benchmark_source'
}
foreach ($target in $projections.Keys) {
  uv run --no-sync python -m scripts.intake.convert_to_arrow benchmark `
    --source-root "$gated/$($projections[$target])" --output-root "$gated/arrow/$target" `
    --datasets $benchmarks --name-counts-index-root $index --n-jobs 1
}
foreach ($target in @('release', 'evaluation')) {
  uv run --no-sync python -m scripts.intake.convert_to_arrow benchmark `
    --source-root $gated --output-root "$gated/arrow/$target" `
    --datasets augmented --name-counts-index-root $index --n-jobs 1
}
uv run --no-sync python -m scripts.pairwise.package_pairwise_inputs `
  --prepared-root $gated --output-root <prepared-pairwise-package> --release-version <release-version>
```

For [snapshot packaging](#package-the-current-inputs), pass `$gated/benchmark_source` as `--corrected-source-root`
and `$gated/arrow/benchmarks` as `--public-data-root`. The bundle writer publishes the optional corrections file
beside `pairwise/model_plan.json`. Verify its original fingerprints against the released model's
`reproducibility/pairwise_training_summary.json` as part of [Stage 0](../../docs/release.md#stage-0-choose-the-input-snapshot).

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
`package_pairwise_inputs.py` packages the exact fit/evaluation populations before the combined snapshot step.
Use `linker_source_bundle.py` only when the accepted support or replay Arrow roots change.
A query whose ORCID occurs once is `unlabeled_singleton_orcid` until review establishes its labels.
The linker drops those unlabeled rows. For each dataset in each label table, source preflight
requires at least 10% of marked `negative_singleton_orcid` views to have a positive candidate
after filtering when ten or more views are marked. Remove split assignments for excluded queries.

Preflight uses the trainer's rules to resolve calibration and test assignments to eligible rows with
matching `base_group_id` values. Calibration groups can resolve from the calibration source, and each
assigned eval table must still contribute eligible calibration rows. Test groups resolve from their
assigned eval tables.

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
