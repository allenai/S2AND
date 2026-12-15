# Release intake

Use these benchmark intake commands in [Stage 1](../../docs/release.md#stage-1-prepare).
The intake scripts are listed in the [script catalog](../README.md).

Use the final output of all accepted additions and corrections as the master dataset.
The next correction cycle starts from that output.
Old review archives and pre-correction records are not required inputs.
Keep full paper text, current labels, uncertainty masks, vectors, and exact identities in the master.
Keep model outputs outside the immutable dataset root.

## Refresh the private data home

From the checkout, set `S2AND_DATA_HOME` to the private root or pass `--root`. The Windows
default is `D:/local-unsynced/s2and-data`. Start at `current.json`. Its SHA-256 pins
`snapshots/<generation>/catalog.json`, which lists the immutable files and label digests.
Keep this whole tree private.

```powershell
uv run --no-sync python -m scripts.intake.refresh_data --data-only
```

That command finds the latest complete export at the configured S3 prefix, checks the
production model, window and checksums, and applies **one** S2AG paper and abstract policy
to both benchmarks and full requests. It checks the timestamp schema and prepares gated
inputs without assigning roles, interpreting Gold outcomes or issuing a training plan.
It updates the private case index even while development pins conflict with the source split.
For local testing,
`--source` takes the **parent** of the dated export directories.

- `--status` reads the pinned catalog offline. `--verify` also hashes the snapshot and active
  labels and checks permission bindings for gated inputs. `--inspect` lists the selected
  receipt and pin conflicts without downloading the datasets.
- After reconciling the pins, run the same command **without** `--data-only` to build
  `gated_intake`. It applies reviewed exclusions, [freezes roles](../../docs/v15_training_design.md#freeze-block-roles),
  checks production seeds and dated arrivals, and rebuilds the private development case index.
  Before allocating independent tests, review the exposure inventory, reserve promotion blocks
  and pin the reviewed history digest. Never move a holdout to development to satisfy a pin.
- Both modes write `private/gathering/coverage.md`, `coverage.json` and `case-links.parquet`.
  This view includes unassigned development blocks and previously examined names missing
  from Gold. It excludes protected names, promotion blocks and source holdouts. It matches
  the original paper, byline position and name, allowing only unambiguous shifts. Keys
  combine source and reference so an old signature ID can mean different things in two studies.
  The index carries no answers or eligibility grants. Size and surname-origin counts measure
  coverage of the available requests. An old sampling probability applies to its original draw.
- A frozen intake also writes `private/coverage.md`, `private/coverage.json` and
  `private/case-links.parquet` for role-eligible development cases. For release decisions,
  consult historical judgments only after the fresh development draw. Keep groups and
  displayed subsets intact and replay links on current profiles.
  Different ORCIDs are provisional evidence. Independently check consequential disagreements
  and controls. An absent ORCID supplies no negative.
- Both case indexes skip `study=anchor_v1` rows and count them as `anchor_benchmark`.
  Anchor-mention benchmark answers never enter diagnostics, coverage, role eligibility or
  fitting views. `land_anchor_judgments` in `_release_cases.py` lands one round of decisive
  answers and their original bylines under `labels/judgments/anchors/`.
- Record the two frozen panels as `anchor_v1_cal_select` and `anchor_v1_dev_eval` sources
  in the private exposure history. Include every panel block and all matched, deposited
  and rejected ORCIDs, even when a judge abstains. Rejected matches and identifiers
  from mixed groups flag possible exposure only and never supply labels. The allocator
  reserves the panels and other development blocks sharing a recorded or current panel
  identifier. Existing `dev_test` pins remain in that role. Reservations override historical fitting
  suggestions in `leakage-pool.json`. A conflicting explicit training or tuning pin
  stops the freeze. Check the resulting exclusions and role shortfalls before fitting.
  Missing strata include groups present in the input for that split even when every
  block in the group was excluded. Compare against the planned sampling grid separately
  to find groups absent from the input itself.
- Keep `labels/` for corrected benchmark masters, fixed pairs, folds, training augmentation,
  Gold and review cases with their original author anchors. Keep `policy/` for source settings,
  exposure, review decisions and allocation rules. `audit/` is excluded from intake. Review any
  changes to active labels before passing `--accept-label-update` to rebuild. A failed refresh
  keeps the prior pointer and verified downloads for retry.
- A new date starts a fresh snapshot. To add blocks for the same date, supply a complete
  cumulative revision with unchanged prior requests, production settings, index and S2AG
  decisions, including denials. Compatible extensions preserve assigned roles and the
  pairwise validation reserve. Changes to the sources or eligibility policy require rebuilding.

Only a verified `gated_intake` can supply the [release runbook](../../docs/release.md#stage-1-prepare).
Copy its `work/` tree before fitting. Each replay role has `private/<role>/incr/` and
`private/<role>/paper_authors.parquet`. The refresh never trains, publishes or grants release
approval. Use the release writer to project approved, gated inputs. Raw Gold, historical
judgments, evidence, non-fitting requests and exposure history stay private.

## Prepare a private export

The export owner supplies `export_YYYY-MM-DD/` or a positive revision such as
`export_YYYY-MM-DD_2/` after confirming the deployed model and the arrival window.
The helper works on local files. It runs no Athena queries and makes no cloud writes.

1. Supply `blocks_requests_arrow/full/*.arrow.tar.gz` for all candidates, matching
   `incr/` archives with `cluster_seeds` for every candidate that could be assigned to
   a replay role (including unpinned candidates), and the production
   `name_counts_index/` manifest and binaries. Supply `paper_authors.parquet` with
   `cluster_block_key`, `corpus_paper_id`, `position`, timestamp columns `inserted` and
   `updated`, and `clusterer`. Use the same snapshot and complete insertion dates.
   Every cutoff block needs eligible arrivals. The data-only summary reports missing
   pins and the count of missing incremental bundles. The full refresh checks actual
   replay coverage and stops on rejected Gold joins or unresolved pins.
2. Set `$export` to that directory and `$ids` to a new private file. Generate the distinct
   IDs for all full requests, benchmark papers, augmentation origins and any previously
   excluded papers in `policy/recheck-paper-ids.txt`.

   ```powershell
   uv run --no-sync python -m scripts.intake.prepare_release_export "$export" paper-ids --output "$ids"
   ```

3. Check those IDs against one current S2AG release in Athena. Use left joins so missing papers
   have an explicit denial. Supply one row per ID in `permissions/paper_permissions.parquet`
   with `corpus_id`, boolean `in_s2ag` and boolean `abstract_shareable`. The accompanying
   `permissions/athena.json` records `scope` set to `release`, `export_snapshot`, `s2ag_snapshot`,
   `papers_table` (`prod-<date>-papers`), `abstracts_table` (`prod-<date>-abstracts`),
   `query_execution_id`, the Parquet `sha256` and the row count `checked`. Never combine historical
   lists. Recheck matches require review of labels, vectors and folds before reinstatement.
4. Set `$since` and `$until` to the inclusive start and exclusive end as ISO timestamps
   with offsets. For confirmed production 1.4, write the completion receipt last.

   ```powershell
   uv run --no-sync python -m scripts.intake.prepare_release_export "$export" receipt --production-model 1.4 --since "$since" --until "$until"
   ```

   The resulting `release-inputs.json` binds the files, snapshot, production model and
   window. Exports without a complete receipt are skipped. Check the recorded query and
   production deployment with the owner before using this as release evidence.

## Prepare the next data update

Start with the private corrected benchmark masters in a fresh source directory.
Apply new record and label corrections there.
Preserve raw name parts; the runtime owns canonical normalization.
A second normalization pass can change compound first names.
Preserve record order and exact split identities unless the new release deliberately replaces them.

For 1.5, use the merged masters with repaired labels and uncertainty lists. Resolve repeated author
slots and separate unplaced records before intake. Preparation rejects a non-null `repeat_of` or
`AUTHOR_NOT_ON_LIST` in the main signatures file. Keep placed records such as `AUTHOR_ON_LIST_NO_ROW`
with their working name and position. Private JSON retains name provenance. A `name_disputed` flag
alone does not mask a label. Resolve disputes or add the agreed exclusions to the uncertainty lists.

Check every benchmark against this release's S2AG and abstract-sharing lists, even when its records did
not change, because papers leave S2AG between releases. Use the lists that request intake uses.
Prepare from ungated corrected records. For 1.5, pass the archived 1.4 `populations/identities` directory.
It contains one JSON file per benchmark with the three development folds and external test membership.
Compare the external test IDs and development membership digests against the shipped bundle before use.

```powershell
$benchmarks = @('aminer', 'arnetminer', 'inspire', 'kisti', 'pubmed', 'qian', 'zbmath')
uv run --no-sync --with ijson --with orjson python scripts/pairwise/prepare_pairwise_inputs.py benchmarks `
  --source-root <corrected-source-root> `
  --fixed-pair-root <current-fixed-pair-root> `
  --pinned-identities <prepared-1.4-root>/populations/identities `
  --output <prepared-root> `
  --datasets $benchmarks `
  --seed 1111 --pair-seed 12455678 --n-jobs 1
```

The optional correction receipt and correction root apply only when a separate new correction overlay exists.
The producer does not require `<dataset>_added_signatures.json`.
It preserves that sidecar when supplied.
Current cluster labels and uncertainty masks remain authoritative.
Unknown signatures remain available for inference but do not supply supervised labels.

Pinned preparation keeps surviving blocks in their original folds. A renamed block inherits the fold of
its surviving signatures. If a block combines different prior folds, stop and review the conflicting
IDs with the master owner. Never drop the pins to work around a conflict. For entirely new blocks,
hashing seed 1111, dataset and block gives expected shares of 72% train, 9% validation, 9% unused
internal test and 10% external test. The preparation report records the prior file's SHA-256.
Without pins, preparation draws both splits from scratch. Medline retains its fixed pairs.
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
  --work-root $gated --fixed-pair-root <current-fixed-pair-root> --release-version <release-version>
```

The `plan` command writes `pairwise/model_plan.json` and copies permission and population metadata beside it.
The plan checks the converted augmentation against the gated originals, then checks each surviving
pair against the current source labels, unknown-signature masks and folds. It uses the gated
`test_pairs.json` for held-out pairs. Each split must be nonempty with distinct unordered pairs,
and no signature may recur in another split. Each variant must reference its own paper and,
for converted sources, retain the source paper ID and author position. These checks cannot
verify a cached translation or vector. Review their source history before reuse.

When MEDLINE contributes only augmentation, pass the same
`--fixed-pair-root` as in preparation. The planner checks each MEDLINE pair and label in its
declared split, using the preparation seed when the upstream training CSV needs splitting.
On disagreement, review the corrected masters and regenerate the affected augmentation before fitting.
The plan retains the historical benchmark policy fields for compatibility. The [production EPS
grid](../../docs/eps_calibration.md#freeze-the-inputs) belongs to the private calibration run.
Freeze it separately and choose the cut on `eps_cal` using log-weighted author unhappiness.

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

For fitting, create initial-only rows from query and paper copies. Keep full names in original masters and profiles.
Preserve natural production seeds and arrival times for private evaluation. Reserve both full and incremental
requests for the sealed role. [Freeze roles and historical exclusions](../../docs/v15_training_design.md#freeze-block-roles)
before any replay.
Follow the [incremental task guide](../../docs/data.md#incremental-tasks) for labels and the [data update rules](../../docs/data.md#update-rules) for rebuilds.
Follow the [fitting and review stage](../../docs/release.md#stage-2-train-review-and-stamp) for linker splits and evaluation.

## Arrow projections and publication

Use `scripts/intake/convert_to_arrow.py` for changed record/vector projections.
It stores raw source text and obfuscates only emails.
Build tables and batch indexes together.
Carry current cluster labels and uncertainty masks into the prepared projections.
`prepare_pairwise_inputs.py plan` binds the exact fit and evaluation populations to the converted benchmarks.
Use `build_linker_inputs.py` and `build_linker_task_tables.py` to freeze seed memberships and
candidate windows for `fit_pool` at the training cut. Use [production replay](../../docs/release.md#replay-both-arms)
for the cutoff and evaluation roles. Keep their queries, captures and judgments private.

The work root uses Arrow IPC, Parquet, JSON, and CSV according to the current contracts.
Precomputed features are derived caches and do not replace the corrected master.

Publish and verify the two bundles in [Stage 3](../../docs/release.md#stage-3-publish-and-smoke).

See [release tooling](../release/README.md) for the installed smoke and packaging checks.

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
