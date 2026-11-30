# Data and Models

S2AND publishes inference and dataset bundles. Release `1.3` also published a source bundle.
Each bundle is one S3 folder.
Sync the bundles that you need into one local folder; each bundle adds files beside the others.
The `source` bundle contains the final output of all accepted additions and corrections.
Use it as the input to the next correction cycle.
Historical correction archives are not required.

## Choose the required data

| Bundle | Use | Contents | Size |
| --- | --- | --- | --- |
| `inference/` | Run the production model | Complete production model and binary name-count index | 3.0 GB (`1.4`) |
| `dataset/` | Train, tune, and evaluate models | Benchmark and replay Arrow, labels, fixed pairs, the model plan, and from `1.5` the frozen fit inputs under `fit/` | 12.3 GB (`1.4`) |
| `source/` | Correct records and prepare the next release | Editable JSON records with full paper text, SPECTER2 pickles, and giant-block replay records | 25.6 GB (`1.3` only) |

Inference needs `inference/` only.
Training and evaluation need `inference/` and `dataset/`.
Release preparation uses the internal intake and correction sources.

| Release | `inference/` | `dataset/` | `source/` | Change |
| --- | --- | --- | --- | --- |
| `1.3` | `s2and/1.3/inference/` | `s2and/1.3/dataset/` | `s2and/1.3/source/` | Initial `1.3` release |
| `1.3.1` | `s2and/1.3.1/inference/` | `s2and/1.3.1/dataset/` | `s2and/1.3/source/` | Changes only the model's linkage settings. The dataset changes only `pairwise/model_plan.json`. |
| `1.3.2` | `s2and/1.3.2/inference/` | `s2and/1.3.1/dataset/` | `s2and/1.3/source/` | Binds the `1.3.1` model to an index rebuilt with the `1.0.0b11` Georgian and Armenian name rules. Requires `s2and` `1.0.0b11` or later. |
| `1.4` | `s2and/1.4/inference/` | `s2and/1.4/dataset/` | none | Retrained model (EPS `0.38`) on corrected labels and November giant-block ORCID data, a refreshed name-count index and ORCID counts. Every published paper is in the 2026-11-17 Semantic Scholar Academic Graph (S2AG) snapshot; abstracts appear only where sharing is permitted, and emails are hashed. Use `s2and` `1.0.0b14`; earlier wheels lack the `1.4` ORCID counts. |
| `1.5` (planned) | `s2and/1.5/inference/` | `s2and/1.5/dataset/` | none | Adds the permission-gated request Arrow and frozen inputs for refitting the two stages. |

Models `1.4` and earlier use feature contract 1. Load `1.4` with the `1.0.0b14` wheel.
Unreleased builds wrote contracts 2 and 3. The current checkout reads only contract 4.
It keeps missing features as NaN and computes the pairwise SPECTER feature for English
and undetected title languages when both vectors are usable.

Small canonical name tuples and ORCID prefix counts remain in normal Git and the Python wheel.
Starting with `1.0.0b14`, the wheel ships the original `1.3.x` ORCID counts and the refreshed
`1.4` counts. Each production model selects the counts by its contract's data SHA-256.
New training contracts record the `1.4` hash.
The complete model contains both pairwise boosters, the reviewed EPS, the incremental linker, and required prediction fixtures.
See [the inference contract](production_inference.md#complete-model-bundles).

## Download

> **Update at v1.3 release:** Add the release Git ref.

Sync the bundles into `s2and/data/`, the default data folder of a source checkout.
The commands use the AWS CLI and need no AWS account.

```bash
aws s3 sync --no-sign-request s3://ai2-s2-research-public/s2and/1.4/inference/ s2and/data/
aws s3 sync --no-sign-request s3://ai2-s2-research-public/s2and/1.4/dataset/ s2and/data/
# Release preparation only (published for 1.3):
aws s3 sync --no-sign-request s3://ai2-s2-research-public/s2and/1.3/source/ s2and/data/
```

Git ignores everything in `s2and/data/` except its small tracked files.
Code that reads the name-count index from the default location finds it there without configuration.
After syncing `inference/` and `dataset/`, check the layout and index digests.
The validator requires the root `manifest.json` from `dataset/`.

```bash
uv run python scripts/release/verification/validate_local_arrow_release.py --release-root s2and/data
```

For an inference-only download, verify the index directly. `load_production_model`
checks the model's manifest when it loads the model.

```python
from s2and.name_counts_index import NameCountsIndex

NameCountsIndex.open("s2and/data/name_counts_index", verify=True)
```

The model and the index bind their files through these manifests:

| Manifest | SHA-256 |
| --- | --- |
| `production_model_v1.4/manifest.json` | `7b8fc77341a0061eac3b4b24805d55e84a47b1f47cb0e7bef0738bcc9461db2b` |
| `name_counts_index/manifest.json` | `d3ff6450a6b58a10a9c403871564f87cf1cb785aaced6118159b2551b802704c` |

The [1.5 refit guide](v15_training_design.md#refit-from-the-published-bundles) runs the frozen fit on the synced folder.
Use the [reproduction guide](reproduce.md) for earlier releases.
Release `1.3` excludes patent data.
Its pairwise data contains eight sources: seven non-patent benchmarks and the existing non-patent augmented dataset.
Its incremental data contains the 13 inherited non-patent datasets.
Do not use an older public Arrow prefix with this runtime.
Older manifests lack the required public format `1` contract.

The production count authority is A: one contribution per source author-table row.
The Athena export preserves all raw first/last groups, including null names.
The current repository normalizer creates the lookup keys after export.
The [count guide](../scripts/intake/counts/README.md) defines the complete build command.
Only AI2 staff can build the index, because its input is an internal Semantic Scholar author-table export.
Other users use the released index and cannot regenerate it.
Each future refresh of the index is a staff step.

## Folder layout

```text
s2and/data/
  path_config.json  s2and_name_tuples_*.txt  s2and_unnormalized_filtered_name_tuples.txt  # tracked files
  s2and_surname_variants_canonical.txt               # tracked surname variants
  first_k_letter_counts_from_orcid*.json             # tracked 1.3.x ORCID prefix counts and manifest
  orcid_prefix_counts_v1_4/                          # tracked 1.4 ORCID prefix counts and manifest
  name_counts_index/          # inference: binary name-count index
  production_model_v1.4/      # inference: complete model
  manifest.json               # dataset: public-data manifest
  benchmarks/<source>/        # dataset: Arrow tables, <source>_clusters.json, unknown-signature list
  pairwise/
    model_plan.json           # dataset: training populations, held-out tests, EPS policy
    population_corrections.json   # dataset: original and published population of each benchmark
    heldout/<source>/         # dataset: test_blocks.json and test_pairs.json
    augmented/                # dataset: augmented Arrow tables and fixed pairs
  replay_manifest.json        # dataset: incremental Arrow catalog
  bundle.json                 # dataset: incremental source configuration
  datasets/                   # dataset: incremental Arrow datasets
  labels/  components/  splits/   # dataset: incremental tasks
  evaluation_inputs/          # dataset: frozen identity-gold cases
  incremental_patent_tasks/   # dataset: initial-query source map
  fit/                        # dataset: present from 1.5
    manifest.json             # path and SHA-256 for each published fit file
    requests/datasets/<block>/  # permission-gated signatures, papers, authors, vectors and lookup indexes
    evidence/                 # identity ledger partitions and manifest
    freeze/                   # assignments.json and assignments.csv
    mining-inputs/  mined/    # seed partitions, query IDs, receipts, and sampled pairs
    linker-inputs/            # calibrated seed partitions, natural gate query IDs, and receipts
    linker-tasks/             # fitting windows, unlabeled gate windows, and manifest
    pairwise-model/           # calibrated stage metadata; shared boosters live in inference
    linker-target.json        # linker features and fit parameters
  corrected_sources/          # source: editable benchmark records
  corrected_replay/           # source: giant-block replay records and vectors
  augmented/                  # source: editable augmented records
```

The model plan names one complete benchmark Arrow dataset per source.
It also names that source's clusters, held-out blocks, frozen held-out pairs, and unknown-signature list.
The development population is the benchmark minus its held-out blocks.
The trainer selects pairs and computes features from the same Arrow data.
The original `1.3` data reproduced the `1.3` training and validation matrices exactly.
The distribution correction removes papers absent from production S2AG and their dependent records.
The corrected populations do not reproduce the original model fit.
A released model records the population it was fit on, and `evaluate-heldout` refuses other data.
`pairwise/population_corrections.json` pairs each benchmark's original population fingerprint with its corrected one, so the command scores a released model on the corrected held-out blocks.
Every corrected block is a subset of the same original block.

The release owner writes the bundles from an internal snapshot with
[`write_release_bundles.py`](../scripts/release/README.md#release-bundles).
That snapshot also holds pre-cut pairwise copies, correction ledgers, and audit records.
They are not published.
[Stage 0 of the release process](release.md#stage-0-choose-the-input-snapshot) records the selected snapshot.
Patent records and research task packets remain outside the release inputs.

## Corrected source records

`corrected_sources` contains the final records after additions and corrections.
Some records retain changed-field history.
It preserves retained signature identities, record order, current labels, uncertainty masks, embeddings, and required producer sidecars.
Published paper records must appear in production S2AG papers.
Remove excluded papers and their signatures from source records, Arrow tables, embeddings, labels, pairs, and tasks.
Publish full abstract text only when the S2AG abstract-sharing gate permits it.
Use the nonempty `Has Abstract` marker for a present abstract whose text cannot be shared.
Preserve empty or missing abstracts and the existing SPECTER2 vectors.
Apply this rule to abstract correction-history fields too.
Benchmark and replay runtime Arrow paper tables retain abstract presence.
Request Arrow uses the same publication permissions and may retain shareable abstract text.
Pairwise and incremental features need abstract presence and the vectors, not abstract text.
Regenerating vectors for restricted abstracts requires authorized internal text sources.

Internal benchmark masters preserve full text where it exists.
The seven current giant replay sources supply abstract presence, not full abstract text.
The snapshot preserves their available current records and vectors.
New abstract-based vectors for those giants require another source of full abstracts.

Benchmark cluster gold remains in `<source>_clusters.json` files.
Pair-labeled datasets use explicit pair files.
Unknown signatures remain available for inference but do not supply supervised labels.
Held-out blocks, fixed pair lists, and the recorded seed preserve the experiment population.

The bundles also contain augmented records and their explicit pair labels.
Augmented source identities link each derived record to its corrected source signature.
Maintain those identities when the source dataset changes.

## Incremental tasks

The incremental dataset includes query identities, query views, seed-profile memberships, candidate memberships, labels, and exact split assignments.
It distinguishes full-name queries from initial-only queries.
Its binary target describes a safe attachment action.
An abstention label can indicate insufficient evidence; it does not necessarily indicate different authors.

Use the declared fit, calibration, and test assignments.
Keep inherited regression tests distinct from independent release evaluation.
Exposure annotations describe known pairwise, EPS, and paper overlap.
They do not prove independence from every past model or dataset.

## File formats and compatibility

The `dataset` bundle supports giant-block EPS review on its seven giant Arrow datasets.
Their profile memberships, dev labels, and initial-query source map need no second S3 copy.
Calibration reference files and review outputs are derived sidecars.
Keep them distinct from untouched final test data.
See [giant-block EPS review](eps_calibration.md) for the commands and the `1.3` and `1.3.1` EPS decisions.

Runtime records and vectors use Arrow IPC.
Public email fields contain plain SHA-256 hashes of the normalized local part and domain, joined by `@`,
as in `1.4`. A malformed value becomes `sha256:<hash of the whole value>`.
Equal addresses keep equal hashes, so pairwise email equality and incremental email features survive.
Malformed emails remain missing feature evidence after hashing.
From `1.5`, email addresses in free text (titles, abstracts, venues, author names, and affiliations)
are replaced with the letterless marker `[***]`. Text normalization removes the marker, so it adds no text features.
The signature tables keep the source's `author_orcid` values. The frozen ledger and role assignments
retain their ORCID evidence as well.
Releases up to `1.4` left contact strings in metadata other than email fields unchanged.
Incremental support uses Parquet, JSON, and CSV where those formats form the current contract.
Cluster labels remain JSON; fixed pairs and some split assignments remain CSV.
The snapshot is not an all-IPC dataset.
Precomputed features are optional derived caches, not the corrected source of truth.

Dataset manifests reference `name_counts_index` by path. The model's feature contract
pins `name_counts_manifest_sha256`, so the same dataset bundle can serve compatible models
with different indexes. See [complete model bundles](production_inference.md#complete-model-bundles)
for compatibility and the [Arrow dataset specification](rust/arrow_dataset_spec.md) for formats.

Do not edit an open Arrow root.
Publish changed records at a new path.
Build Arrow tables and their batch indexes together.

From the `1.5` data release, intake stores source text as is.
JSON intake (`scripts/intake/convert_to_arrow.py`) and request intake (`requests_to_datasets.py`)
keep raw paper titles, venues, journal names, paper-author names, and affiliations.
The extension normalizes these fields when it builds a featurizer, as it does for production requests.
Both converters also store the title language (`predicted_language`, `is_reliable`,
`language_reliability`), detected on the raw title with the extension's detector.
Request intake keeps languages a request already carries and fills only missing ones.
Stored languages keep featurizer builds in training and EPS sweeps from detecting them again.
The only change to source text is email obfuscation:
free-text addresses become `[***]`, and dedicated email fields become SHA-256 hashes of the local part and domain.
The detector catches plain addresses, spaces around the at-sign, dots lost before a known
top-level domain, the fullwidth at-sign, and bracketed spellings such as `[at]`, `(at)`, `{dot}`.
It leaves plain words "at" and "dot" alone.
Intake writes into a private staging folder, copies in retained files from an earlier output,
redacts, and scans with two independent detectors. The scrubber removes everything either detector flags.
Only then does it build indexes and manifests and swap the folder into place.
A remaining address fails the conversion and leaves the earlier output, or nothing, at the output path.
Datasets built before `1.5` store normalized text; their stored title languages were also detected on the raw title.

## Update rules

| Change | Required update |
| --- | --- |
| Correct records or labels; add or remove a dataset | Publish a new corrected snapshot and rebuild affected projections and derived inputs |
| Change paper text | Refresh affected embeddings with the declared encoder recipe |
| Change feature calculations | Recompute affected feature tables and retrain affected models |
| Change a pairwise booster | Recompute incremental features and retrain the incremental model |
| Change EPS alone | Re-evaluate affected partitions; retain unchanged incremental features |
| Change profile membership or query evidence | Recheck affected safe-action labels and recompute affected block features |
| Change common assets | Publish changed assets once and bind affected models to their hashes |

Added components can change retrieval statistics for other queries within the same block.
A feature change alone does not require manual relabels if the label evidence and task scope remain valid.
Each release identifies its exact snapshot, feature contract, model, and common assets.

## Configuring `s2and/data/path_config.json`

Classic `ANDData` defaults to `<main_data_dir>/name_counts_index`.
`s2and/data/path_config.json`, or the file named by `S2AND_PATH_CONFIG`, sets `main_data_dir`.
Arrow routes and production scripts take explicit paths.

```json
{
  "main_data_dir": "/absolute/path/to/release-root"
}
```

Set `main_data_dir` to the directory that contains the common index.
The checked-in placeholder falls back to the package data directory with a warning.
Other values must name an existing directory.

See [the production commands](../scripts/release/README.md) for snapshot preparation and model fits.
